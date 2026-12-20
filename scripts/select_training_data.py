#!/usr/bin/env python3
"""Select and verify the first N successful post-GRT training pairs."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def config_index(name):
    match = re.search(r'cfg_(\d+)', name)
    return int(match.group(1)) if match else 10**9


def load_label(path):
    with open(path, encoding='utf-8') as stream:
        data = json.load(stream)
    flow_error_count = data.get('globalroute__flow__errors__count')
    values = {
        'WNS': data.get('globalroute__timing__setup__ws'),
        'TNS': data.get('globalroute__timing__setup__tns'),
        'Power': data.get('globalroute__power__total'),
        # Physical footprint is fixed by the floorplan within a circuit, as
        # described in the manuscript. Require core area specifically; die
        # area is a different label and must not be substituted.
        'Area': data.get('globalroute__design__core__area'),
    }
    if (any(value is None or not math.isfinite(float(value))
            for value in values.values())
            or isinstance(flow_error_count, bool)
            or not isinstance(flow_error_count, (int, float))
            or not math.isfinite(float(flow_error_count))
            or float(flow_error_count) != 0.0
            or float(values['Power']) < 0
            or float(values['Area']) <= 0):
        raise ValueError(
            f'Missing/non-finite GRT label or nonzero flow error count '
            f'in {path}')
    return {key: float(value) for key, value in values.items()}


def summarize_selected_macro_mobility(selected, core_diagonal):
    histories = {}
    for candidate in selected:
        positions = candidate[7]
        if not histories:
            histories = {name: [] for name in positions}
        if set(positions) != set(histories):
            raise ValueError('Inconsistent macro identities in diversity rows')
        for name, value in positions.items():
            if (
                not isinstance(value, list)
                or len(value) != 2
                or not all(isinstance(item, int) for item in value)
            ):
                raise ValueError(f'Invalid macro coordinate for {name}')
            histories[name].append(tuple(value))

    macros = {}
    for name, positions in sorted(histories.items()):
        xs = [value[0] for value in positions]
        ys = [value[1] for value in positions]
        unique_count = len(set(positions))
        macros[name] = {
            'unique_position_count': unique_count,
            'unique_position_fraction': (
                unique_count / len(positions) if positions else 0.0),
            'span_core_diagonal_fraction': (
                math.hypot(max(xs) - min(xs), max(ys) - min(ys))
                / core_diagonal
                if positions and core_diagonal else 0.0),
        }
    fixed_count = sum(
        row['unique_position_count'] == 1 for row in macros.values())
    minimum_unique = min(
        (row['unique_position_fraction'] for row in macros.values()),
        default=0.0)
    minimum_span = min(
        (row['span_core_diagonal_fraction'] for row in macros.values()),
        default=0.0)
    return {
        'macro_count': len(macros),
        'fixed_coordinate_macro_count': fixed_count,
        'minimum_unique_position_fraction': minimum_unique,
        'minimum_span_core_diagonal_fraction': minimum_span,
        'passed': (
            bool(macros)
            and fixed_count == 0
            and minimum_unique >= 0.25
            and minimum_span >= 0.05),
        'macros': macros,
    }


def summarize_selected_label_content(selected):
    labels = [candidate[4] for candidate in selected]
    unique_counts = {
        key: len({row[key] for row in labels})
        for key in ('WNS', 'TNS', 'Power', 'Area')
    }
    unique_ppa_vectors = len({
        (row['WNS'], row['TNS'], row['Power']) for row in labels
    })
    individual_ppa_fields_not_collapsed = all(
        unique_counts[key] > 1 for key in ('WNS', 'TNS', 'Power'))
    return {
        'sample_count': len(labels),
        'unique_counts': unique_counts,
        'unique_ppa_vector_count': unique_ppa_vectors,
        'core_area_fixed': unique_counts['Area'] == 1,
        'ppa_vectors_not_collapsed': unique_ppa_vectors > 1,
        'individual_ppa_fields_not_collapsed':
            individual_ppa_fields_not_collapsed,
        'passed': (
            bool(labels)
            and unique_counts['Area'] == 1
            and unique_ppa_vectors > 1
            and individual_ppa_fields_not_collapsed),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--circuit_dir', required=True)
    parser.add_argument('--target', type=int, default=500)
    parser.add_argument(
        '--prune_unselected_defs', action='store_true',
        help='After the target is met, remove non-selected final DEFs. The '
             'configs, status records, logs, and selected pairs are retained.')
    args = parser.parse_args()
    root = os.path.abspath(os.path.expanduser(args.circuit_dir))
    grt_dir = os.path.join(root, 'grt_jsons')
    extras_dir = os.path.join(root, 'grt_extras')
    os.makedirs(grt_dir, exist_ok=True)
    os.makedirs(extras_dir, exist_ok=True)

    with open(os.path.join(root, 'configs.json'), encoding='utf-8') as stream:
        configs = json.load(stream)
    configs_by_id = {item['config_id']: item for item in configs}
    with open(os.path.join(root, 'diversity_report.json'),
              encoding='utf-8') as stream:
        diversity = json.load(stream)
    macro_hashes_by_id = {
        item.get('config_id'): item.get('macro_coordinate_sha256')
        for item in diversity.get('samples', [])
    }
    diversity_by_id = {
        item.get('config_id'): item for item in diversity.get('samples', [])
    }
    core_diagonal = diversity.get('core_diagonal_dbu')
    if (
        not isinstance(core_diagonal, (int, float))
        or not math.isfinite(float(core_diagonal))
        or float(core_diagonal) <= 0
    ):
        raise ValueError('Diversity report is missing a valid core diagonal')
    core_diagonal = float(core_diagonal)

    candidates = []
    invalid = []
    for name in sorted(os.listdir(grt_dir), key=config_index):
        if not name.endswith('_grt.json'):
            continue
        label_path = os.path.join(grt_dir, name)
        stem = name[:-len('_grt.json')]
        def_name = f'{stem}.def' if stem.endswith('_final') else f'{stem}_final.def'
        def_path = os.path.join(root, def_name)
        config_id = stem[:-len('_final')] if stem.endswith('_final') else stem
        try:
            label = load_label(label_path)
            if not os.path.isfile(def_path) or os.path.getsize(def_path) == 0:
                raise FileNotFoundError(def_path)
            if config_id not in configs_by_id:
                raise KeyError(f'{config_id} missing from configs.json')
            macro_hash = macro_hashes_by_id.get(config_id)
            if not isinstance(macro_hash, str) or len(macro_hash) != 64:
                raise ValueError(
                    f'{config_id} missing macro-coordinate identity')
            macro_position_hash = diversity_by_id.get(
                config_id, {}).get('macro_position_xy_sha256')
            if (
                not isinstance(macro_position_hash, str)
                or len(macro_position_hash) != 64
            ):
                raise ValueError(
                    f'{config_id} missing model-input macro-position '
                    'identity')
            macro_positions = diversity_by_id.get(
                config_id, {}).get('macro_positions_xy')
            if not isinstance(macro_positions, dict) or not macro_positions:
                raise ValueError(
                    f'{config_id} missing per-macro coordinate content')
            candidates.append((config_index(config_id), config_id, def_path,
                               label_path, label, macro_hash,
                               macro_position_hash, macro_positions))
        except Exception as exc:
            invalid.append({'label': label_path,
                            'error': f'{type(exc).__name__}: {exc}'})

    candidates.sort()
    selected = []
    extras = []
    selected_macro_position_hashes = set()
    for candidate in candidates:
        macro_position_hash = candidate[6]
        if (len(selected) < args.target
                and macro_position_hash
                not in selected_macro_position_hashes):
            selected.append(candidate)
            selected_macro_position_hashes.add(macro_position_hash)
        else:
            extras.append(candidate)
    # Keep all valid labels visible to subsequent selection attempts until
    # 500 distinct macro placements exist. Otherwise a duplicate discovered
    # in an early batch would disappear from final partition accounting.
    selected_macro_mobility = summarize_selected_macro_mobility(
        selected, core_diagonal)
    selected_label_content = summarize_selected_label_content(selected)
    selection_sealed = (
        len(selected) >= args.target
        and selected_macro_mobility['passed']
        and selected_label_content['passed'])
    if selection_sealed:
        for _, _, _, label_path, _, _, _, _ in extras:
            shutil.move(label_path, os.path.join(
                extras_dir, os.path.basename(label_path)))

    pruned_defs = []
    pruned_archives = []
    if args.prune_unselected_defs and selection_sealed:
        selected_paths = {os.path.abspath(item[2]) for item in selected}
        for name in os.listdir(root):
            if re.fullmatch(r'cfg_\d+_final\.def\.zst', name):
                os.remove(os.path.join(root, name))
                pruned_archives.append(name)
                continue
            if not re.fullmatch(r'cfg_\d+_final\.def', name):
                continue
            path = os.path.abspath(os.path.join(root, name))
            if path not in selected_paths:
                os.remove(path)
                pruned_defs.append(name)

    manifest_rows = []
    for (index, config_id, def_path, label_path, label, macro_hash,
         macro_position_hash, _) in selected:
        manifest_rows.append({
            'selection_rank': len(manifest_rows),
            'config_index': index,
            'config_id': config_id,
            'macro_coordinate_sha256': macro_hash,
            'macro_position_xy_sha256': macro_position_hash,
            'def_file': os.path.basename(def_path),
            'def_bytes': os.path.getsize(def_path),
            'def_sha256': sha256(def_path),
            'label_file': os.path.relpath(label_path, root),
            'label_bytes': os.path.getsize(label_path),
            'label_sha256': sha256(label_path),
            **label,
            'hyperparameters': configs_by_id[config_id],
        })

    manifest = {
        'status': 'sealed' if selection_sealed else 'partial',
        'selection_sealed': selection_sealed,
        'target': args.target,
        'selected_count': len(selected),
        'valid_candidate_count': len(candidates),
        'valid_unique_macro_candidate_count': len({
            item[6] for item in candidates}),
        'duplicate_macro_candidate_count': (
            len(candidates) - len({item[6] for item in candidates})),
        'selected_individual_macro_mobility': selected_macro_mobility,
        'selected_label_content': selected_label_content,
        'extra_count': len(extras),
        'pruned_unselected_def_count': len(pruned_defs),
        'pruned_unselected_defs': sorted(pruned_defs, key=config_index),
        'pruned_candidate_archive_count': len(pruned_archives),
        'pruned_candidate_archives': sorted(
            pruned_archives, key=config_index),
        'invalid': invalid,
        'selection_rule': (
            'ascending config index; first N valid model-input '
            'macro-position-distinct DEF + post-GRT label pairs'),
        'samples': manifest_rows,
    }
    # A partial selection is useful progress evidence, but it must never
    # occupy the final filenames consumed by training/finalization. Publish
    # partial attempts under explicitly provisional names and reserve
    # selected_manifest.json/selected_labels.csv for a fully sealed target.
    if selection_sealed:
        manifest_path = os.path.join(root, 'selected_manifest.json')
        labels_path = os.path.join(root, 'selected_labels.csv')
    else:
        manifest_path = os.path.join(
            root, 'selected_manifest.partial.json')
        labels_path = os.path.join(root, 'selected_labels.partial.csv')
    manifest_temporary = f'{manifest_path}.tmp.{os.getpid()}'
    labels_temporary = f'{labels_path}.tmp.{os.getpid()}'
    try:
        with open(labels_temporary, 'w', newline='',
                  encoding='utf-8') as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    'selection_rank', 'config_index', 'config_id',
                    'WNS', 'TNS', 'Power', 'Area',
                    'def_file', 'label_file',
                ],
                extrasaction='ignore')
            writer.writeheader()
            writer.writerows(manifest_rows)
            stream.flush()
            os.fsync(stream.fileno())
        with open(manifest_temporary, 'w', encoding='utf-8') as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())

        # Publish the manifest last. It is the commit marker consumed by the
        # label supervisor and finalizer, so a reader can never observe a new
        # manifest paired with an older CSV.
        os.replace(labels_temporary, labels_path)
        os.replace(manifest_temporary, manifest_path)
    finally:
        for temporary in (manifest_temporary, labels_temporary):
            try:
                os.remove(temporary)
            except FileNotFoundError:
                pass

    print(json.dumps({key: manifest[key] for key in
                      ['status', 'selection_sealed', 'target',
                       'selected_count', 'valid_candidate_count',
                       'extra_count']}, indent=2))
    if not selection_sealed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
