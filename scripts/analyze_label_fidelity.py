#!/usr/bin/env python3
"""Analyze the 10 x 20 RTLMP label-fidelity reproduction artifacts.

Produces machine-readable per-placement metrics, per-circuit Spearman rank
correlations, hierarchical bootstrap intervals, manuscript-ready LaTeX, and a
correlation plot. Post-DRT timing from ``6_report.json`` is the ground truth.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ppaplace.data import load_chipbench_circuit


CIRCUITS = [
    'bp_be', 'bp_fe', 'bp_be12', 'isa_npu', 'swerv',
    'vga_lcd', 'ethernet', 'dft68', 'mor1kx', 'ariane133',
]
EXPECTED_CONFIGS = [
    'wt_default', 'wt_wl_1', 'wt_wl_3', 'wt_wl_lo', 'wt_wl_30',
    'wt_wl_300', 'wt_wl_hi',
    'wt_bound_hi', 'wt_bound_lo', 'wt_outline_hi', 'wt_outline_lo',
    'wt_dead_hi', 'wt_dead_lo',
    'wt_area_wl', 'wt_wl_bound', 'wt_compact', 'wt_spread',
    'wt_wl_notch', 'wt_bound_outline', 'wt_all_lo',
]
MACRO_COUNTS = {
    'bp_be': 10, 'bp_fe': 11, 'bp_be12': 12, 'isa_npu': 15,
    'swerv': 28, 'vga_lcd': 62, 'ethernet': 64, 'dft68': 68,
    'mor1kx': 78, 'ariane133': 132,
}
MANUSCRIPT_WNS_REFERENCE = {
    'HPWL': [0.12, -0.15, 0.08, -0.21, 0.05,
             -0.18, -0.09, 0.14, -0.11, 0.03],
    'Pre-CTS STA': [0.15, 0.09, -0.07, 0.18, -0.11,
                    0.06, -0.14, 0.22, 0.03, 0.12],
    'Post CTS': [0.83, 0.64, 0.71, 0.38, -0.12,
                 0.25, -0.31, 0.47, 0.19, 0.77],
    'Post GRT': [0.80, 0.91, 0.87, 0.85, 0.89,
                 0.82, 0.78, 0.84, 0.86, 0.94],
}

STAGE_KEYS = {
    'prects': ('3_5_place_dp.json', 'detailedplace'),
    'cts': ('4_1_cts.json', 'cts'),
    'grt': ('5_1_grt.json', 'globalroute'),
    'drt': ('6_report.json', 'finish'),
}
ANALYSIS_OUTPUTS = [
    'per_placement_metrics.csv',
    'per_circuit_correlations.csv',
    'manuscript_wns_comparison.csv',
    'placement_collisions.csv',
    'summary.json',
    'manuscript_values.json',
    'table_rank_corr.tex',
    'table_rank_corr_wns_wide.tex',
    'label_fidelity_correlations.png',
    'label_fidelity_correlations.pdf',
]
POSITION_IDENTITY_TOLERANCE = 1e-3
REQUIRED_BOOTSTRAP = 1000
REQUIRED_BOOTSTRAP_SEED = 42


def load_json(path):
    with open(path, encoding='utf-8') as stream:
        return json.load(stream)


def metric(data, prefix, suffix):
    key = f'{prefix}__{suffix}'
    value = data.get(key)
    return float(value) if value is not None else None


def metric_with_fallback(data, prefixes, suffix):
    for prefix in prefixes:
        value = metric(data, prefix, suffix)
        if value is not None:
            return value
    return None


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_benchmark_dir(root, circuit):
    candidates = [circuit]
    if circuit == 'swerv':
        candidates.extend(['swerv_wrapper', 'swerv_wrapper43'])
    for candidate in candidates:
        path = os.path.join(root, candidate)
        if os.path.isdir(path):
            return path
    raise FileNotFoundError(f'No benchmark directory for {circuit} under {root}')


def parse_macro_positions(def_path, circuit_data):
    names = circuit_data['_macro_names']
    name_to_idx = {name: i for i, name in enumerate(names)}
    sizes = circuit_data['_sizes_def']
    x_min, y_min, x_max, y_max = circuit_data['_norm_bbox']
    positions = np.full((len(names), 2), np.nan, dtype=np.float64)
    component_start = re.compile(r'^\s*-\s+(\S+)\s+\S+')
    placement = re.compile(
        r'\+\s+(?:PLACED|FIXED)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)')
    current_name = None
    with open(def_path, encoding='utf-8', errors='replace') as stream:
        for line in stream:
            start = component_start.match(line)
            if start:
                current_name = start.group(1)
            match = placement.search(line)
            if not match or current_name not in name_to_idx:
                continue
            idx = name_to_idx[current_name]
            bx, by = int(match.group(1)), int(match.group(2))
            cx, cy = bx + sizes[idx, 0] / 2, by + sizes[idx, 1] / 2
            positions[idx, 0] = 2.0 * (cx - x_min) / (x_max - x_min) - 1.0
            positions[idx, 1] = 2.0 * (cy - y_min) / (y_max - y_min) - 1.0
            current_name = None
    if np.isnan(positions).any():
        missing = [names[i] for i in np.where(np.isnan(positions[:, 0]))[0]]
        raise ValueError(f'{def_path}: missing {len(missing)} macros')
    return positions


def tolerant_position_group_count(
        values, tolerance=POSITION_IDENTITY_TOLERANCE):
    """Count connected position groups after merging near-identical points."""
    points = [tuple(float(item) for item in value) for value in values]
    if tolerance <= 0:
        return len(set(points))
    parent = list(range(len(points)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    # A tolerance-sized spatial grid preserves the exact connected-component
    # result while avoiding an O(N^2) scan for the 1,000-candidate audits.
    cells = defaultdict(list)
    for index, point in enumerate(points):
        cell = tuple(math.floor(value / tolerance) for value in point)
        for offsets in itertools.product((-1, 0, 1), repeat=len(point)):
            neighbor = tuple(
                coordinate + offset
                for coordinate, offset in zip(cell, offsets))
            for other in cells.get(neighbor, []):
                if math.dist(point, points[other]) <= tolerance:
                    union(index, other)
        cells[cell].append(index)
    return len({find(index) for index in range(len(points))})


def summarize_individual_macro_mobility(names, placements):
    """Summarize whether each macro—not just each full placement—moves."""
    if not placements:
        return {
            'sample_count': 0,
            'macro_count': len(names),
            'fixed_coordinate_macro_count': len(names),
            'tolerant_fixed_coordinate_macro_count': len(names),
            'minimum_unique_position_fraction': 0.0,
            'minimum_tolerant_unique_position_fraction': 0.0,
            'minimum_normalized_position_span': 0.0,
            'position_identity_tolerance':
                POSITION_IDENTITY_TOLERANCE,
            'passed': False,
            'macros': {},
        }
    stacked = np.stack(placements)
    rows = {}
    for index, name in enumerate(names):
        values = [tuple(value) for value in stacked[:, index, :]]
        unique_count = len(set(values))
        tolerant_unique_count = tolerant_position_group_count(values)
        span = math.hypot(
            float(np.ptp(stacked[:, index, 0])),
            float(np.ptp(stacked[:, index, 1])))
        rows[name] = {
            'unique_position_count': unique_count,
            'unique_position_fraction': unique_count / len(placements),
            'tolerant_unique_position_count': tolerant_unique_count,
            'tolerant_unique_position_fraction':
                tolerant_unique_count / len(placements),
            'normalized_position_span': span,
        }
    minimum_unique = min(
        row['unique_position_fraction'] for row in rows.values())
    minimum_span = min(
        row['normalized_position_span'] for row in rows.values())
    minimum_tolerant_unique = min(
        row['tolerant_unique_position_fraction']
        for row in rows.values())
    fixed_count = sum(
        row['unique_position_count'] == 1 for row in rows.values())
    tolerant_fixed_count = sum(
        row['tolerant_unique_position_count'] == 1
        for row in rows.values())
    return {
        'sample_count': len(placements),
        'macro_count': len(names),
        'fixed_coordinate_macro_count': fixed_count,
        'tolerant_fixed_coordinate_macro_count': tolerant_fixed_count,
        'minimum_unique_position_fraction': minimum_unique,
        'minimum_tolerant_unique_position_fraction':
            minimum_tolerant_unique,
        'minimum_normalized_position_span': minimum_span,
        'position_identity_tolerance': POSITION_IDENTITY_TOLERANCE,
        'passed': (
            tolerant_fixed_count == 0
            and minimum_tolerant_unique >= 0.25
            and minimum_span >= 0.05),
        'macros': rows,
    }


def compute_macro_hpwl(def_path, circuit_data):
    positions = parse_macro_positions(def_path, circuit_data)
    total = 0.0
    for net in circuit_data['nets']:
        xs = [positions[idx, 0] + dx for idx, dx, _ in net]
        ys = [positions[idx, 1] + dy for idx, _, dy in net]
        if len(xs) >= 2:
            total += max(xs) - min(xs) + max(ys) - min(ys)
    return float(total)


def macro_position_sha256(def_path, circuit_data):
    positions = parse_macro_positions(def_path, circuit_data)
    return hashlib.sha256(positions.tobytes()).hexdigest()


def macro_placement_sha256(def_path, circuit_data):
    """Hash macro instance name, raw DEF coordinates, and orientation."""
    macro_names = set(circuit_data['_macro_names'])
    component_start = re.compile(r'^\s*-\s+(\S+)\s+\S+')
    placement = re.compile(
        r'\+\s+(?:PLACED|FIXED)\s+'
        r'\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+(\S+)')
    records = {}
    current_name = None
    with open(def_path, encoding='utf-8', errors='replace') as stream:
        for line in stream:
            start = component_start.match(line)
            if start:
                current_name = start.group(1)
            match = placement.search(line)
            if not match or current_name not in macro_names:
                continue
            x, y, orientation = match.groups()
            records[current_name] = (int(x), int(y), orientation)
            current_name = None
    if set(records) != macro_names:
        missing = sorted(macro_names - set(records))
        raise ValueError(
            f'{def_path}: missing {len(missing)} macro placements')
    digest = hashlib.sha256()
    for name in sorted(records):
        x, y, orientation = records[name]
        digest.update(
            f'{name}\0{x}\0{y}\0{orientation}\n'.encode())
    return digest.hexdigest()


def read_stage_times(path):
    result = {}
    if not os.path.isfile(path):
        return result
    with open(path, newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            result[row['stage']] = float(row['seconds'])
    return result


def collect_rows(args):
    rows = []
    completeness = {}
    individual_macro_mobility = {}
    for circuit in CIRCUITS:
        circuit_root = os.path.join(args.artifact_root, circuit)
        benchmark_dir = resolve_benchmark_dir(args.benchmark_root, circuit)
        circuit_data = load_chipbench_circuit(benchmark_dir, use_reference=False)
        found = []
        circuit_placements = []
        for config in EXPECTED_CONFIGS:
            root = os.path.join(circuit_root, config)
            manifest_path = os.path.join(root, 'manifest.json')
            if not os.path.isfile(manifest_path):
                continue
            manifest = load_json(manifest_path)
            if (
                manifest.get('status') != 'success'
                or os.path.exists(os.path.join(root, 'failed_stage.txt'))
            ):
                continue
            stage_data = {}
            valid = True
            for stage, (filename, _) in STAGE_KEYS.items():
                path = os.path.join(root, 'stages', filename)
                if not os.path.isfile(path):
                    valid = False
                    break
                stage_data[stage] = load_json(path)
                prefix = STAGE_KEYS[stage][1]
                flow_error_count = stage_data[stage].get(
                    f'{prefix}__flow__errors__count')
                if (
                    isinstance(flow_error_count, bool)
                    or not isinstance(flow_error_count, (int, float))
                    or not math.isfinite(float(flow_error_count))
                    or float(flow_error_count) != 0.0
                ):
                    valid = False
                    break
            final_def = os.path.join(root, 'final.def')
            if not valid or not os.path.isfile(final_def):
                continue

            row = {'circuit': circuit, 'config': config}
            for stage, (_, prefix) in STAGE_KEYS.items():
                data = stage_data[stage]
                prefixes = ([prefix, 'globalplace'] if stage == 'prects'
                            else [prefix])
                row[f'{stage}_wns'] = metric_with_fallback(
                    data, prefixes, 'timing__setup__ws')
                row[f'{stage}_tns'] = metric_with_fallback(
                    data, prefixes, 'timing__setup__tns')
                row[f'{stage}_power'] = metric_with_fallback(
                    data, prefixes, 'power__total')
                row[f'{stage}_area'] = metric_with_fallback(
                    data, prefixes, 'design__core__area')
            required_metrics = [
                row[f'{stage}_{name}']
                for stage in STAGE_KEYS
                for name in ('wns', 'tns', 'power', 'area')
            ]
            if any(value is None or not math.isfinite(value)
                   for value in required_metrics):
                continue
            place = stage_data['prects']
            row['place_wirelength_estimated'] = metric(
                place, 'detailedplace', 'route__wirelength__estimated')
            route = stage_data['drt']
            row['drt_setup_violations'] = metric(
                route, 'finish', 'timing__drv__setup_violation_count')
            drt_stage = stage_data['drt']
            row['drt_drc_errors'] = metric(
                stage_data.get('drt_route', {}), 'detailedroute',
                'route__drc_errors')
            # 5_2_route carries the definitive DRC count.
            route_json = os.path.join(root, 'stages', '5_2_route.json')
            if os.path.isfile(route_json):
                detailed_route = load_json(route_json)
                flow_error_count = detailed_route.get(
                    'detailedroute__flow__errors__count')
                if (
                    isinstance(flow_error_count, bool)
                    or not isinstance(flow_error_count, (int, float))
                    or not math.isfinite(float(flow_error_count))
                    or float(flow_error_count) != 0.0
                ):
                    continue
                value = detailed_route.get('detailedroute__route__drc_errors')
                row['drt_drc_errors'] = float(value) if value is not None else None

            row['macro_hpwl'] = compute_macro_hpwl(final_def, circuit_data)
            circuit_placements.append(
                parse_macro_positions(final_def, circuit_data))
            row['macro_position_sha256'] = macro_position_sha256(
                final_def, circuit_data)
            row['macro_placement_sha256'] = macro_placement_sha256(
                final_def, circuit_data)
            row['final_def_sha256'] = file_sha256(final_def)
            times = read_stage_times(os.path.join(root, 'stage_times.tsv'))
            cumulative = 0.0
            for stage in ['floorplan', 'prects', 'cts', 'grt', 'drt', 'finish']:
                cumulative += times.get(stage, 0.0)
                row[f'{stage}_cumulative_hours'] = cumulative / 3600.0
            rows.append(row)
            found.append(config)
        completeness[circuit] = {
            'successful': len(found),
            'missing': [name for name in EXPECTED_CONFIGS if name not in found],
        }
        individual_macro_mobility[circuit] = (
            summarize_individual_macro_mobility(
                circuit_data['_macro_names'], circuit_placements))
    return rows, completeness, individual_macro_mobility


def safe_spearman(x, y):
    pairs = [(float(a), float(b)) for a, b in zip(x, y)
             if a is not None and b is not None
             and math.isfinite(float(a)) and math.isfinite(float(b))]
    if len(pairs) < 3:
        return None
    xa, ya = zip(*pairs)
    if np.std(xa) == 0 or np.std(ya) == 0:
        return None
    rho = stats.spearmanr(xa, ya).statistic
    return float(rho) if np.isfinite(rho) else None


def correlations(rows):
    by_circuit = defaultdict(list)
    for row in rows:
        by_circuit[row['circuit']].append(row)
    stage_sources = {
        'HPWL': ('macro_hpwl', 'macro_hpwl'),
        'Pre-CTS STA': ('prects_wns', 'prects_tns'),
        'Post CTS': ('cts_wns', 'cts_tns'),
        'Post GRT': ('grt_wns', 'grt_tns'),
    }
    output = []
    for circuit in CIRCUITS:
        group = by_circuit.get(circuit, [])
        for stage, (wns_key, tns_key) in stage_sources.items():
            output.append({
                'circuit': circuit, 'stage': stage, 'n': len(group),
                'rho_wns': safe_spearman(
                    [r.get(wns_key) for r in group],
                    [r.get('drt_wns') for r in group]),
                'rho_tns': safe_spearman(
                    [r.get(tns_key) for r in group],
                    [r.get('drt_tns') for r in group]),
            })
    return output


def bootstrap(rows, n_bootstrap, seed):
    rng = np.random.default_rng(seed)
    by_circuit = defaultdict(list)
    for row in rows:
        by_circuit[row['circuit']].append(row)
    keys = {
        'HPWL': ('macro_hpwl', 'macro_hpwl'),
        'Pre-CTS STA': ('prects_wns', 'prects_tns'),
        'Post CTS': ('cts_wns', 'cts_tns'),
        'Post GRT': ('grt_wns', 'grt_tns'),
    }
    result = {}
    for stage, (wns_key, tns_key) in keys.items():
        samples = {'wns': [], 'tns': []}
        for _ in range(n_bootstrap):
            values = {'wns': [], 'tns': []}
            # Hierarchical bootstrap: resample circuits, then placements
            # within each selected circuit. Repeated circuit draws remain
            # separate contributions to the cross-circuit mean.
            sampled_circuits = rng.choice(CIRCUITS, size=len(CIRCUITS),
                                          replace=True)
            for circuit in sampled_circuits:
                group = by_circuit.get(circuit, [])
                if len(group) < 3:
                    continue
                selected = [group[i] for i in rng.integers(0, len(group), len(group))]
                for metric_name, source, target in [
                    ('wns', wns_key, 'drt_wns'),
                    ('tns', tns_key, 'drt_tns'),
                ]:
                    rho = safe_spearman([r.get(source) for r in selected],
                                        [r.get(target) for r in selected])
                    if rho is not None:
                        values[metric_name].append(rho)
            for metric_name in samples:
                if values[metric_name]:
                    samples[metric_name].append(float(np.mean(values[metric_name])))
        result[stage] = {}
        for metric_name, values in samples.items():
            result[stage][metric_name] = {
                'mean': float(np.mean(values)) if values else None,
                'ci95_low': float(np.percentile(values, 2.5)) if values else None,
                'ci95_high': float(np.percentile(values, 97.5)) if values else None,
                'replicates': len(values),
            }
    return result


def write_csv(path, rows, fieldnames):
    with open(path, 'w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def placement_identity_groups(rows):
    """Account for weight vectors that converge to one macro placement."""
    result = {}
    collision_rows = []
    for circuit in CIRCUITS:
        grouped = defaultdict(list)
        for row in rows:
            if row['circuit'] == circuit:
                grouped[row['macro_placement_sha256']].append(row)
        groups = []
        for macro_hash, members in sorted(grouped.items()):
            configs = sorted(row['config'] for row in members)
            final_hashes = sorted({
                row['final_def_sha256'] for row in members})
            item = {
                'macro_placement_sha256': macro_hash,
                'configuration_count': len(members),
                'configs': configs,
                'macro_position_sha256s': sorted({
                    row['macro_position_sha256'] for row in members}),
                'final_def_sha256s': final_hashes,
                'identical_final_def': len(final_hashes) == 1,
            }
            groups.append(item)
            if len(members) > 1:
                collision_rows.append({
                    'circuit': circuit,
                    'configuration_count': len(members),
                    'configs': ';'.join(configs),
                    'macro_placement_sha256': macro_hash,
                    'macro_position_hash_count': len({
                        row['macro_position_sha256'] for row in members}),
                    'final_def_hash_count': len(final_hashes),
                    'final_def_sha256s': ';'.join(final_hashes),
                })
        result[circuit] = groups
    return result, collision_rows


def analysis_is_complete(
        observed_placements, expected_placements, plot_ok,
        all_individual_macros_mobile, all_stage_label_content_valid,
        uniqueness_claim_reproduced, bootstrap_requested, bootstrap_seed):
    """Return whether every requirement for a successful analysis is met."""
    return (
        observed_placements == expected_placements
        and plot_ok
        and all_individual_macros_mobile
        and all_stage_label_content_valid
        and uniqueness_claim_reproduced
        and bootstrap_requested == REQUIRED_BOOTSTRAP
        and bootstrap_seed == REQUIRED_BOOTSTRAP_SEED)


def placement_uniqueness_reproduced(
        observed_placements, final_def_counts, macro_placement_counts,
        macro_position_counts):
    """Require every routed artifact and both macro identities to be unique."""
    expected_count = len(CIRCUITS) * len(EXPECTED_CONFIGS)
    expected_circuits = set(CIRCUITS)
    return (
        observed_placements == expected_count
        and all(
            set(counts) == expected_circuits
            and all(value == len(EXPECTED_CONFIGS)
                    for value in counts.values())
            for counts in (
                final_def_counts,
                macro_placement_counts,
                macro_position_counts,
            )
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact_root', required=True)
    parser.add_argument('--benchmark_root', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument(
        '--bootstrap', type=int, default=REQUIRED_BOOTSTRAP)
    parser.add_argument(
        '--seed', type=int, default=REQUIRED_BOOTSTRAP_SEED)
    args = parser.parse_args()
    args.artifact_root = os.path.abspath(os.path.expanduser(args.artifact_root))
    args.benchmark_root = os.path.abspath(os.path.expanduser(args.benchmark_root))
    args.output_dir = os.path.abspath(os.path.expanduser(args.output_dir))
    os.makedirs(args.output_dir, exist_ok=True)

    rows, completeness, individual_macro_mobility = collect_rows(args)
    corr = correlations(rows)
    intervals = bootstrap(rows, args.bootstrap, args.seed)

    placement_fields = sorted({key for row in rows for key in row})
    write_csv(os.path.join(args.output_dir, 'per_placement_metrics.csv'),
              rows, placement_fields)
    write_csv(os.path.join(args.output_dir, 'per_circuit_correlations.csv'),
              corr, ['circuit', 'stage', 'n', 'rho_wns', 'rho_tns'])
    identity_groups, collision_rows = placement_identity_groups(rows)
    write_csv(
        os.path.join(args.output_dir, 'placement_collisions.csv'),
        collision_rows,
        ['circuit', 'configuration_count', 'configs',
         'macro_placement_sha256', 'macro_position_hash_count',
         'final_def_hash_count',
         'final_def_sha256s'])

    reference_rows = []
    for stage in ['HPWL', 'Pre-CTS STA', 'Post CTS', 'Post GRT']:
        actual_by_circuit = {
            row['circuit']: row['rho_wns'] for row in corr
            if row['stage'] == stage
        }
        for circuit, reference in zip(CIRCUITS,
                                      MANUSCRIPT_WNS_REFERENCE[stage]):
            actual = actual_by_circuit.get(circuit)
            reference_rows.append({
                'stage': stage, 'circuit': circuit,
                'manuscript_rho_wns': reference,
                'reproduced_rho_wns': actual,
                'delta': actual - reference if actual is not None else None,
            })
    write_csv(os.path.join(args.output_dir,
                           'manuscript_wns_comparison.csv'),
              reference_rows,
              ['stage', 'circuit', 'manuscript_rho_wns',
               'reproduced_rho_wns', 'delta'])

    stage_order = ['HPWL', 'Pre-CTS STA', 'Post CTS', 'Post GRT']
    averages = {}
    for stage in stage_order:
        stage_rows = [row for row in corr if row['stage'] == stage]
        averages[stage] = {
            metric_name: float(np.mean([row[metric_name] for row in stage_rows
                                        if row[metric_name] is not None]))
            for metric_name in ['rho_wns', 'rho_tns']
        }

    runtime_map = {
        'HPWL': 'floorplan_cumulative_hours',
        'Pre-CTS STA': 'prects_cumulative_hours',
        'Post CTS': 'cts_cumulative_hours',
        'Post GRT': 'grt_cumulative_hours',
        'Post DRT': 'finish_cumulative_hours',
    }
    runtimes = {
        stage: float(np.mean([row[key] for row in rows if row.get(key) is not None]))
        if rows else None
        for stage, key in runtime_map.items()
    }
    unique_final_def_counts = {
        circuit: len({row['final_def_sha256'] for row in rows
                      if row['circuit'] == circuit})
        for circuit in CIRCUITS
    }
    unique_macro_placement_counts = {
        circuit: len({row['macro_placement_sha256'] for row in rows
                      if row['circuit'] == circuit})
        for circuit in CIRCUITS
    }
    unique_macro_position_counts = {
        circuit: len({row['macro_position_sha256'] for row in rows
                      if row['circuit'] == circuit})
        for circuit in CIRCUITS
    }
    duplicate_configuration_counts = {
        circuit: completeness[circuit]['successful']
        - unique_macro_placement_counts[circuit]
        for circuit in CIRCUITS
    }
    uniqueness_claim_reproduced = placement_uniqueness_reproduced(
        len(rows), unique_final_def_counts, unique_macro_placement_counts,
        unique_macro_position_counts,
    )
    stage_label_content = {}
    for circuit in CIRCUITS:
        circuit_rows = [
            row for row in rows if row['circuit'] == circuit]
        stage_label_content[circuit] = {}
        for stage in STAGE_KEYS:
            unique_counts = {
                metric_name: len({
                    row[f'{stage}_{metric_name}']
                    for row in circuit_rows
                })
                for metric_name in ('wns', 'tns', 'power', 'area')
            }
            label_vector_count = len({
                (row[f'{stage}_wns'], row[f'{stage}_tns'],
                 row[f'{stage}_power'])
                for row in circuit_rows
            })
            stage_label_content[circuit][stage] = {
                'sample_count': len(circuit_rows),
                'unique_counts': unique_counts,
                'unique_ppa_vector_count': label_vector_count,
                'ppa_vectors_not_collapsed': label_vector_count > 1,
                'individual_ppa_fields_not_collapsed': all(
                    unique_counts[metric_name] > 1
                    for metric_name in ('wns', 'tns', 'power')),
                'core_area_fixed': unique_counts['area'] == 1,
            }
    all_individual_macros_mobile = (
        set(individual_macro_mobility) == set(CIRCUITS)
        and all(item['passed']
                for item in individual_macro_mobility.values()))
    all_stage_label_content_valid = all(
        stage['sample_count'] == len(EXPECTED_CONFIGS)
        and stage['ppa_vectors_not_collapsed']
        and stage['individual_ppa_fields_not_collapsed']
        and stage['core_area_fixed']
        for circuit in stage_label_content.values()
        for stage in circuit.values())
    summary = {
        'artifact_root': args.artifact_root,
        'bootstrap_requested': args.bootstrap,
        'bootstrap_seed': args.seed,
        'expected_circuits': CIRCUITS,
        'expected_configs_per_circuit': len(EXPECTED_CONFIGS),
        'expected_placements': len(CIRCUITS) * len(EXPECTED_CONFIGS),
        'observed_placements': len(rows),
        'completeness': completeness,
        'unique_final_def_counts': unique_final_def_counts,
        'unique_macro_position_counts': unique_macro_position_counts,
        'unique_macro_placement_counts': unique_macro_placement_counts,
        'duplicate_configuration_counts': duplicate_configuration_counts,
        'placement_identity_groups': identity_groups,
        'individual_macro_mobility': individual_macro_mobility,
        'all_individual_macros_mobile': all_individual_macros_mobile,
        'stage_label_content': stage_label_content,
        'all_stage_label_content_valid': all_stage_label_content_valid,
        'manuscript_200_unique_placements_reproduced':
            uniqueness_claim_reproduced,
        'average_correlations': averages,
        'average_cumulative_runtime_hours': runtimes,
        'bootstrap': intervals,
        'manuscript_wns_reference': MANUSCRIPT_WNS_REFERENCE,
    }
    with open(os.path.join(args.output_dir, 'summary.json'), 'w', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)

    tex_path = os.path.join(args.output_dir, 'table_rank_corr.tex')
    with open(tex_path, 'w', encoding='utf-8') as stream:
        stream.write('\\begin{tabular}{lrrr}\n\\toprule\n')
        stream.write('Stage & $\\rho_{\\mathrm{WNS}}$ & '
                     '$\\rho_{\\mathrm{TNS}}$ & Time (hrs) \\\\\n')
        stream.write('\\midrule\n')
        for stage in stage_order:
            values = averages[stage]
            stream.write(f'{stage} & {values["rho_wns"]:+.3f} & '
                         f'{values["rho_tns"]:+.3f} & {runtimes[stage]:.3f} \\\\\n')
        stream.write(f'Post DRT & 1.000 & 1.000 & {runtimes["Post DRT"]:.3f} \\\\\n')
        stream.write('\\bottomrule\n\\end{tabular}\n')

    wide_tex_path = os.path.join(args.output_dir,
                                 'table_rank_corr_wns_wide.tex')
    display_names = {
        'bp_be': 'bp\\_be', 'bp_fe': 'bp\\_fe',
        'bp_be12': 'bp\\_be12', 'isa_npu': 'isa\\_npu',
        'swerv': 'swerv', 'vga_lcd': 'vga\\_lcd',
        'ethernet': 'ether', 'dft68': 'dft68',
        'mor1kx': 'mor1kx', 'ariane133': 'ari133',
    }
    with open(wide_tex_path, 'w', encoding='utf-8') as stream:
        stream.write('\\begin{tabular}{l' + 'r' * (len(CIRCUITS) + 2)
                     + '}\n\\toprule\n')
        stream.write('Stage & ' + ' & '.join(display_names[c]
                                               for c in CIRCUITS)
                     + ' & Avg & Time (hrs) \\\\\n')
        stream.write(' & ' + ' & '.join(f'({MACRO_COUNTS[c]})'
                                         for c in CIRCUITS)
                     + ' & & \\\\\n\\midrule\n')
        for stage in stage_order:
            stage_rows = {row['circuit']: row for row in corr
                          if row['stage'] == stage}
            values = [stage_rows[c]['rho_wns'] for c in CIRCUITS]
            rendered = ['--' if value is None else f'{value:+.3f}'
                        for value in values]
            stream.write(f'{stage} & ' + ' & '.join(rendered)
                         + f' & {averages[stage]["rho_wns"]:+.3f}'
                         + f' & {runtimes[stage]:.3f} \\\\\n')
        stream.write('Post DRT & ' + ' & '.join(['1.000'] * len(CIRCUITS))
                     + f' & 1.000 & {runtimes["Post DRT"]:.3f} \\\\\n')
        stream.write('\\bottomrule\n\\end{tabular}\n')

    placeholders = {
        'RHO_CI_LOW': intervals['Post GRT']['wns']['ci95_low'],
        'RHO_CI_HIGH': intervals['Post GRT']['wns']['ci95_high'],
        'POST_GRT_AVG_RHO_WNS': averages['Post GRT']['rho_wns'],
        'POST_GRT_AVG_RHO_TNS': averages['Post GRT']['rho_tns'],
        'POST_GRT_AVG_HOURS': runtimes['Post GRT'],
        'POST_DRT_AVG_HOURS': runtimes['Post DRT'],
    }
    with open(os.path.join(args.output_dir, 'manuscript_values.json'), 'w',
              encoding='utf-8') as stream:
        json.dump(placeholders, stream, indent=2, sort_keys=True)

    plot_ok = True
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        x = np.arange(len(stage_order))
        width = 0.36
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        ax.bar(x - width / 2, [averages[s]['rho_wns'] for s in stage_order],
               width, label='WNS')
        ax.bar(x + width / 2, [averages[s]['rho_tns'] for s in stage_order],
               width, label='TNS')
        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_xticks(x, stage_order, rotation=18, ha='right')
        ax.set_ylabel('Average Spearman correlation with post-DRT')
        ax.set_ylim(-1, 1)
        ax.legend()
        fig.tight_layout()
        for ext in ['png', 'pdf']:
            fig.savefig(os.path.join(args.output_dir,
                                     f'label_fidelity_correlations.{ext}'), dpi=200)
        plt.close(fig)
    except Exception as exc:
        plot_ok = False
        with open(os.path.join(args.output_dir, 'plot_error.txt'), 'w', encoding='utf-8') as stream:
            stream.write(f'{type(exc).__name__}: {exc}\n')

    complete = analysis_is_complete(
        len(rows), len(CIRCUITS) * len(EXPECTED_CONFIGS), plot_ok,
        all_individual_macros_mobile, all_stage_label_content_valid,
        uniqueness_claim_reproduced, args.bootstrap, args.seed)
    analysis_files = {}
    for name in ANALYSIS_OUTPUTS:
        path = os.path.join(args.output_dir, name)
        if os.path.isfile(path):
            analysis_files[name] = {
                'bytes': os.path.getsize(path),
                'sha256': file_sha256(path),
            }
    manifest = {
        'status': (
            'success'
            if complete and set(analysis_files) == set(ANALYSIS_OUTPUTS)
            else 'incomplete'
        ),
        'artifact_root': args.artifact_root,
        'benchmark_root': args.benchmark_root,
        'bootstrap_requested': args.bootstrap,
        'bootstrap_seed': args.seed,
        'expected_files': ANALYSIS_OUTPUTS,
        'files': analysis_files,
    }
    manifest_path = os.path.join(args.output_dir, 'analysis_manifest.json')
    temporary_manifest = manifest_path + '.tmp'
    with open(temporary_manifest, 'w', encoding='utf-8') as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
    os.replace(temporary_manifest, manifest_path)
    print(json.dumps({
        'observed_placements': len(rows),
        'complete': complete,
        'plot_ok': plot_ok,
        'unique_macro_placement_counts': unique_macro_placement_counts,
        'all_individual_macros_mobile': all_individual_macros_mobile,
        'all_stage_label_content_valid': all_stage_label_content_valid,
        'manuscript_200_unique_placements_reproduced':
            uniqueness_claim_reproduced,
        'average_correlations': averages,
    }, indent=2))
    if not complete:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
