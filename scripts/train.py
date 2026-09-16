#!/usr/bin/env python3
"""
Train the PPAPlace dual-stream predictor.

Supports two modes:
  - train_all: train on all circuits, save checkpoint for deployment.
  - loco: leave-one-circuit-out cross-validation.

Usage:
    python scripts/train.py --circuits bp_fe,ethernet,dft68 --epochs 200
    python scripts/train.py --mode loco --circuits bp_fe,ethernet,dft68
"""

import os
import sys
import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.optim as optim

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ppaplace.model import PPAPredictor
from ppaplace.checkpoint import checkpoint_exposure, load_predictor, portable_metadata
from ppaplace.data import (
    load_chipbench_circuit,
    load_grt_json,
    parse_placement_state,
)
from ppaplace.features import (
    compute_mixed_size_spatial_grid,
    compute_node_features,
)
from ppaplace.representation import FEATURE_VERSION, extract_features
from ppaplace.targets import TARGET_CONVENTION, fit_normalization, normalize_targets, normal_rank_targets, ranking_metrics
from ppaplace.loss import PPALoss


def parse_macro_positions(def_path, circuit_data):
    """Extract normalized macro positions from a DEF file."""
    try:
        return parse_placement_state(
            def_path, circuit_data)['macro_positions']
    except (OSError, ValueError):
        return None


def load_circuit_samples(circuit_name, circuit_data, data_dir,
                         feature_version=FEATURE_VERSION, feature_device='cpu',
                         feature_config=None):
    """Load all (DEF, GRT JSON) pairs for one circuit."""
    grt_dir = os.path.join(data_dir, 'grt_jsons')
    if not os.path.isdir(grt_dir):
        raise FileNotFoundError(grt_dir)

    samples = []

    for fname in sorted(os.listdir(grt_dir)):
        if not fname.endswith('.json'):
            continue
        cfg_name = fname.replace('_dp_grt.json', '').replace('_grt.json', '')
        if cfg_name.startswith('dp_'):
            def_file = f"{cfg_name[3:]}.def"
        elif cfg_name.endswith('_final'):
            def_file = f"{cfg_name}.def"
        else:
            def_file = f"{cfg_name}_final.def"
        def_path = os.path.join(data_dir, def_file)
        if not os.path.exists(def_path):
            raise FileNotFoundError(f'Label {fname} has no matching DEF: {def_path}')

        try:
            ppa = load_grt_json(os.path.join(grt_dir, fname))
            placement = parse_placement_state(def_path, circuit_data)
            if feature_version == FEATURE_VERSION:
                node, grid = extract_features(placement, circuit_data,
                    feature_device, **(feature_config or {}))
            elif feature_version == 'static_legacy':
                node = compute_node_features(placement['macro_positions'],
                    placement['macro_sizes'], placement['macro_nets'])
                grid = compute_mixed_size_spatial_grid(placement)
            else:
                raise ValueError(f'Unsupported feature version: {feature_version}')
            samples.append({
                'node_features': node,
                'edge_index': circuit_data['edge_index'],
                'edge_weights': circuit_data['edge_weights'],
                'spatial_grid': grid,
                'ppa_label': np.array([ppa['WNS'], ppa['TNS'], ppa['Power'], ppa['Area']],
                                      dtype=np.float64),
                'circuit_id': circuit_name,
                'sample_id': cfg_name,
            })
        except Exception as exc:
            raise ValueError(f'Cannot load {circuit_name}/{fname}: {exc}') from exc

    print(f"  {circuit_name}: {len(samples)} samples loaded")
    return samples


def build_circuit_tensors(samples, device):
    """Group samples by circuit_id and stack into tensors."""
    groups = {}
    for s in samples:
        groups.setdefault(s['circuit_id'], []).append(s)

    result = {}
    for cid, group in groups.items():
        result[cid] = (
            torch.tensor(np.stack([s['node_features'] for s in group]),
                         dtype=torch.float32).to(device),
            torch.tensor(np.stack([s['spatial_grid'] for s in group]),
                         dtype=torch.float32).to(device),
            torch.tensor(np.stack([s['ppa_label'] for s in group]),
                         dtype=torch.float64).to(device),
            torch.tensor(group[0]['edge_index'], dtype=torch.long).to(device),
            torch.tensor(group[0]['edge_weights'], dtype=torch.float32).to(device),
        )
    return result


def compute_norm_stats(circuit_tensors):
    """Per-circuit z-score statistics."""
    return {
        cid: fit_normalization(tg)
        for cid, (_, _, tg, _, _) in circuit_tensors.items()
    }


def train_epoch(model, circuit_tensors, norm_stats, optimizer,
                lambda_rank, device, batch_size=32, rank_loss='hinge', target_transform='standardize'):
    """One epoch: same-circuit batching with round-robin and ranking loss."""
    model.train()
    circuit_ids = list(circuit_tensors.keys())

    norm_targets = {}
    for cid in circuit_ids:
        _, _, targets, _, _ = circuit_tensors[cid]
        if target_transform == 'normal_rank':
            norm_targets[cid] = normal_rank_targets(targets)
        elif target_transform == 'standardize':
            mean, std = norm_stats[cid]
            norm_targets[cid] = normalize_targets(targets, mean, std)
        else:
            raise ValueError(f'Unknown target transform: {target_transform}')

    # Round-robin batches
    batch_lists = {}
    for cid in circuit_ids:
        N = circuit_tensors[cid][0].size(0)
        perm = torch.randperm(N, device=device)
        batch_lists[cid] = [perm[s:s + batch_size]
                            for s in range(0, N, batch_size)]

    all_batches = []
    max_batches = max(len(bl) for bl in batch_lists.values())
    for i in range(max_batches):
        for cid in circuit_ids:
            if i < len(batch_lists[cid]):
                all_batches.append((cid, batch_lists[cid][i]))

    total_loss, n_batches = 0.0, 0
    for cid, idx in all_batches:
        nf, sp, _, ei, ew = circuit_tensors[cid]
        tn = norm_targets[cid]
        optimizer.zero_grad()
        pred = model(nf[idx], ei, sp[idx], ew)

        loss, _, _ = PPALoss(lambda_rank, ranking=rank_loss)(pred, tn[idx])
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite training loss on {cid}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def evaluate_circuit(model, node_feats, spatials, targets, edge_index,
                     device, batch_size=32, edge_weight=None):
    """Ranking metrics (Kendall tau, Spearman rho) on one circuit."""
    model.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, node_feats.size(0), batch_size):
            preds.append(model(node_feats[s:s + batch_size], edge_index,
                               spatials[s:s + batch_size], edge_weight))
    pred_np = torch.cat(preds).cpu().numpy()
    target_np = targets.cpu().numpy()

    return ranking_metrics(target_np, pred_np)


def warm_start(path, feature_config, target_transform, readout, validation,
               testing, device):
    """Load weights without reusing optimizer state or leaking training examples."""
    model, source = load_predictor(path, device)
    if 'ensemble_members' in source:
        raise ValueError('Fine-tune individual ensemble members separately')
    if (source.get('feature_version') != FEATURE_VERSION
            or source.get('feature_config') != feature_config
            or source.get('target_convention') != TARGET_CONVENTION
            or source.get('target_transform', 'standardize') != target_transform):
        raise ValueError('Warm-start checkpoint features or target semantics differ')
    if readout is not None and model.model_config.get('readout', 'mean') != readout:
        raise ValueError('Warm-start readout differs; omit --readout to preserve it')
    if not isinstance(source.get('split'), dict) or not all(
            key in source['split'] for key in ('train', 'validation', 'test')):
        raise ValueError('Warm-start checkpoint requires recorded data partitions')
    exposed, exposed_groups = checkpoint_exposure(source)
    current_validation = {(s['circuit_id'], s['sample_id']) for s in validation}
    current_test = {(s['circuit_id'], s['sample_id']) for s in testing}
    if current_validation & exposed['train']:
        raise ValueError('Validation contains examples previously used for training')
    if current_test & (exposed['train'] | exposed['validation']):
        raise ValueError('Test contains examples previously used for training or selection')
    current_groups = partition_groups({'validation': validation, 'test': testing})
    if set(current_groups['validation']) & exposed_groups['train']:
        raise ValueError('Validation contains placement groups previously used for training')
    if set(current_groups['test']) & (exposed_groups['train'] | exposed_groups['validation']):
        raise ValueError('Test contains placement groups previously used for training or selection')
    initialization = dict(kind='pretrained_weights', checkpoint=str(Path(path).resolve()),
                          source_epoch=source.get('epoch'), optimizer_state_reused=False)
    lineage = {key: sorted(values) for key, values in exposed.items()}
    if any(exposed_groups.values()):
        lineage['groups'] = {key: sorted(values) for key, values in exposed_groups.items()}
    return model, initialization, lineage


def timing_validation_score(metrics):
    scores = [m[name]['spearman_rho'] for m in metrics.values()
              for name in ('WNS', 'TNS') if not m[name]['constant_target']]
    return float(np.mean([s if s is not None else 0.0 for s in scores])) if scores else 0.


def main():
    parser = argparse.ArgumentParser(description='Train PPAPlace predictor')
    parser.add_argument('--data_root', default='data',
                        help='Root directory containing circuit data')
    parser.add_argument('--circuits', required=True,
                        help='Comma-separated circuit names')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--lambda_rank', type=float, default=0.5)
    parser.add_argument('--rank_loss', choices=['hinge', 'logistic'], default='hinge')
    parser.add_argument('--target_transform', choices=['standardize', 'normal_rank'], default='standardize',
                        help='Training-only cost transform; normal_rank limits outlier influence')
    parser.add_argument('--readout', choices=['mean', 'mean_max'],
                        help='Graph/spatial pooling; mean_max retains peak responses alongside averages')
    parser.add_argument('--initialize_from', type=Path,
                        help='Fine-tune one compatible checkpoint; epoch0 remains a validation candidate')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--mode', default='train_all',
                        choices=['train_all', 'loco'])
    parser.add_argument('--save', default='checkpoints/ppaplace.pt')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--eval_every', type=int, default=25)
    parser.add_argument('--cache_dir', type=Path, help='Feature caches from prepare_features.py')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--split_seed', type=int,
                        help='Optional fixed data-split seed when comparing model initializations')
    parser.add_argument('--validation_fraction', type=float, default=0.15)
    parser.add_argument('--test_fraction', type=float, default=0.15)
    parser.add_argument('--patience', type=int, default=40)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()

    if args.initialize_from:
        if args.mode != 'train_all':
            parser.error('Warm starts require train_all; a shared pretrained model invalidates LOCO')
        if Path(args.save).resolve() == args.initialize_from.resolve() or Path(args.save).exists():
            parser.error('Warm starts require a new output path, distinct from the source checkpoint')

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if not (0 < args.validation_fraction < 1 and 0 <= args.test_fraction < 1
            and args.validation_fraction + args.test_fraction < 1):
        parser.error('Require validation > 0 and validation + test < 1')
    device = torch.device(args.device)
    circuit_list = [c.strip() for c in args.circuits.split(',')]

    # Load all circuit data
    all_samples = []
    feature_config = {}
    for cname in circuit_list:
        if args.cache_dir:
            samples, config = load_feature_cache(args.cache_dir / f'{cname}.npz', cname)
            if feature_config and config != feature_config:
                raise ValueError('Cannot mix different feature configurations')
            feature_config = config
            all_samples.extend(samples)
            continue
        chipbench_dir = os.path.join(args.data_root, 'chipbench', cname)
        data_dir = os.path.join(args.data_root, 'dreamplace', cname)
        cdata = load_chipbench_circuit(chipbench_dir)
        all_samples.extend(load_circuit_samples(cname, cdata, data_dir,
                                                feature_device=device))

    print(f"Total: {len(all_samples)} samples across {len(circuit_list)} circuits")

    if len(all_samples) < 10:
        raise ValueError('Not enough samples')

    def create_model():
        return PPAPredictor(node_feat_dim=8, grid_channels=5, hidden_dim=128,
                            n_heads=4, n_gat_layers=4, embed_dim=256,
                            dropout=0.1, readout=args.readout or 'mean').to(device)

    folds = [None] if args.mode == 'train_all' else circuit_list
    if args.mode == 'loco' and len(circuit_list) < 2:
        raise ValueError('LOCO requires at least two circuits')
    for held_out in folds:
        available = [s for s in all_samples if s['circuit_id'] != held_out]
        split_seed = args.seed if args.split_seed is None else args.split_seed
        training, validation, testing = split_samples(available, split_seed,
            args.validation_fraction, 0.0 if held_out else args.test_fraction)
        if held_out:
            testing = [s for s in all_samples if s['circuit_id'] == held_out]
        save = Path(args.save)
        if held_out:
            save = save.with_name(f'{save.stem}_loco_{held_out}{save.suffix}')
        save.parent.mkdir(parents=True, exist_ok=True)
        ct = build_circuit_tensors(training, device)
        vc = build_circuit_tensors(validation, device)
        ns = compute_norm_stats(ct)
        initialization, ancestry = dict(kind='random_weights'), None
        if args.initialize_from:
            model, initialization, ancestry = warm_start(args.initialize_from,
                feature_config, args.target_transform, args.readout, validation, testing, device)
        else:
            model = create_model()
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        best_score, best_epoch, history = -float('inf'), 0, []
        started = time.monotonic()
        print(f'Split: train={len(training)}, validation={len(validation)}, test={len(testing)}', flush=True)

        def save_checkpoint(epoch, score):
            checkpoint = dict(model_state_dict=model.state_dict(),
                model_config=model.model_config, feature_version=FEATURE_VERSION,
                feature_config=feature_config, target_convention=TARGET_CONVENTION,
                target_transform=args.target_transform,
                norm_stats={cid: {'mean': m.cpu().tolist(), 'std': s.cpu().tolist()}
                            for cid, (m, s) in ns.items()} if args.target_transform == 'standardize' else {},
                circuits=list(ct), seed=args.seed, epoch=epoch,
                validation_score=score, training_args=portable_metadata(vars(args)),
                initialization=initialization,
                split={name: [(s['circuit_id'], s['sample_id']) for s in subset]
                       for name, subset in [('train', training), ('validation', validation), ('test', testing)]})
            groups = partition_groups({'train': training, 'validation': validation, 'test': testing})
            if any(groups.values()):
                checkpoint['split_groups'] = groups
            if ancestry is not None:
                checkpoint['training_ancestry'] = ancestry
            torch.save(checkpoint, save)

        if args.initialize_from:
            metrics = evaluate_groups(model, vc, device, args.batch_size)
            best_score = timing_validation_score(metrics)
            history.append(dict(epoch=0, loss=None, validation_timing_rho=best_score,
                elapsed_seconds=time.monotonic() - started, metrics=metrics))
            save_checkpoint(0, best_score)
            print(f'Epoch    0 pretrained validation_rho={best_score:+.4f}', flush=True)
        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(model, ct, ns, optimizer, args.lambda_rank, device,
                               args.batch_size, args.rank_loss, args.target_transform)
            scheduler.step()
            if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
                metrics = evaluate_groups(model, vc, device, args.batch_size)
                score = timing_validation_score(metrics)
                entry = dict(epoch=epoch, loss=loss, validation_timing_rho=score,
                             elapsed_seconds=time.monotonic() - started, metrics=metrics)
                history.append(entry)
                print(f'Epoch {epoch:4d} loss={loss:.6f} validation_rho={score:+.4f} '
                      f'elapsed={entry["elapsed_seconds"]:.1f}s', flush=True)
                if score > best_score:
                    best_score, best_epoch = score, epoch
                    save_checkpoint(epoch, score)
                save.with_suffix('.history.json').write_text(json.dumps(history, indent=2))
                if args.patience and epoch - best_epoch >= args.patience:
                    break
        checkpoint = torch.load(save, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        test_metrics = evaluate_groups(model, build_circuit_tensors(testing, device), device, args.batch_size) if testing else {}
        report = dict(checkpoint=str(save), best_epoch=best_epoch,
                      validation_score=best_score, test_metrics=test_metrics,
                      initialization=initialization,
                      feature_version=FEATURE_VERSION, target_convention=TARGET_CONVENTION,
                      target_transform=args.target_transform,
                      split_counts={'train': len(training), 'validation': len(validation), 'test': len(testing)})
        save.with_suffix('.evaluation.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
        del model, optimizer, ct, vc
        torch.cuda.empty_cache()


def load_feature_cache(path, circuit_name):
    with np.load(path, allow_pickle=False) as cache:
        meta = json.loads(str(cache['metadata']))
        if meta['feature_version'] != FEATURE_VERSION or meta['circuit'] != circuit_name:
            raise ValueError(f'Incompatible feature cache: {path}')
        if meta.get('training_ready') is False:
            raise ValueError(f'Native feature export is incomplete and cannot be used for training: {path}')
        if 'export_manifest' in meta:
            manifest_path = Path(path).parent / meta['export_manifest']
            if not manifest_path.is_file():
                raise ValueError(f'Native feature export has no completed manifest: {path}')
            manifest = json.loads(manifest_path.read_text())
            if (manifest.get('training_ready') is not True
                    or manifest['circuits'][circuit_name]['cache'] != Path(path).name):
                raise ValueError(f'Native feature export manifest is incomplete or mismatched: {path}')
        n = len(cache['sample_ids'])
        arrays = {k: cache[k] for k in ('node_features', 'spatial_grid', 'targets', 'edge_index', 'edge_weights', 'sample_ids')}
        if len(set(arrays['sample_ids'].tolist())) != n:
            raise ValueError(f'Duplicate sample IDs: {path}')
        if any(not np.isfinite(arrays[k]).all() for k in ('node_features', 'spatial_grid', 'targets')):
            raise ValueError(f'Non-finite cache: {path}')
        samples = [dict(node_features=arrays['node_features'][i], spatial_grid=arrays['spatial_grid'][i],
                       ppa_label=arrays['targets'][i], edge_index=arrays['edge_index'],
                       edge_weights=arrays['edge_weights'], circuit_id=circuit_name,
                       sample_id=str(arrays['sample_ids'][i])) for i in range(n)]
        if meta.get('split_unit') == 'placement_group' and 'group_ids' not in cache:
            raise ValueError(f'Grouped feature cache has no group identities: {path}')
        if 'group_ids' in cache:
            ids = cache['group_ids']
            if ids.shape != (n,) or any(not isinstance(g, str) or not g.strip() for g in ids.tolist()):
                raise ValueError(f'Invalid placement group identities: {path}')
            for row, group_id in zip(samples, ids.tolist()):
                row['group_id'] = group_id
        if meta.get('fixed_partitions') and 'partitions' not in cache:
            raise ValueError(f'Feature cache is missing its fixed partitions: {path}')
        if 'partitions' in cache:
            partitions = cache['partitions']
            if partitions.shape != (n,) or not set(partitions.tolist()) <= {'train', 'validation', 'test'}:
                raise ValueError(f'Invalid fixed partitions in feature cache: {path}')
            for row, partition in zip(samples, partitions.tolist()):
                row['declared_partition'] = partition
    return samples, meta['feature_config']


def partition_groups(partitions):
    return {name: sorted({(s['circuit_id'], s['group_id']) for s in subset if 'group_id' in s})
            for name, subset in partitions.items()}


def split_placement_groups(samples, rng, validation_fraction, test_fraction):
    """Keep related placements together; select groups without reading labels."""
    groups = {}
    for row in samples:
        name = row.get('group_id')
        if not isinstance(name, str) or not name.strip():
            raise ValueError('Every sample in a grouped circuit requires a placement group ID')
        groups.setdefault(name, []).append(row)
    names = sorted(groups)
    order = [names[i] for i in rng.permutation(len(names))]
    nv = max(1, round(len(names) * validation_fraction))
    nt = max(1, round(len(names) * test_fraction)) if test_fraction else 0
    # Each nonempty partition needs at least two examples for ranking metrics.
    while nv < len(names) and sum(len(groups[k]) for k in order[:nv]) < 2:
        nv += 1
    while nt and nv + nt < len(names) and sum(len(groups[k]) for k in order[nv:nv + nt]) < 2:
        nt += 1
    subsets = [[row for name in selection for row in groups[name]] for selection in
               (order[nv + nt:], order[:nv], order[nv:nv + nt])]
    if nv + nt >= len(names) or any(len(s) < 2 for s in subsets[:2]) or (nt and len(subsets[2]) < 2):
        raise ValueError('Not enough independent placement groups for the requested split')
    return subsets


def split_samples(samples, seed, validation_fraction, test_fraction):
    rng = np.random.default_rng(seed)
    training, validation, testing = [], [], []
    for circuit in sorted({s['circuit_id'] for s in samples}):
        group = sorted([s for s in samples if s['circuit_id'] == circuit], key=lambda s: s['sample_id'])
        if any('group_id' in s for s in group):
            train_group, val_group, test_group = split_placement_groups(
                group, rng, validation_fraction, test_fraction)
            training.extend(train_group)
            validation.extend(val_group)
            testing.extend(test_group)
            continue
        n = len(group)
        nv, nt = max(2, round(n * validation_fraction)), round(n * test_fraction)
        if nv + nt >= n:
            raise ValueError(f'Not enough samples for split: {circuit}')
        permutation = rng.permutation(n)
        validation.extend(group[i] for i in permutation[:nv])
        testing.extend(group[i] for i in permutation[nv:nv + nt])
        training.extend(group[i] for i in permutation[nv + nt:])
    for name, rows in [('train', training), ('validation', validation), ('test', testing)]:
        if any(row.get('declared_partition', name) != name for row in rows):
            raise ValueError('Requested split differs from the fixed development partitions')
    return training, validation, testing


def evaluate_groups(model, groups, device, batch_size=32):
    return {cid: evaluate_circuit(model, nf, sp, tg, ei, device, batch_size, ew)
            for cid, (nf, sp, tg, ei, ew) in groups.items()}


if __name__ == '__main__':
    main()
