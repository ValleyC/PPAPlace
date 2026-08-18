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
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ppaplace.model import PPAPredictor
from ppaplace.data import (
    load_chipbench_circuit,
    load_grt_json,
    parse_placement_state,
)
from ppaplace.features import (
    compute_mixed_size_spatial_grid,
    compute_node_features,
)


def parse_macro_positions(def_path, circuit_data):
    """Extract normalized macro positions from a DEF file."""
    try:
        return parse_placement_state(
            def_path, circuit_data)['macro_positions']
    except (OSError, ValueError):
        return None


def load_circuit_samples(circuit_name, circuit_data, data_dir):
    """Load all (DEF, GRT JSON) pairs for one circuit."""
    grt_dir = os.path.join(data_dir, 'grt_jsons')
    if not os.path.isdir(grt_dir):
        return []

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
            continue

        try:
            ppa = load_grt_json(os.path.join(grt_dir, fname))
            placement = parse_placement_state(def_path, circuit_data)
            samples.append({
                'node_features': compute_node_features(
                    placement['macro_positions'],
                    placement['macro_sizes'],
                    placement['macro_nets']),
                'edge_index': circuit_data['edge_index'],
                'edge_weights': circuit_data['edge_weights'],
                'spatial_grid': compute_mixed_size_spatial_grid(placement),
                'ppa_label': np.array([ppa['WNS'], ppa['TNS'], ppa['Power'], ppa['Area']],
                                      dtype=np.float32),
                'circuit_id': circuit_name,
            })
        except Exception:
            continue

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
                         dtype=torch.float32).to(device),
            torch.tensor(group[0]['edge_index'], dtype=torch.long).to(device),
            torch.tensor(group[0]['edge_weights'], dtype=torch.float32).to(device),
        )
    return result


def compute_norm_stats(circuit_tensors):
    """Per-circuit z-score statistics."""
    return {
        cid: (tg.mean(dim=0), tg.std(dim=0).clamp(min=1e-6))
        for cid, (_, _, tg, _, _) in circuit_tensors.items()
    }


def train_epoch(model, circuit_tensors, norm_stats, optimizer,
                lambda_rank, device, batch_size=32):
    """One epoch: same-circuit batching with round-robin and ranking loss."""
    model.train()
    circuit_ids = list(circuit_tensors.keys())

    norm_targets = {}
    for cid in circuit_ids:
        _, _, targets, _, _ = circuit_tensors[cid]
        mean, std = norm_stats[cid]
        norm_targets[cid] = (targets - mean) / std

    # Cache predictions for ranking
    cached_preds = {}
    with torch.no_grad():
        for cid in circuit_ids:
            nf, sp, _, ei, ew = circuit_tensors[cid]
            chunks = [model(nf[s:s + batch_size], ei, sp[s:s + batch_size], ew)
                      for s in range(0, nf.size(0), batch_size)]
            cached_preds[cid] = torch.cat(chunks, dim=0)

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
        B = len(idx)
        K = tn.size(1)

        optimizer.zero_grad()
        pred = model(nf[idx], ei, sp[idx], ew)

        mse = F.mse_loss(pred, tn[idx])
        diff_true = tn[idx].unsqueeze(1) - tn.unsqueeze(0)
        diff_pred = pred.unsqueeze(1) - cached_preds[cid].unsqueeze(0)
        rank_loss = F.relu(-diff_true * diff_pred).sum() / (B * tn.size(0) * K)

        loss = mse + lambda_rank * rank_loss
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

    metrics = {}
    for k, name in enumerate(['WNS', 'TNS', 'Power']):
        if target_np[:, k].std() < 1e-8:
            continue
        tau, _ = stats.kendalltau(target_np[:, k], pred_np[:, k])
        rho, _ = stats.spearmanr(target_np[:, k], pred_np[:, k])
        metrics[name] = {'kendall_tau': tau, 'spearman_rho': rho}
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Train PPAPlace predictor')
    parser.add_argument('--data_root', default='data',
                        help='Root directory containing circuit data')
    parser.add_argument('--circuits', required=True,
                        help='Comma-separated circuit names')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--lambda_rank', type=float, default=0.5)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--mode', default='train_all',
                        choices=['train_all', 'loco'])
    parser.add_argument('--save', default='checkpoints/ppaplace.pt')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--eval_every', type=int, default=25)
    args = parser.parse_args()

    device = torch.device(args.device)
    circuit_list = [c.strip() for c in args.circuits.split(',')]

    # Load all circuit data
    all_samples = []
    for cname in circuit_list:
        chipbench_dir = os.path.join(args.data_root, 'chipbench', cname)
        data_dir = os.path.join(args.data_root, 'dreamplace', cname)
        cdata = load_chipbench_circuit(chipbench_dir)
        all_samples.extend(load_circuit_samples(cname, cdata, data_dir))

    print(f"Total: {len(all_samples)} samples across {len(circuit_list)} circuits")

    if len(all_samples) < 10:
        print("Not enough samples.")
        return

    def create_model():
        return PPAPredictor(node_feat_dim=8, grid_channels=5, hidden_dim=128,
                            n_heads=4, n_gat_layers=4, embed_dim=256,
                            dropout=0.1).to(device)

    if args.mode == 'train_all':
        ct = build_circuit_tensors(all_samples, device)
        ns = compute_norm_stats(ct)
        model = create_model()
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        best_loss, best_state = float('inf'), None
        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(model, ct, ns, optimizer, args.lambda_rank,
                               device, args.batch_size)
            scheduler.step()
            if loss < best_loss:
                best_loss = loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            if epoch % args.eval_every == 0:
                print(f"Epoch {epoch:4d} | loss={loss:.4f}")

        if best_state:
            model.load_state_dict(best_state)

        ns_save = {cid: {'mean': m.cpu().tolist(), 'std': s.cpu().tolist()}
                   for cid, (m, s) in ns.items()}
        os.makedirs(os.path.dirname(args.save), exist_ok=True)
        torch.save({
            'model_state_dict': model.state_dict(),
            'norm_stats': ns_save,
            'circuits': circuit_list,
        }, args.save)
        print(f"Saved to {args.save}")

    elif args.mode == 'loco':
        for test_circuit in circuit_list:
            train_samples = [s for s in all_samples if s['circuit_id'] != test_circuit]
            test_samples = [s for s in all_samples if s['circuit_id'] == test_circuit]
            if not test_samples:
                continue

            print(f"\n--- LOCO: held-out = {test_circuit} ---")
            ct = build_circuit_tensors(train_samples, device)
            ns = compute_norm_stats(ct)
            model = create_model()
            optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

            test_nf = torch.tensor(np.stack([s['node_features'] for s in test_samples]),
                                   dtype=torch.float32).to(device)
            test_sp = torch.tensor(np.stack([s['spatial_grid'] for s in test_samples]),
                                   dtype=torch.float32).to(device)
            test_tg = torch.tensor(np.stack([s['ppa_label'] for s in test_samples]),
                                   dtype=torch.float32).to(device)
            test_ei = torch.tensor(test_samples[0]['edge_index'],
                                   dtype=torch.long).to(device)
            test_ew = torch.tensor(test_samples[0]['edge_weights'],
                                   dtype=torch.float32).to(device)

            for epoch in range(1, args.epochs + 1):
                train_epoch(model, ct, ns, optimizer, args.lambda_rank,
                            device, args.batch_size)
                scheduler.step()
                if epoch % args.eval_every == 0:
                    m = evaluate_circuit(model, test_nf, test_sp, test_tg,
                                         test_ei, device,
                                         edge_weight=test_ew)
                    parts = [f"{n}: tau={m[n]['kendall_tau']:+.3f}"
                             for n in ['WNS', 'TNS'] if n in m]
                    print(f"  Epoch {epoch:4d} | {' | '.join(parts)}")

            del model, optimizer, ct
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
