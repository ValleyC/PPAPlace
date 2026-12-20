#!/usr/bin/env python3
"""
Evaluate a trained PPAPlace predictor on held-out circuits.

Reports Kendall tau, Spearman rho, and top-K selection accuracy.

Usage:
    python scripts/evaluate.py --checkpoint checkpoints/ppaplace.pt \
        --circuits swerv_wrapper,ariane133 --data_root data
"""

import os
import sys
import argparse
import json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ppaplace.data import benchmark_dir, load_chipbench_circuit
from scripts.train import load_circuit_samples, load_feature_cache
from ppaplace.checkpoint import checkpoint_exposure, load_predictor
from ppaplace.targets import TARGET_CONVENTION, ranking_metrics, to_costs


def predict(model, samples, device, batch_size=32):
    """Return raw labels and predicted costs in exactly the sample input order."""
    model.eval()
    nf = torch.tensor(np.stack([s['node_features'] for s in samples]),
                      dtype=torch.float32).to(device)
    sp = torch.tensor(np.stack([s['spatial_grid'] for s in samples]),
                      dtype=torch.float32).to(device)
    tg = np.stack([s['ppa_label'] for s in samples])
    ei = torch.tensor(samples[0]['edge_index'], dtype=torch.long).to(device)
    ew = torch.tensor(samples[0]['edge_weights'], dtype=torch.float32).to(device)

    preds = []
    with torch.no_grad():
        for s in range(0, nf.size(0), batch_size):
            preds.append(model(nf[s:s + batch_size], ei, sp[s:s + batch_size], ew))
    pred_np = torch.cat(preds).cpu().numpy()

    if getattr(model, 'target_convention', 'raw_legacy') != TARGET_CONVENTION:
        pred_np = to_costs(pred_np)
    return tg, pred_np


def evaluate(model, samples, device, batch_size=32):
    """Compute ranking metrics on a list of samples."""
    return ranking_metrics(*predict(model, samples, device, batch_size))


def held_out_samples(samples, checkpoint):
    exposed, groups = checkpoint_exposure(checkpoint)
    seen = exposed['train'] | exposed['validation']
    seen_groups = groups['train'] | groups['validation']
    return [s for s in samples
            if (s['circuit_id'], s['sample_id']) not in seen
            and (s['circuit_id'], s.get('group_id')) not in seen_groups]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--circuits', required=True)
    parser.add_argument('--data_root', default='data',
                        help='Contains chipbench/<circuit> (lef/ and def/ inputs) and '
                             'dreamplace/<circuit> (placement DEFs and grt_jsons/)')
    parser.add_argument('--benchmark_root',
                        help='ChiPBench dataset root; replaces <data_root>/chipbench')
    parser.add_argument('--placement_root',
                        help='Root of the <circuit> directories written by generate_data.py '
                             'and grt_eval.sh; replaces <data_root>/dreamplace')
    parser.add_argument('--cache_dir', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--allow_training_samples', action='store_true',
                        help='Explicitly permit non-held-out diagnostics')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    model, ckpt = load_predictor(args.checkpoint, device)

    circuit_list = [c.strip() for c in args.circuits.split(',')]

    print(f"{'Circuit':<16s} {'WNS_tau':>8s} {'WNS_rho':>8s} "
          f"{'TNS_tau':>8s} {'TNS_rho':>8s} {'Top5':>6s}")
    print('-' * 62)

    reports = {}
    for cname in circuit_list:
        if args.cache_dir:
            samples, config = load_feature_cache(args.cache_dir / f'{cname}.npz', cname)
            if config != ckpt.get('feature_config', {}):
                raise ValueError('Checkpoint and evaluation feature settings differ')
        else:
            chipbench_dir = benchmark_dir(
                args.benchmark_root or os.path.join(args.data_root, 'chipbench'), cname)
            data_dir = os.path.join(
                args.placement_root or os.path.join(args.data_root, 'dreamplace'), cname)
            cdata = load_chipbench_circuit(chipbench_dir, cname)
            samples = load_circuit_samples(cname, cdata, data_dir,
                model.feature_version, device, model.feature_config)
        if not args.allow_training_samples:
            samples = held_out_samples(samples, ckpt)
        if not samples:
            print(f"{cname:<16s} no data")
            continue

        r = evaluate(model, samples, device)
        reports[cname] = r
        wns = r.get('WNS', {})
        tns = r.get('TNS', {})
        def fmt(value):
            return f'{value:+8.3f}' if value is not None else '     n/a'
        print(f"{cname:<16s} {fmt(wns.get('kendall_tau'))} {fmt(wns.get('spearman_rho'))} "
              f"{fmt(tns.get('kendall_tau'))} {fmt(tns.get('spearman_rho'))} "
              f"{fmt(wns.get('top5_acc'))}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(reports, indent=2))


if __name__ == '__main__':
    main()
