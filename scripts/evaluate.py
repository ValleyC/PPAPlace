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
import numpy as np
import torch
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ppaplace.model import PPAPredictor
from ppaplace.data import load_chipbench_circuit
from scripts.train import load_circuit_samples


def evaluate(model, samples, device, batch_size=64):
    """Compute ranking metrics on a list of samples."""
    model.eval()
    nf = torch.tensor(np.stack([s['node_features'] for s in samples]),
                      dtype=torch.float32).to(device)
    sp = torch.tensor(np.stack([s['spatial_grid'] for s in samples]),
                      dtype=torch.float32).to(device)
    tg = np.stack([s['ppa_label'] for s in samples])
    ei = torch.tensor(samples[0]['edge_index'], dtype=torch.long).to(device)

    preds = []
    with torch.no_grad():
        for s in range(0, nf.size(0), batch_size):
            preds.append(model(nf[s:s + batch_size], ei, sp[s:s + batch_size]))
    pred_np = torch.cat(preds).cpu().numpy()

    results = {}
    for k, name in enumerate(['WNS', 'TNS', 'Power']):
        if tg[:, k].std() < 1e-8:
            continue
        tau, _ = stats.kendalltau(tg[:, k], pred_np[:, k])
        rho, _ = stats.spearmanr(tg[:, k], pred_np[:, k])

        # Top-5 selection accuracy
        N = len(tg)
        top5_true = set(np.argsort(tg[:, k])[:5])
        top5_pred = set(np.argsort(pred_np[:, k])[:5])
        top5_acc = len(top5_true & top5_pred) / 5

        results[name] = {
            'kendall_tau': tau, 'spearman_rho': rho, 'top5_acc': top5_acc,
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--circuits', required=True)
    parser.add_argument('--data_root', default='data')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    model = PPAPredictor().to(device)
    model.load_state_dict(ckpt['model_state_dict'])

    circuit_list = [c.strip() for c in args.circuits.split(',')]

    print(f"{'Circuit':<16s} {'WNS_tau':>8s} {'WNS_rho':>8s} "
          f"{'TNS_tau':>8s} {'TNS_rho':>8s} {'Top5':>6s}")
    print('-' * 62)

    for cname in circuit_list:
        chipbench_dir = os.path.join(args.data_root, 'chipbench', cname)
        data_dir = os.path.join(args.data_root, 'dreamplace', cname)
        cdata = load_chipbench_circuit(chipbench_dir)
        samples = load_circuit_samples(cname, cdata, data_dir)
        if not samples:
            print(f"{cname:<16s} no data")
            continue

        r = evaluate(model, samples, device)
        wns = r.get('WNS', {})
        tns = r.get('TNS', {})
        print(f"{cname:<16s} "
              f"{wns.get('kendall_tau', 0):+8.3f} "
              f"{wns.get('spearman_rho', 0):+8.3f} "
              f"{tns.get('kendall_tau', 0):+8.3f} "
              f"{tns.get('spearman_rho', 0):+8.3f} "
              f"{wns.get('top5_acc', 0):6.0%}")


if __name__ == '__main__':
    main()
