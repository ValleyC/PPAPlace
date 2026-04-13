#!/usr/bin/env python3
"""
Run PPAPlace-Refine on a converged placement.

Takes a DREAMPlace output DEF, runs gradient refinement, legalizes,
and writes the refined DEF for downstream evaluation.

Usage:
    python scripts/refine.py \
        --checkpoint checkpoints/ppaplace.pt \
        --circuit_dir data/chipbench/swerv_wrapper \
        --input_def results/swerv_wrapper.gp.def \
        --output_def results/swerv_wrapper_refined.def \
        --steps 30 --lr 0.001
"""

import os
import sys
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ppaplace.model import PPAPredictor
from ppaplace.data import load_chipbench_circuit, write_placement_def
from ppaplace.legalize import legalize_dreamplace_output
from ppaplace.refine import refine_placement
from scripts.train import parse_macro_positions


def main():
    parser = argparse.ArgumentParser(description='PPAPlace-Refine')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--circuit_dir', required=True,
                        help='ChiPBench circuit data dir (with lef/ and def/)')
    parser.add_argument('--input_def', required=True,
                        help='Converged placement DEF')
    parser.add_argument('--output_def', required=True,
                        help='Output refined DEF')
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = torch.device(args.device)

    # Load model
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = PPAPredictor().to(device)
    model.load_state_dict(ckpt['model_state_dict'])

    # Load circuit
    circuit_data = load_chipbench_circuit(args.circuit_dir)
    print(f"Circuit: {circuit_data['circuit_name']} "
          f"({circuit_data['n_components']} macros)")

    # Parse initial positions
    positions = parse_macro_positions(args.input_def, circuit_data)
    if positions is None:
        print("Failed to parse input DEF.")
        return

    # Run gradient refinement
    print(f"Running gradient refinement ({args.steps} steps, lr={args.lr})...")
    result = refine_placement(model, circuit_data, positions, device=device,
                              lr=args.lr, steps=args.steps)

    refined_positions = result['positions']
    traj = result['trajectory']
    print(f"  WNS: {traj[0]['WNS']:.4f} -> {traj[-1]['WNS']:.4f}")
    print(f"  TNS: {traj[0]['TNS']:.4f} -> {traj[-1]['TNS']:.4f}")

    # Legalize and write
    from ppaplace.legalize import legalize
    sizes = circuit_data['node_features']
    legalized = legalize(refined_positions, sizes, time_limit=30.0,
                         window_fraction=0.5)
    if legalized is None:
        print("Legalization failed, using unlegalized positions.")
        legalized = refined_positions

    write_placement_def(circuit_data, legalized, args.output_def)
    print(f"Written: {args.output_def}")


if __name__ == '__main__':
    main()
