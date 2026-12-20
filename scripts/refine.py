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
import json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ppaplace.data import (export_grid_tolerance, load_chipbench_circuit,
                           parse_placement_state, write_placement_def)
from ppaplace.checkpoint import load_predictor
from ppaplace.refine import refine_placement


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
    parser.add_argument('--max_displacement', type=float, default=0.05,
                        help='Per-axis normalized limit, including legalization; the '
                             'exported DEF can differ by one export grid step plus round-off')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--report_json', type=Path,
                        help='Write geometry checks and costs for the actual exported DEF')
    args = parser.parse_args()
    if Path(args.output_def).exists() or (args.report_json and args.report_json.exists()):
        parser.error('Choose new output paths; input and earlier exports are preserved')

    device = torch.device(args.device)

    # Load model
    model, ckpt = load_predictor(args.checkpoint, device)

    # Load circuit
    circuit_data = load_chipbench_circuit(args.circuit_dir)
    print(f"Circuit: {circuit_data['circuit_name']} "
          f"({circuit_data['n_components']} macros)")

    # Parse initial positions
    placement = parse_placement_state(args.input_def, circuit_data)
    positions = placement['macro_positions']

    # Run gradient refinement
    print(f"Running gradient refinement ({args.steps} steps, lr={args.lr})...")
    result = refine_placement(model, circuit_data, positions, device=device,
                              lr=args.lr, steps=args.steps, placement_state=placement,
                              max_displacement=args.max_displacement)

    refined_positions = result['positions']
    traj = result['trajectory']
    print(f"  Normalized timing cost: {result['initial_loss']:.4f} -> {result['best_loss']:.4f}")

    # Legalize and write
    from ppaplace.legalize import is_legal, legalize
    sizes = placement['macro_sizes']
    legalized = legalize(refined_positions, sizes, time_limit=30.0,
                         window_fraction=args.max_displacement,
                         reference_positions=positions, max_displacement=args.max_displacement)
    if legalized is None:
        raise RuntimeError('Legalization failed; no placement was exported')

    # The legalizer changes coordinates; do not claim the pre-legalization
    # prediction for its output, or choose a worse surrogate point over a legal input.
    checked = refine_placement(model, circuit_data, legalized, device=device,
        steps=0, placement_state=placement, max_displacement=0, verbose=False)
    if checked['initial_loss'] > result['initial_loss'] and is_legal(positions, sizes):
        legalized = positions
        final_cost = result['initial_loss']
        print('Legalization did not improve the predicted timing cost; retaining the legal input.')
    else:
        final_cost = checked['initial_loss']
    print(f'  Legalized normalized timing cost: {final_cost:.4f}')

    x0, y0, x1, y1 = circuit_data['_norm_bbox']
    output_data = dict(circuit_data, _sizes_def=sizes * np.array([x1 - x0, y1 - y0]) / 2)
    write_placement_def(output_data, legalized, args.output_def, template_def=args.input_def)
    if args.report_json:
        from scripts.verify_refinement_export import compare_states
        exported = parse_placement_state(args.output_def, circuit_data)
        geometry = compare_states(placement, exported, args.max_displacement,
                                  export_grid_tolerance(circuit_data['_norm_bbox']))
        actual = refine_placement(model, circuit_data, exported['macro_positions'],
            device=device, steps=0, placement_state=exported, max_displacement=0, verbose=False)
        report = dict(checkpoint=str(Path(args.checkpoint).resolve()),
            input_def=str(Path(args.input_def).resolve()), output_def=str(Path(args.output_def).resolve()),
            steps=args.steps, lr=args.lr, max_displacement=args.max_displacement,
            initial_predicted_cost=result['initial_loss'],
            best_unlegalized_predicted_cost=result['best_loss'],
            exported_predicted_cost=actual['initial_loss'], geometry=geometry,
            target_transform=model.target_transform,
            interpretation='Surrogate scores and legal geometry only; not measured timing')
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        with args.report_json.open('x') as stream:
            json.dump(report, stream, indent=2)
    print(f"Written: {args.output_def}")


if __name__ == '__main__':
    main()
