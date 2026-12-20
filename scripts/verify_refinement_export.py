#!/usr/bin/env python3
"""Reparse an exported DEF and check the refinement handoff, without labels."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ppaplace.data import export_grid_tolerance, load_chipbench_circuit, parse_placement_state
from ppaplace.legalize import is_legal


def compare_states(before, after, max_displacement=.05, tolerance=1e-9):
    """Check an exported refinement against its input.

    ``tolerance`` is the normalized coordinate change that DEF export can add
    to a macro that sits exactly on the displacement limit; pass
    ``ppaplace.data.export_grid_tolerance`` when ``after`` was parsed from DEF.
    """
    if not np.isfinite(max_displacement) or max_displacement < 0:
        raise ValueError('Invalid displacement limit')
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Invalid displacement tolerance')
    mask = np.asarray(before['component_is_macro'], dtype=bool)
    if not mask.any() or not np.array_equal(mask, after['component_is_macro']):
        raise ValueError('Macro identities/counts differ or no macros are present')
    if not np.array_equal(before['component_sizes'], after['component_sizes']):
        raise ValueError('Component sizes changed')
    if not np.array_equal(before['component_orientations'], after['component_orientations']):
        raise ValueError('Component orientations changed')
    a, b = np.asarray(before['component_positions']), np.asarray(after['component_positions'])
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Invalid component coordinate arrays')
    if not np.array_equal(a[~mask], b[~mask]):
        raise ValueError('Refinement changed standard-cell coordinates')
    positions, sizes = np.asarray(after['macro_positions']), np.asarray(after['macro_sizes'])
    if after['macro_def_fixed_record_count'] != len(positions):
        raise ValueError('Export must fix every macro for the cell-placement handoff')
    if not is_legal(positions, sizes):
        raise ValueError('Exported macro geometry is illegal')
    displacement = np.abs(positions - np.asarray(before['macro_positions']))
    maximum = float(displacement.max(initial=0))
    if maximum > max_displacement + tolerance:
        raise ValueError('Export exceeds the original displacement limit')
    return dict(macros=len(positions), moving_macros=int(np.any(displacement > 1e-9, axis=1).sum()),
                max_normalized_displacement=maximum, displacement_limit=max_displacement,
                displacement_tolerance=tolerance,
                macro_geometry_legal=True, all_exported_macros_fixed=True,
                standard_cell_coordinates_unchanged=True, component_orientations_unchanged=True,
                interpretation='Geometry/handoff check only; no timing or PPA claim')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--circuit-dir', type=Path, required=True)
    parser.add_argument('--input-def', type=Path, required=True)
    parser.add_argument('--output-def', type=Path, required=True)
    parser.add_argument('--max-displacement', type=float, default=.05)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if args.report and args.report.exists():
        parser.error('Choose a new report path')
    circuit = load_chipbench_circuit(str(args.circuit_dir))
    before = parse_placement_state(str(args.input_def), circuit)
    after = parse_placement_state(str(args.output_def), circuit)
    report = compare_states(before, after, args.max_displacement,
                            export_grid_tolerance(circuit['_norm_bbox']))
    report.update(input_def=str(args.input_def.resolve()), output_def=str(args.output_def.resolve()))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open('x') as stream:
            json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
