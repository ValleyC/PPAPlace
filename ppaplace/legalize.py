"""Macro legalization: non-overlap + boundary constraints."""

import numpy as np
import math
from typing import Optional, Dict

SCALE = 10000  # [-1, 1] -> [0, SCALE]


def _to_int(val: float) -> int:
    return int(round((val + 1.0) / 2.0 * SCALE))


def _to_float(val: int) -> float:
    return val / SCALE * 2.0 - 1.0


def _size_to_int(size_val: float) -> int:
    return max(1, math.ceil(size_val / 2.0 * SCALE))


def is_legal(positions, sizes, tolerance=1e-9):
    """Check real-valued macro rectangles, including the canvas boundary."""
    positions, sizes = np.asarray(positions), np.asarray(sizes)
    if (positions.ndim != 2 or positions.shape[1] != 2 or sizes.shape != positions.shape
            or not np.isfinite(positions).all() or not np.isfinite(sizes).all()
            or (sizes <= 0).any()):
        return False
    if (np.abs(positions) + sizes / 2 > 1 + tolerance).any():
        return False
    for i in range(len(positions)):
        overlaps = (sizes[i] + sizes[i + 1:]) / 2 - np.abs(positions[i] - positions[i + 1:])
        if np.any(np.all(overlaps > tolerance, axis=1)):
            return False
    return True


def legalize(positions, sizes, time_limit=60.0, window_fraction=0.3,
             num_workers=4, minimize_displacement=True,
             reference_positions=None, max_displacement=None):
    """
    Legalize macro positions: resolve overlaps and enforce boundary constraints.

    Args:
        positions: (N, 2) center coords in [-1, 1].
        sizes: (N, 2) sizes in [-1, 1] canvas scale.
        time_limit: solver time limit (seconds).
        window_fraction: max movement per macro as fraction of canvas.
        minimize_displacement: if True, minimize total Manhattan displacement.
        reference_positions: optional centers defining a hard trust region.
        max_displacement: per-axis normalized limit about reference_positions.

    Returns:
        (N, 2) legalized center positions, or None if infeasible.
    """
    positions, sizes = np.asarray(positions, dtype=float), np.asarray(sizes, dtype=float)
    if (positions.ndim != 2 or positions.shape[1] != 2 or positions.shape != sizes.shape
            or not np.isfinite(positions).all() or not np.isfinite(sizes).all()
            or (sizes <= 0).any() or window_fraction < 0 or time_limit <= 0):
        raise ValueError('Invalid macro geometry or legalization parameters')
    reference = positions if reference_positions is None else np.asarray(reference_positions, dtype=float)
    if reference.shape != positions.shape or not np.isfinite(reference).all():
        raise ValueError('Invalid reference positions')
    if max_displacement is not None and (not np.isfinite(max_displacement) or max_displacement < 0):
        raise ValueError('Invalid displacement limit')
    in_trust_region = max_displacement is None or (np.abs(positions - reference) <= max_displacement).all()
    if is_legal(positions, sizes) and in_trust_region:
        return positions.copy()
    if (sizes > 2).any():
        return None
    # Reading/checking existing geometry needs only NumPy. Load the solver only
    # when legalization actually needs optimization, in the solver runtime.
    from ortools.sat.python import cp_model
    N = positions.shape[0]
    model = cp_model.CpModel()

    w_int = [_size_to_int(sizes[i, 0]) for i in range(N)]
    h_int = [_size_to_int(sizes[i, 1]) for i in range(N)]
    window = int(round(window_fraction * SCALE))

    x_vars, y_vars = [], []
    x_intervals, y_intervals = [], []
    hint_xs, hint_ys = [], []

    for i in range(N):
        cx_int = _to_int(positions[i, 0])
        cy_int = _to_int(positions[i, 1])
        bl_x = cx_int - w_int[i] // 2
        bl_y = cy_int - h_int[i] // 2

        x_lo = max(0, bl_x - window)
        x_hi = min(SCALE - w_int[i], bl_x + window)
        y_lo = max(0, bl_y - window)
        y_hi = min(SCALE - h_int[i], bl_y + window)

        if max_displacement is not None:
            # Integer variables are rectangle lower-left corners; constrain
            # their exact (possibly half-grid) centers about the original input.
            lo = (reference[i] - max_displacement + 1) / 2 * SCALE
            hi = (reference[i] + max_displacement + 1) / 2 * SCALE
            x_lo = max(x_lo, math.ceil(lo[0] - w_int[i] / 2 - 1e-9))
            x_hi = min(x_hi, math.floor(hi[0] - w_int[i] / 2 + 1e-9))
            y_lo = max(y_lo, math.ceil(lo[1] - h_int[i] / 2 - 1e-9))
            y_hi = min(y_hi, math.floor(hi[1] - h_int[i] / 2 + 1e-9))
        if x_lo > x_hi or y_lo > y_hi:
            return None

        x = model.new_int_var(x_lo, x_hi, f'x_{i}')
        y = model.new_int_var(y_lo, y_hi, f'y_{i}')
        x_vars.append(x)
        y_vars.append(y)

        hint_x = max(x_lo, min(x_hi, bl_x))
        hint_y = max(y_lo, min(y_hi, bl_y))
        hint_xs.append(hint_x)
        hint_ys.append(hint_y)

        x_end = model.new_int_var(x_lo + w_int[i], x_hi + w_int[i], f'xe_{i}')
        model.add(x_end == x + w_int[i])
        y_end = model.new_int_var(y_lo + h_int[i], y_hi + h_int[i], f'ye_{i}')
        model.add(y_end == y + h_int[i])

        xi = model.new_interval_var(x, w_int[i], x_end, f'xi_{i}')
        yi = model.new_interval_var(y, h_int[i], y_end, f'yi_{i}')
        x_intervals.append(xi)
        y_intervals.append(yi)

        model.add_hint(x, hint_x)
        model.add_hint(y, hint_y)

    model.add_no_overlap_2d(x_intervals, y_intervals)

    if minimize_displacement:
        disp_terms = []
        for i in range(N):
            abs_dx = model.new_int_var(0, 2 * SCALE, f'adx_{i}')
            model.add(abs_dx >= x_vars[i] - hint_xs[i])
            model.add(abs_dx >= hint_xs[i] - x_vars[i])
            abs_dy = model.new_int_var(0, 2 * SCALE, f'ady_{i}')
            model.add(abs_dy >= y_vars[i] - hint_ys[i])
            model.add(abs_dy >= hint_ys[i] - y_vars[i])
            disp_terms.extend([abs_dx, abs_dy])
        model.minimize(sum(disp_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = num_workers

    status = solver.solve(model)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        new_positions = np.zeros_like(positions)
        for i in range(N):
            new_positions[i, 0] = _to_float(solver.value(x_vars[i]) + w_int[i] / 2)
            new_positions[i, 1] = _to_float(solver.value(y_vars[i]) + h_int[i] / 2)
        if not is_legal(new_positions, sizes):
            return None
        return new_positions
    return None


def legalize_dreamplace_output(dreamplace_def, circuit_data, output_def,
                                time_limit=30.0, window_fraction=0.5):
    """
    Full pipeline: DREAMPlace .gp.def -> legalize -> legal DEF.

    Args:
        dreamplace_def: path to DREAMPlace .gp.def output.
        circuit_data: dict from load_chipbench_circuit.
        output_def: output path for legalized DEF.

    Returns:
        dict with 'success', 'total_displacement_um', 'legalized_positions_norm'.
    """
    from .data import parse_placement_state, write_placement_def

    # Reuse the complete parser: a missing macro is an error, not a fabricated
    # position at the center. Candidate orientations determine rectangle sizes.
    placement = parse_placement_state(dreamplace_def, circuit_data)
    dp_positions = placement['macro_positions']
    sizes_norm = placement['macro_sizes']
    norm_bbox = circuit_data['_norm_bbox']
    x_min, y_min, x_max, y_max = norm_bbox
    bbox_w, bbox_h = x_max - x_min, y_max - y_min

    legalized = legalize(dp_positions, sizes_norm, time_limit=time_limit,
                         window_fraction=window_fraction)

    if legalized is None:
        legalized = legalize(dp_positions, sizes_norm, time_limit=time_limit * 2,
                             window_fraction=0.9)
    if legalized is None:
        return {'success': False}

    disp = np.abs(legalized - dp_positions)
    disp_um_x = disp[:, 0] / 2.0 * bbox_w / circuit_data['_def_units']
    disp_um_y = disp[:, 1] / 2.0 * bbox_h / circuit_data['_def_units']
    total_disp = float(np.sum(np.sqrt(disp_um_x ** 2 + disp_um_y ** 2)))

    output_data = dict(circuit_data,
                      _sizes_def=sizes_norm * np.array([bbox_w, bbox_h]) / 2)
    write_placement_def(output_data, legalized, output_def, template_def=dreamplace_def)

    return {
        'success': True,
        'total_displacement_um': total_disp,
        'legalized_positions_norm': legalized,
    }
