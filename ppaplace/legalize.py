"""Macro legalization: non-overlap + boundary constraints."""

import numpy as np
import math
from typing import Optional, Dict
from ortools.sat.python import cp_model

SCALE = 10000  # [-1, 1] -> [0, SCALE]


def _to_int(val: float) -> int:
    return int(round((val + 1.0) / 2.0 * SCALE))


def _to_float(val: int) -> float:
    return val / SCALE * 2.0 - 1.0


def _size_to_int(size_val: float) -> int:
    return max(1, math.ceil(size_val / 2.0 * SCALE))


def legalize(positions, sizes, time_limit=60.0, window_fraction=0.3,
             num_workers=4, minimize_displacement=True):
    """
    Legalize macro positions: resolve overlaps and enforce boundary constraints.

    Args:
        positions: (N, 2) center coords in [-1, 1].
        sizes: (N, 2) sizes in [-1, 1] canvas scale.
        time_limit: solver time limit (seconds).
        window_fraction: max movement per macro as fraction of canvas.
        minimize_displacement: if True, minimize total Manhattan displacement.

    Returns:
        (N, 2) legalized center positions, or None if infeasible.
    """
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

        if x_lo > x_hi:
            x_lo, x_hi = 0, max(0, SCALE - w_int[i])
        if y_lo > y_hi:
            y_lo, y_hi = 0, max(0, SCALE - h_int[i])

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
            new_positions[i, 0] = _to_float(solver.value(x_vars[i]) + w_int[i] // 2)
            new_positions[i, 1] = _to_float(solver.value(y_vars[i]) + h_int[i] // 2)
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
    import re
    from .data import write_placement_def

    with open(dreamplace_def, 'r') as f:
        text = f.read()

    comp_match = re.search(r'COMPONENTS\s+\d+\s*;(.*?)END COMPONENTS', text, re.DOTALL)
    if not comp_match:
        return {'success': False}

    pattern = re.compile(
        r'-\s+(\S+)\s+(\S+)\s+\+\s+(?:PLACED|FIXED)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+(\S+)\s*;'
    )
    lef_macros = circuit_data['_lef_macros']
    dp_macros = {}
    for match in pattern.finditer(comp_match.group(1)):
        inst_type = match.group(2)
        if inst_type in lef_macros and lef_macros[inst_type]['is_macro']:
            dp_macros[match.group(1)] = (int(match.group(3)), int(match.group(4)))

    # Convert to normalized coords
    macro_names = circuit_data['_macro_names']
    sizes_def = circuit_data['_sizes_def']
    norm_bbox = circuit_data['_norm_bbox']
    x_min, y_min, x_max, y_max = norm_bbox
    bbox_w, bbox_h = x_max - x_min, y_max - y_min
    V = len(macro_names)

    dp_positions = np.zeros((V, 2), dtype=np.float32)
    for i, name in enumerate(macro_names):
        if name in dp_macros:
            bx, by = dp_macros[name]
            cx = bx + sizes_def[i, 0] / 2
            cy = by + sizes_def[i, 1] / 2
            dp_positions[i, 0] = 2.0 * (cx - x_min) / bbox_w - 1.0
            dp_positions[i, 1] = 2.0 * (cy - y_min) / bbox_h - 1.0

    dp_positions = np.clip(dp_positions, -0.99, 0.99)
    sizes_norm = circuit_data['node_features']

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

    write_placement_def(circuit_data, legalized, output_def)

    return {
        'success': True,
        'total_displacement_um': total_disp,
        'legalized_positions_norm': legalized,
    }
