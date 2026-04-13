"""DEF/LEF parsing, circuit loading, and DEF writing."""

import os
import re
import json
import numpy as np
from typing import Dict, List, Tuple, Optional


# ---------------------------------------------------------------------------
# LEF Parsing
# ---------------------------------------------------------------------------

def parse_lef_macros(lef_paths: List[str]) -> Dict[str, dict]:
    """Parse LEF files to extract macro definitions and pin locations."""
    macros = {}

    for lef_path in lef_paths:
        with open(lef_path, 'r') as f:
            text = f.read()

        parts = text.split('MACRO ')
        for part in parts[1:]:
            lines = part.split('\n')
            name = lines[0].strip().rstrip(';').strip()

            is_macro = False
            size = (0.0, 0.0)
            pins = {}

            for line in lines:
                line_s = line.strip()
                if line_s.startswith('CLASS BLOCK'):
                    is_macro = True
                size_match = re.match(r'SIZE\s+([\d.]+)\s+BY\s+([\d.]+)', line_s)
                if size_match:
                    size = (float(size_match.group(1)), float(size_match.group(2)))

            pin_sections = part.split('PIN ')
            for pin_sec in pin_sections[1:]:
                pin_name = pin_sec.split('\n')[0].strip()
                if pin_name in ('VPWR', 'VPB', 'VNB', 'VGND', 'VSSD', 'VSSA', 'VDD', 'VSS'):
                    continue
                rect_match = re.search(
                    r'RECT\s+([\d.e\-]+)\s+([\d.e\-]+)\s+([\d.e\-]+)\s+([\d.e\-]+)',
                    pin_sec,
                )
                if rect_match:
                    x1, y1 = float(rect_match.group(1)), float(rect_match.group(2))
                    x2, y2 = float(rect_match.group(3)), float(rect_match.group(4))
                    pins[pin_name] = ((x1 + x2) / 2, (y1 + y2) / 2)

            if name:
                macros[name] = {'size': size, 'is_macro': is_macro, 'pins': pins}

    return macros


# ---------------------------------------------------------------------------
# DEF Parsing
# ---------------------------------------------------------------------------

def _parse_def_header(text: str) -> dict:
    """Parse DEF header: DESIGN, UNITS, DIEAREA, core area from ROWs."""
    design_match = re.search(r'DESIGN\s+(\S+)\s*;', text)
    design_name = design_match.group(1) if design_match else None

    units_match = re.search(r'UNITS DISTANCE MICRONS\s+(\d+)', text)
    units = int(units_match.group(1)) if units_match else 1000

    die_match = re.search(
        r'DIEAREA\s+\(\s*(\d+)\s+(\d+)\s*\)\s+\(\s*(\d+)\s+(\d+)\s*\)', text,
    )
    die_area = tuple(int(die_match.group(i)) for i in range(1, 5)) if die_match else (0, 0, 0, 0)

    row_pattern = re.compile(
        r'ROW\s+\S+\s+\S+\s+(\d+)\s+(\d+)\s+\S+\s+DO\s+(\d+)\s+BY\s+\d+\s+STEP\s+(\d+)'
    )
    rows = row_pattern.findall(text)
    if rows:
        row_xs, row_ys, row_x_maxs = [], [], []
        for x_str, y_str, count_str, step_str in rows:
            x, y, count, step = int(x_str), int(y_str), int(count_str), int(step_str)
            row_xs.append(x)
            row_ys.append(y)
            row_x_maxs.append(x + count * step)
        core_area = (min(row_xs), min(row_ys), max(row_x_maxs), max(row_ys))
    else:
        core_area = die_area

    return {'units': units, 'die_area': die_area, 'core_area': core_area,
            'design_name': design_name}


def _parse_def_components(text: str, lef_macros: Dict) -> Tuple[List[dict], List[dict]]:
    """Parse COMPONENTS section into macros and standard cells."""
    comp_match = re.search(r'COMPONENTS\s+\d+\s*;(.*?)END COMPONENTS', text, re.DOTALL)
    if not comp_match:
        return [], []

    pattern = re.compile(
        r'-\s+(\S+)\s+(\S+)\s+\+\s+(PLACED|FIXED)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+(\S+)\s*;'
    )

    macros, stdcells = [], []
    for match in pattern.finditer(comp_match.group(1)):
        inst_name, inst_type = match.group(1), match.group(2)
        x, y, orient = int(match.group(4)), int(match.group(5)), match.group(6)

        if inst_type in lef_macros and lef_macros[inst_type]['is_macro']:
            macros.append({
                'name': inst_name, 'type': inst_type,
                'x': x, 'y': y, 'orient': orient,
                'size_microns': lef_macros[inst_type]['size'],
            })
        else:
            stdcells.append({
                'name': inst_name, 'type': inst_type,
                'x': x, 'y': y, 'orient': orient,
            })

    return macros, stdcells


def _parse_def_nets(text: str) -> List[List[Tuple[str, str]]]:
    """Parse NETS section into list of nets (component, pin) pairs."""
    nets_match = re.search(r'NETS\s+\d+\s*;(.*?)END NETS', text, re.DOTALL)
    if not nets_match:
        return []

    nets = []
    for block in re.split(r'\n\s*-\s+', nets_match.group(1)):
        block = block.strip()
        if not block:
            continue
        pin_refs = re.findall(r'\(\s*(\S+)\s+(\S+)\s*\)', block)
        if len(pin_refs) >= 2:
            nets.append(pin_refs)

    return nets


# ---------------------------------------------------------------------------
# Circuit Loader
# ---------------------------------------------------------------------------

def load_chipbench_circuit(data_dir: str, circuit_name: Optional[str] = None,
                           use_reference: bool = True) -> Dict:
    """
    Load a ChiPBench circuit from DEF/LEF files.

    Args:
        data_dir: path to circuit data (contains lef/ and def/ subdirectories).
        circuit_name: override name (default: directory basename).
        use_reference: if True, load from macro_placed.def; else pre_place.def.

    Returns:
        dict with keys:
            node_features: (V, 2) normalized macro sizes.
            edge_index: (2, E) edge list.
            positions: (V, 2) reference placement in [-1, 1].
            nets: list of nets, each = [(macro_idx, dx, dy), ...].
            n_components: int.
            circuit_name: str.
            _macro_names, _macro_types, _sizes_def, _norm_bbox, _pre_place_def,
            _def_units, _lef_macros, etc. (metadata for DEF writing).
    """
    if circuit_name is None:
        circuit_name = os.path.basename(data_dir)

    lef_dir = os.path.join(data_dir, 'lef')
    lef_paths = [os.path.join(lef_dir, f) for f in sorted(os.listdir(lef_dir))
                 if f.endswith('.lef')] if os.path.isdir(lef_dir) else []

    lef_macros = parse_lef_macros(lef_paths)

    def_dir = os.path.join(data_dir, 'def')
    if use_reference:
        def_path = os.path.join(def_dir, 'macro_placed.def')
        if not os.path.exists(def_path):
            def_path = os.path.join(def_dir, 'pre_place.def')
    else:
        def_path = os.path.join(def_dir, 'pre_place.def')

    pre_place_path = os.path.join(def_dir, 'pre_place.def')

    with open(def_path, 'r') as f:
        def_text = f.read()

    header = _parse_def_header(def_text)
    def_units = header['units']
    die_area = header['die_area']
    core_area = header['core_area']

    macros, _ = _parse_def_components(def_text, lef_macros)
    raw_nets = _parse_def_nets(def_text)

    if len(macros) == 0:
        raise ValueError(f"No macros found in {def_path}")

    V = len(macros)
    macro_name_to_idx = {m['name']: i for i, m in enumerate(macros)}

    sizes_def = np.zeros((V, 2), dtype=np.float64)
    positions_bl_def = np.zeros((V, 2), dtype=np.float64)
    for i, m in enumerate(macros):
        w_um, h_um = m['size_microns']
        sizes_def[i] = [w_um * def_units, h_um * def_units]
        positions_bl_def[i] = [m['x'], m['y']]

    positions_center_def = positions_bl_def + sizes_def / 2

    # Build macro-only net hypergraph
    nets_macro = []
    for net in raw_nets:
        macro_pins = []
        for comp_name, pin_name in net:
            if comp_name in macro_name_to_idx:
                idx = macro_name_to_idx[comp_name]
                macro_type = macros[idx]['type']
                lef_pin_data = lef_macros.get(macro_type, {}).get('pins', {})
                if pin_name in lef_pin_data:
                    px, py = lef_pin_data[pin_name]
                    dx = px * def_units - sizes_def[idx, 0] / 2
                    dy = py * def_units - sizes_def[idx, 1] / 2
                else:
                    dx, dy = 0.0, 0.0
                macro_pins.append((idx, dx, dy))
        if len(macro_pins) >= 2:
            nets_macro.append(macro_pins)

    # Normalize to [-1, 1] using core area
    core_x_min, core_y_min, core_x_max, core_y_max = core_area
    bbox_w = core_x_max - core_x_min
    bbox_h = core_y_max - core_y_min
    norm_bbox = (float(core_x_min), float(core_y_min),
                 float(core_x_max), float(core_y_max))

    positions_norm = np.zeros((V, 2), dtype=np.float32)
    positions_norm[:, 0] = 2.0 * (positions_center_def[:, 0] - core_x_min) / bbox_w - 1.0
    positions_norm[:, 1] = 2.0 * (positions_center_def[:, 1] - core_y_min) / bbox_h - 1.0

    sizes_norm = np.zeros((V, 2), dtype=np.float32)
    sizes_norm[:, 0] = sizes_def[:, 0] / bbox_w * 2.0
    sizes_norm[:, 1] = sizes_def[:, 1] / bbox_h * 2.0

    nets_norm = []
    for net in nets_macro:
        nets_norm.append([(idx, dx / bbox_w * 2.0, dy / bbox_h * 2.0)
                          for idx, dx, dy in net])

    # Build edge_index (star decomposition, bidirectional)
    edges = []
    for net in nets_norm:
        if len(net) < 2:
            continue
        src_idx = net[0][0]
        for sink_idx, _, _ in net[1:]:
            if src_idx != sink_idx:
                edges.append((src_idx, sink_idx))
                edges.append((sink_idx, src_idx))

    if not edges:
        for i in range(V - 1):
            edges.extend([(i, i + 1), (i + 1, i)])

    edge_index = np.array(edges, dtype=np.int64).T

    chip_size = np.array([die_area[k] / def_units for k in range(4)], dtype=np.float32)

    return {
        'node_features': sizes_norm,
        'edge_index': edge_index,
        'positions': positions_norm,
        'nets': nets_norm,
        'n_components': V,
        'circuit_name': circuit_name,
        'chip_size': chip_size,
        '_macro_names': [m['name'] for m in macros],
        '_macro_types': [m['type'] for m in macros],
        '_macro_orientations': [m['orient'] for m in macros],
        '_pre_place_def': pre_place_path,
        '_def_units': def_units,
        '_die_area_def': die_area,
        '_core_area_def': core_area,
        '_norm_bbox': norm_bbox,
        '_lef_macros': lef_macros,
        '_sizes_def': sizes_def,
    }


# ---------------------------------------------------------------------------
# DEF Writer
# ---------------------------------------------------------------------------

def denormalize_positions(positions_norm, norm_bbox, sizes_def):
    """Convert normalized [-1, 1] center positions to DEF bottom-left integer coords."""
    x_min, y_min, x_max, y_max = norm_bbox
    bbox_w, bbox_h = x_max - x_min, y_max - y_min

    centers_def = np.zeros_like(positions_norm, dtype=np.float64)
    centers_def[:, 0] = (positions_norm[:, 0] + 1.0) / 2.0 * bbox_w + x_min
    centers_def[:, 1] = (positions_norm[:, 1] + 1.0) / 2.0 * bbox_h + y_min

    bl_def = centers_def - sizes_def / 2

    GRID = 10
    bl_int = (np.round(bl_def / GRID) * GRID).astype(np.int64)
    bl_int[:, 0] = np.clip(bl_int[:, 0], int(x_min),
                            int(x_max) - sizes_def[:, 0].astype(np.int64))
    bl_int[:, 1] = np.clip(bl_int[:, 1], int(y_min),
                            int(y_max) - sizes_def[:, 1].astype(np.int64))
    bl_int = (bl_int // GRID) * GRID

    return bl_int


def write_placement_def(data: Dict, positions_norm: np.ndarray, output_path: str) -> str:
    """
    Write a DEF file with updated macro positions.

    Reads the original pre_place.def as a template, replaces macro positions,
    marks them as FIXED, and writes to output_path.
    """
    bl_positions = denormalize_positions(
        positions_norm, data['_norm_bbox'], data['_sizes_def'],
    )

    macro_placements = {}
    for i, name in enumerate(data['_macro_names']):
        macro_placements[name] = (int(bl_positions[i, 0]), int(bl_positions[i, 1]))

    with open(data['_pre_place_def'], 'r') as f:
        lines = f.readlines()

    comp_pattern = re.compile(
        r'^(\s*-\s+)(\S+)(\s+\S+\s+\+\s+)(?:PLACED|FIXED)(\s+\(\s*)-?\d+\s+-?\d+(\s*\)\s+\S+\s*;)'
    )

    output_lines = []
    for line in lines:
        match = comp_pattern.match(line)
        if match:
            inst_name = match.group(2)
            if inst_name in macro_placements:
                x, y = macro_placements[inst_name]
                output_lines.append(
                    f"{match.group(1)}{inst_name}{match.group(3)}"
                    f"FIXED{match.group(4)}{x} {y}{match.group(5)}\n"
                )
                continue
        output_lines.append(line)

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'w') as f:
        f.writelines(output_lines)

    return output_path


# ---------------------------------------------------------------------------
# GRT Label Loading
# ---------------------------------------------------------------------------

def load_grt_json(json_path: str) -> dict:
    """Load PPA metrics from a ChiPBench post-GRT JSON file."""
    with open(json_path) as f:
        m = json.load(f)
    return {
        'WNS': m.get('globalroute__timing__setup__ws',
                      m.get('timing__setup__ws', 0.0)),
        'TNS': m.get('globalroute__timing__setup__tns',
                      m.get('timing__setup__tns', 0.0)),
        'Power': m.get('globalroute__power__total',
                       m.get('power__total', 0.0)),
        'Area': 0.0,
    }
