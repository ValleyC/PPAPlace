"""DEF/LEF parsing, circuit loading, and DEF writing."""

import os
import re
import json
import math
import numpy as np
from typing import Dict, List, Tuple, Optional


# ChiPBench dataset directories whose name differs from the circuit name.
BENCHMARK_DIRECTORY_ALIASES = {'black_parrot': 'bp'}


def benchmark_dir(benchmark_root, circuit: str) -> str:
    """Return ``<benchmark_root>/<circuit>``, following ChiPBench's directory names."""
    root = os.path.abspath(os.path.expanduser(str(benchmark_root)))
    alias = BENCHMARK_DIRECTORY_ALIASES.get(circuit)
    if alias and not os.path.isdir(os.path.join(root, circuit)):
        return os.path.join(root, alias)
    return os.path.join(root, circuit)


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

    macros, stdcells = [], []
    for block in re.split(
            r'(?:^|\n)\s*-\s+', comp_match.group(1)):
        block = block.strip()
        if not block:
            continue
        header = re.match(r'(\S+)\s+(\S+)', block)
        placement = re.search(
            r'\+\s+(PLACED|FIXED)\s+'
            r'\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+(\S+)',
            block, re.DOTALL)
        if not header or not placement:
            continue
        inst_name, inst_type = header.groups()
        x, y = int(placement.group(2)), int(placement.group(3))
        orient = placement.group(4)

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
                'size_microns': lef_macros.get(
                    inst_type, {}).get('size', (0.0, 0.0)),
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


def _parse_def_pins(text: str) -> Dict[str, Tuple[int, int]]:
    """Parse placed top-level DEF pins by pin name."""
    pins_match = re.search(
        r'PINS\s+\d+\s*;(.*?)END PINS', text, re.DOTALL)
    if not pins_match:
        return {}

    pins = {}
    for block in re.split(r'\n\s*-\s+', pins_match.group(1)):
        block = block.strip()
        if not block:
            continue
        name = block.split(None, 1)[0]
        placed = re.search(
            r'\+\s+(?:PLACED|FIXED)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)',
            block, re.DOTALL)
        if placed:
            pins[name] = (int(placed.group(1)), int(placed.group(2)))
    return pins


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
    # Circuit-specific macro libraries supplement the platform cell library.
    extra_lef = os.path.join(data_dir, 'lef_extra')
    if os.path.isdir(extra_lef):
        lef_paths.extend(os.path.join(extra_lef, f) for f in sorted(os.listdir(extra_lef))
                         if f.endswith('.lef'))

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

    macros, stdcells = _parse_def_components(def_text, lef_macros)
    raw_nets = _parse_def_nets(def_text)
    top_pins = _parse_def_pins(def_text)
    declared_components = re.search(
        r'COMPONENTS\s+(\d+)\s*;', def_text)
    if (
        declared_components
        and len(macros) + len(stdcells)
            != int(declared_components.group(1))
    ):
        raise ValueError(
            f'Parsed {len(macros) + len(stdcells)} of '
            f'{declared_components.group(1)} declared components in '
            f'{def_path}')

    if len(macros) == 0:
        raise ValueError(f"No macros found in {def_path}")

    V = len(macros)
    macro_name_to_idx = {m['name']: i for i, m in enumerate(macros)}

    # Keep a complete mixed-size component view for the manuscript's spatial
    # branch.  Macro graph indices remain unchanged and occupy the first V
    # entries; candidate DEF parsing maps by instance name, so this internal
    # ordering does not depend on component order in the source DEF.
    components = macros + stdcells
    component_name_to_idx = {
        component['name']: index
        for index, component in enumerate(components)
    }
    component_sizes_def = np.zeros((len(components), 2), dtype=np.float64)
    component_positions_bl_def = np.zeros(
        (len(components), 2), dtype=np.float64)
    component_orientations = []
    for index, component in enumerate(components):
        width_um, height_um = component['size_microns']
        component_sizes_def[index] = [
            width_um * def_units, height_um * def_units]
        component_positions_bl_def[index] = [
            component['x'], component['y']]
        component_orientations.append(component['orient'])
    invalid_size_indices = np.flatnonzero(
        np.any(component_sizes_def <= 0, axis=1))
    if len(invalid_size_indices):
        examples = [
            (components[index]['name'], components[index]['type'])
            for index in invalid_size_indices[:10]]
        raise ValueError(
            f'{len(invalid_size_indices)} components have missing or '
            f'nonpositive LEF sizes in {def_path}: {examples}')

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
    nets_macro_def = []
    for net in nets_macro:
        nets_macro_def.append([
            (idx, float(dx), float(dy)) for idx, dx, dy in net])
        nets_norm.append([(idx, dx / bbox_w * 2.0, dy / bbox_h * 2.0)
                          for idx, dx, dy in net])

    component_sizes_norm = np.zeros_like(
        component_sizes_def, dtype=np.float32)
    component_sizes_norm[:, 0] = (
        component_sizes_def[:, 0] / bbox_w * 2.0)
    component_sizes_norm[:, 1] = (
        component_sizes_def[:, 1] / bbox_h * 2.0)

    # Flatten the complete netlist once. Candidate-specific pin coordinates
    # can then be formed by vectorized orientation transforms without
    # reparsing NETS for every one of the 5,000 training placements.
    full_net_pin_component_indices = []
    full_net_pin_offsets_def = []
    full_net_pin_static_positions_def = []
    full_net_ids = []
    accepted_net_count = 0
    for net in raw_nets:
        entries = []
        for component_name, pin_name in net:
            if component_name in component_name_to_idx:
                component_index = component_name_to_idx[component_name]
                component = components[component_index]
                width_def, height_def = component_sizes_def[component_index]
                pin = lef_macros.get(
                    component['type'], {}).get('pins', {}).get(pin_name)
                if pin is None:
                    local_x = width_def / 2.0
                    local_y = height_def / 2.0
                else:
                    local_x = float(pin[0]) * def_units
                    local_y = float(pin[1]) * def_units
                entries.append((
                    component_index,
                    local_x - width_def / 2.0,
                    local_y - height_def / 2.0,
                    math.nan,
                    math.nan,
                ))
            elif component_name == 'PIN' and pin_name in top_pins:
                pin_x, pin_y = top_pins[pin_name]
                entries.append((-1, 0.0, 0.0, pin_x, pin_y))
        if len(entries) < 2:
            continue
        for component_index, dx, dy, static_x, static_y in entries:
            full_net_pin_component_indices.append(component_index)
            full_net_pin_offsets_def.append((dx, dy))
            full_net_pin_static_positions_def.append((static_x, static_y))
            full_net_ids.append(accepted_net_count)
        accepted_net_count += 1

    # Build edge_index (clique expansion, bidirectional) with edge weights
    # equal to the number of shared nets between each macro pair.
    from collections import Counter
    pair_counts = Counter()
    for net in nets_norm:
        idxs = list(set(pin[0] for pin in net))
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                a, b = idxs[i], idxs[j]
                pair_counts[(a, b)] += 1
                pair_counts[(b, a)] += 1

    if not pair_counts:
        for i in range(V - 1):
            pair_counts[(i, i + 1)] = 1
            pair_counts[(i + 1, i)] = 1

    edges = list(pair_counts.keys())
    edge_weights = np.array([pair_counts[e] for e in edges], dtype=np.float32)
    edge_index = np.array(edges, dtype=np.int64).T

    chip_size = np.array([die_area[k] / def_units for k in range(4)], dtype=np.float32)

    return {
        'node_features': sizes_norm,
        'edge_index': edge_index,
        'edge_weights': edge_weights,
        'positions': positions_norm,
        'nets': nets_norm,
        'n_components': V,
        'circuit_name': circuit_name,
        'chip_size': chip_size,
        '_macro_names': [m['name'] for m in macros],
        '_macro_types': [m['type'] for m in macros],
        '_macro_orientations': [m['orient'] for m in macros],
        '_macro_component_indices': np.arange(V, dtype=np.int32),
        '_pre_place_def': pre_place_path,
        '_def_units': def_units,
        '_die_area_def': die_area,
        '_core_area_def': core_area,
        '_norm_bbox': norm_bbox,
        '_lef_macros': lef_macros,
        '_sizes_def': sizes_def,
        '_macro_nets_def': nets_macro_def,
        '_component_names': [
            component['name'] for component in components],
        '_component_types': [
            component['type'] for component in components],
        '_component_is_macro': np.array(
            [True] * len(macros) + [False] * len(stdcells),
            dtype=bool),
        '_component_sizes_def': component_sizes_def,
        '_component_sizes_norm': component_sizes_norm,
        '_component_reference_positions_bl_def':
            component_positions_bl_def,
        '_component_reference_orientations': component_orientations,
        '_full_net_pin_component_indices': np.asarray(
            full_net_pin_component_indices, dtype=np.int32),
        '_full_net_pin_offsets_def': np.asarray(
            full_net_pin_offsets_def, dtype=np.float64).reshape(-1, 2),
        '_full_net_pin_static_positions_def': np.asarray(
            full_net_pin_static_positions_def,
            dtype=np.float64).reshape(-1, 2),
        '_full_net_ids': np.asarray(full_net_ids, dtype=np.int32),
        '_full_net_count': accepted_net_count,
    }


# ---------------------------------------------------------------------------
# Candidate placement parsing
# ---------------------------------------------------------------------------

_ORIENTATION_CODES = {
    'N': 0,
    'S': 1,
    'FN': 2,
    'FS': 3,
    'W': 4,
    'E': 5,
    'FW': 6,
    'FE': 7,
}


def _orientation_codes(orientations: List[str]) -> np.ndarray:
    try:
        return np.asarray(
            [_ORIENTATION_CODES[item] for item in orientations],
            dtype=np.int8)
    except KeyError as exc:
        raise ValueError(f'Unsupported DEF orientation: {exc.args[0]}') from exc


def _oriented_sizes_def(
        sizes_def: np.ndarray, orientation_codes: np.ndarray) -> np.ndarray:
    """Return placed bounding-box sizes for DEF orientations."""
    result = np.asarray(sizes_def, dtype=np.float64).copy()
    rotated = orientation_codes >= 4
    if np.any(rotated):
        result[rotated] = result[rotated][:, ::-1]
    return result


def _transform_offsets_def(
        offsets_def: np.ndarray, orientation_codes: np.ndarray) -> np.ndarray:
    """Transform center-relative pin offsets for DEF orientations."""
    offsets = np.asarray(offsets_def, dtype=np.float64)
    codes = np.asarray(orientation_codes, dtype=np.int8)
    if offsets.shape != (len(codes), 2):
        raise ValueError(
            f'Offset/orientation shape mismatch: {offsets.shape}, {codes.shape}')
    x = offsets[:, 0]
    y = offsets[:, 1]
    result = np.empty_like(offsets)

    transforms = {
        0: (x, y),       # N: R0
        1: (-x, -y),     # S: R180
        2: (-x, y),      # FN: mirror Y
        3: (x, -y),      # FS: mirror X
        4: (-y, x),      # W: R90
        5: (y, -x),      # E: R270
        6: (y, x),       # FW: mirror X then R90
        7: (-y, -x),     # FE: mirror Y then R90
    }
    for code, (tx, ty) in transforms.items():
        mask = codes == code
        result[mask, 0] = tx[mask]
        result[mask, 1] = ty[mask]
    if np.any((codes < 0) | (codes > 7)):
        raise ValueError('Invalid orientation code')
    return result


def _read_def_component_section(def_path: str) -> str:
    """Read only the COMPONENTS section, avoiding routed DEF tail data."""
    lines = []
    inside = False
    with open(def_path, encoding='utf-8', errors='replace') as stream:
        for line in stream:
            if not inside:
                if re.match(r'^\s*COMPONENTS\s+\d+\s*;', line):
                    inside = True
                continue
            if re.match(r'^\s*END\s+COMPONENTS\b', line):
                break
            lines.append(line)
    if not inside:
        raise ValueError(f'Missing COMPONENTS section: {def_path}')
    return ''.join(lines)


def parse_placement_state(def_path: str, circuit_data: Dict,
                          component_section: Optional[str] = None) -> Dict:
    """
    Parse candidate-specific macro and standard-cell state from a DEF.

    The returned macro tensors feed the graph branch, while the complete
    component and full-net pin tensors feed the manuscript's mixed-size
    five-channel spatial branch.
    """
    component_names = circuit_data['_component_names']
    component_types = circuit_data['_component_types']
    name_to_index = {
        name: index for index, name in enumerate(component_names)}
    component_count = len(component_names)
    positions_bl_def = np.full(
        (component_count, 2), np.nan, dtype=np.float64)
    orientations = [None] * component_count
    statuses = [None] * component_count
    found = np.zeros(component_count, dtype=bool)

    section = (_read_def_component_section(def_path)
               if component_section is None else component_section)
    for block in re.split(r'(?:^|\n)\s*-\s+', section):
        block = block.strip()
        if not block:
            continue
        header = re.match(r'(\S+)\s+(\S+)', block)
        placement = re.search(
            r'\+\s+(PLACED|FIXED)\s+'
            r'\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+(\S+)',
            block, re.DOTALL)
        if not header or not placement:
            continue
        name, component_type = header.groups()
        index = name_to_index.get(name)
        if index is None:
            raise ValueError(f'Unknown component in {def_path}: {name}')
        if found[index]:
            raise ValueError(f'Duplicate component in {def_path}: {name}')
        if component_type != component_types[index]:
            raise ValueError(
                f'Component type mismatch for {name}: '
                f'{component_type} != {component_types[index]}')
        statuses[index] = placement.group(1)
        positions_bl_def[index] = [
            int(placement.group(2)), int(placement.group(3))]
        orientations[index] = placement.group(4)
        found[index] = True

    if not np.all(found):
        missing = [
            component_names[index]
            for index in np.flatnonzero(~found)[:10]]
        raise ValueError(
            f'Missing {int((~found).sum())} components in {def_path}: '
            f'{missing}')

    orientation_codes = _orientation_codes(orientations)
    oriented_sizes_def = _oriented_sizes_def(
        circuit_data['_component_sizes_def'], orientation_codes)
    centers_def = positions_bl_def + oriented_sizes_def / 2.0

    x_min, y_min, x_max, y_max = circuit_data['_norm_bbox']
    bbox_w = x_max - x_min
    bbox_h = y_max - y_min
    component_positions = np.empty(
        (component_count, 2), dtype=np.float32)
    component_positions[:, 0] = (
        2.0 * (centers_def[:, 0] - x_min) / bbox_w - 1.0)
    component_positions[:, 1] = (
        2.0 * (centers_def[:, 1] - y_min) / bbox_h - 1.0)
    component_sizes = np.empty_like(
        oriented_sizes_def, dtype=np.float32)
    component_sizes[:, 0] = oriented_sizes_def[:, 0] / bbox_w * 2.0
    component_sizes[:, 1] = oriented_sizes_def[:, 1] / bbox_h * 2.0

    macro_indices = circuit_data['_macro_component_indices']
    macro_positions = component_positions[macro_indices]
    macro_sizes = component_sizes[macro_indices]

    macro_nets = []
    macro_orientation_codes = orientation_codes[macro_indices]
    for net in circuit_data['_macro_nets_def']:
        indices = np.asarray(
            [entry[0] for entry in net], dtype=np.int32)
        offsets = np.asarray(
            [[entry[1], entry[2]] for entry in net],
            dtype=np.float64)
        transformed = _transform_offsets_def(
            offsets, macro_orientation_codes[indices])
        macro_nets.append([
            (
                int(index),
                float(transformed[row, 0] / bbox_w * 2.0),
                float(transformed[row, 1] / bbox_h * 2.0),
            )
            for row, index in enumerate(indices)
        ])

    pin_component_indices = circuit_data[
        '_full_net_pin_component_indices']
    pin_positions_def = circuit_data[
        '_full_net_pin_static_positions_def'].copy()
    component_pin_mask = pin_component_indices >= 0
    if np.any(component_pin_mask):
        indices = pin_component_indices[component_pin_mask]
        offsets = circuit_data['_full_net_pin_offsets_def'][
            component_pin_mask]
        transformed = _transform_offsets_def(
            offsets, orientation_codes[indices])
        pin_positions_def[component_pin_mask] = (
            centers_def[indices] + transformed)
    if not np.isfinite(pin_positions_def).all():
        raise ValueError(f'Non-finite full-net pin position in {def_path}')
    pin_positions = np.empty_like(pin_positions_def, dtype=np.float32)
    pin_positions[:, 0] = (
        2.0 * (pin_positions_def[:, 0] - x_min) / bbox_w - 1.0)
    pin_positions[:, 1] = (
        2.0 * (pin_positions_def[:, 1] - y_min) / bbox_h - 1.0)

    return {
        'macro_positions': macro_positions,
        'macro_sizes': macro_sizes,
        'macro_nets': macro_nets,
        'component_positions': component_positions,
        'component_sizes': component_sizes,
        'component_is_macro': circuit_data['_component_is_macro'],
        'pin_positions': pin_positions,
        'pin_net_ids': circuit_data['_full_net_ids'],
        'net_count': circuit_data['_full_net_count'],
        'component_orientations': orientations,
        'component_statuses': statuses,
        'macro_def_fixed_record_count': sum(
            statuses[index] == 'FIXED' for index in macro_indices),
    }


# ---------------------------------------------------------------------------
# DEF Writer
# ---------------------------------------------------------------------------

def remove_soft_placement_blockages(def_text):
    """Remove soft placement guides only; retain hard and routing blockages.

    Some DREAMPlace builds treat SOFT placement guides as hard obstacles. Use
    this explicitly when evaluating randomized macros without inherited guides.
    """
    section = re.search(r'\bBLOCKAGES\s+(\d+)\s*;(.*?)\bEND\s+BLOCKAGES\b', def_text, re.DOTALL)
    if section is None:
        return def_text, 0
    entries = re.findall(r'-\s+.*?;', section.group(2), re.DOTALL)
    if len(entries) != int(section.group(1)):
        raise ValueError('Cannot parse every DEF blockage record')
    kept = [entry for entry in entries if not (
        re.match(r'-\s+PLACEMENT\b', entry) and re.search(r'\+\s+SOFT\b', entry))]
    removed = len(entries) - len(kept)
    if not removed:
        return def_text, 0
    replacement = ('BLOCKAGES %d ;\n%s\nEND BLOCKAGES' % (len(kept), '\n'.join(kept))) if kept else ''
    return def_text[:section.start()] + replacement + def_text[section.end():], removed


EXPORT_GRID = 10  # DEF database units; exported macro corners snap to this grid


def export_grid_tolerance(norm_bbox):
    """Largest per-axis normalized coordinate change caused by DEF export.

    A macro that sits exactly on a normalized limit can exceed it once written
    to DEF and parsed again: by up to one grid step from snapping, and by
    single-precision round-off of the two coordinates being compared.
    Geometry checks of an exported DEF allow this amount and nothing more.
    """
    x_min, y_min, x_max, y_max = norm_bbox
    return (2.0 * EXPORT_GRID / min(x_max - x_min, y_max - y_min)
            + 4.0 * float(np.finfo(np.float32).eps))


def denormalize_positions(positions_norm, norm_bbox, sizes_def):
    """Convert normalized [-1, 1] center positions to DEF bottom-left integer coords."""
    x_min, y_min, x_max, y_max = norm_bbox
    bbox_w, bbox_h = x_max - x_min, y_max - y_min

    centers_def = np.zeros_like(positions_norm, dtype=np.float64)
    centers_def[:, 0] = (positions_norm[:, 0] + 1.0) / 2.0 * bbox_w + x_min
    centers_def[:, 1] = (positions_norm[:, 1] + 1.0) / 2.0 * bbox_h + y_min

    bl_def = centers_def - sizes_def / 2

    GRID = EXPORT_GRID
    bl_int = (np.round(bl_def / GRID) * GRID).astype(np.int64)
    bl_int[:, 0] = np.clip(bl_int[:, 0], int(x_min),
                            int(x_max) - sizes_def[:, 0].astype(np.int64))
    bl_int[:, 1] = np.clip(bl_int[:, 1], int(y_min),
                            int(y_max) - sizes_def[:, 1].astype(np.int64))
    bl_int = (bl_int // GRID) * GRID

    return bl_int


def write_placement_def(data: Dict, positions_norm: np.ndarray, output_path: str,
                        template_def: Optional[str] = None) -> str:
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

    with open(template_def or data['_pre_place_def'], 'r') as f:
        text = f.read()
    section = re.search(r'(COMPONENTS\s+\d+\s*;)(.*?)(END COMPONENTS)', text, re.DOTALL)
    if section is None:
        raise ValueError('Missing COMPONENTS section in output template')
    changed = set()
    def update_component(match):
        block = match.group(0)
        name = match.group(1)
        if name not in macro_placements:
            return block
        if name in changed:
            raise ValueError(f'Duplicate macro in output template: {name}')
        x, y = macro_placements[name]
        block, count = re.subn(
            r'\+\s+(?:PLACED|FIXED)\s+\(\s*-?\d+\s+-?\d+\s*\)',
            f'+ FIXED ( {x} {y} )', block, count=1)
        if count != 1:
            raise ValueError(f'Cannot update macro placement: {name}')
        changed.add(name)
        return block
    body = re.sub(r'(?m)^\s*-\s+(\S+)\s+[^;]*;', update_component, section.group(2))
    if changed != set(macro_placements):
        raise ValueError(f'Macros missing from output template: {set(macro_placements) - changed}')
    output_text = text[:section.start(2)] + body + text[section.end(2):]

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(output_text)

    return output_path


# ---------------------------------------------------------------------------
# GRT Label Loading
# ---------------------------------------------------------------------------

def load_grt_json(json_path: str) -> dict:
    """Load PPA metrics from a ChiPBench post-GRT JSON file."""
    with open(json_path) as f:
        m = json.load(f)
    fields = {
        'WNS': ('globalroute__timing__setup__ws', 'timing__setup__ws'),
        'TNS': ('globalroute__timing__setup__tns', 'timing__setup__tns'),
        'Power': ('globalroute__power__total', 'power__total'),
        'Area': ('globalroute__design__core__area',),
    }
    result = {}
    for name, alternatives in fields.items():
        key = next((key for key in alternatives if key in m), None)
        if key is None:
            raise ValueError(f'Missing {name} label in {json_path}')
        value = float(m[key])
        if not math.isfinite(value):
            raise ValueError(f'Non-finite {name} label in {json_path}')
        result[name] = value
    return result
