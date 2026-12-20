#!/usr/bin/env python3
"""
Place one circuit with DREAMPlace using fixed settings.

Without --macro_def this runs the three passes of scripts/generate_data.py
(mixed-size global placement, macro legalization, standard-cell placement
with the macros fixed) with DREAMPlace's default hyperparameters instead of
sampled ones. The result is the default placement that PPAPlace-Refine and
PPAPlace-CoOpt start from.

With --macro_def only the third pass runs: standard cells are placed again
around the FIXED macros of the given DEF. Use it on the output of
scripts/refine.py before routing.

Usage:
    python scripts/place.py --circuit swerv_wrapper \
        --dreamplace_dir /path/to/DREAMPlace/install \
        --benchmark_root /path/to/ChiPBench/dataset/data \
        --output_dir results/swerv_wrapper/default --ignore_soft_blockages
"""

import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from scripts.generate_data import (find_gp_def, make_dreamplace_config,
                                   order_lef_files, run_dreamplace)

# DREAMPlace's own defaults (dreamplace/params.json at the pinned commit).
DEFAULT_HYPERPARAMETERS = dict(
    density_weight=8e-5, learning_rate=0.01, gamma=4.0, target_density=0.8,
    stop_overflow=0.1, random_seed=1000, gp_noise_ratio=0.025,
    wirelength='weighted_average', macro_halo_x=0, macro_halo_y=0,
    iteration=1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--circuit', required=True)
    parser.add_argument('--dreamplace_dir', required=True,
                        help='Path to DREAMPlace install directory')
    parser.add_argument('--benchmark_root', required=True,
                        help='Root containing <circuit>/lef and <circuit>/def')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--macro_def',
                        help='Place standard cells only, around the FIXED macros of this DEF')
    parser.add_argument('--dreamplace_cmd', default=None,
                        help='Optional DREAMPlace launcher command')
    parser.add_argument('--timeout', type=int, default=1800,
                        help='Per-DREAMPlace-stage timeout in seconds')
    parser.add_argument('--target_density', type=float,
                        default=DEFAULT_HYPERPARAMETERS['target_density'])
    parser.add_argument('--seed', type=int, default=DEFAULT_HYPERPARAMETERS['random_seed'],
                        help='DREAMPlace random seed')
    parser.add_argument('--ignore_soft_blockages', action='store_true',
                        help='Place without inherited SOFT placement guides; keep hard/routing blockages')
    args = parser.parse_args()

    from ppaplace.data import (benchmark_dir, load_chipbench_circuit,
                               remove_soft_placement_blockages)
    from ppaplace.legalize import legalize_dreamplace_output

    out = os.path.abspath(os.path.expanduser(args.output_dir))
    os.makedirs(out, exist_ok=True)
    final = os.path.join(out, 'placement.def')
    status_path = os.path.join(out, 'status.json')
    if os.path.exists(final):
        parser.error(f'{final} exists; choose a new output directory')
    dreamplace_dir = os.path.abspath(os.path.expanduser(args.dreamplace_dir))
    bench = benchmark_dir(args.benchmark_root, args.circuit)
    lef_files = order_lef_files(os.path.join(bench, 'lef'))
    hp = dict(DEFAULT_HYPERPARAMETERS, target_density=args.target_density,
              random_seed=args.seed)
    record = dict(circuit=args.circuit, hyperparameters=hp,
                  ignore_soft_blockages=args.ignore_soft_blockages)

    def finish(error=None):
        if error:
            record['error'] = error
        with open(status_path, 'w', encoding='utf-8') as stream:
            json.dump(record, stream, indent=2)
        print(json.dumps(record, indent=2), flush=True)
        if error:
            raise SystemExit(error)

    def stage(name, def_input, macro_place):
        config = make_dreamplace_config(args.circuit, hp, lef_files, def_input,
                                        os.path.join(out, name))
        if not macro_place:
            config.pop('macro_place_flag', None)
        config_path = os.path.join(out, f'{name}.json')
        with open(config_path, 'w', encoding='utf-8') as stream:
            json.dump(config, stream, indent=2)
        started = time.time()
        ok, hpwl = run_dreamplace(dreamplace_dir, config_path, args.dreamplace_cmd,
                                  args.timeout, os.path.join(out, f'{name}.log'))
        gp_def = find_gp_def(config['result_dir'])
        record.update({f'{name}_hpwl': hpwl,
                       f'{name}_seconds': round(time.time() - started, 1)})
        if not ok or not gp_def:
            finish(f'{name} pass failed; see {out}/{name}.log')
        return gp_def

    if args.macro_def:
        macro_def = os.path.abspath(os.path.expanduser(args.macro_def))
        record['macro_def'] = macro_def
    else:
        def_input = os.path.join(bench, 'def', 'pre_place.def')
        if args.ignore_soft_blockages:
            with open(def_input, encoding='utf-8') as stream:
                cleaned, removed = remove_soft_placement_blockages(stream.read())
            def_input = os.path.join(out, 'placement_input.def')
            with open(def_input, 'w', encoding='utf-8') as stream:
                stream.write(cleaned)
            record['removed_soft_placement_guides'] = removed
        mixed_def = stage('mixed', def_input, macro_place=True)
        circuit_data = load_chipbench_circuit(bench, args.circuit, use_reference=False)
        macro_def = os.path.join(out, 'legalized.def')
        result = legalize_dreamplace_output(mixed_def, circuit_data, macro_def)
        record['legalization'] = {key: value for key, value in result.items()
                                  if isinstance(value, (bool, int, float, str))}
        if not result.get('success'):
            finish('macro legalization failed')
    stdcell_def = stage('stdcell', macro_def, macro_place=False)
    shutil.copy2(stdcell_def, final)
    record['final_def'] = final
    finish()


if __name__ == '__main__':
    main()
