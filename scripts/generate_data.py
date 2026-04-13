#!/usr/bin/env python3
"""
Generate training data: DREAMPlace with randomized hyperparameters.

Pipeline per configuration:
  1. Mixed-size global placement (macros + std cells move).
  2. Macro legalization (fix overlaps).
  3. Standard-cell-only global placement (macros fixed).

Output DEFs are then evaluated through ChiPBench post-GRT flow to
produce PPA labels. See scripts/grt_eval.sh.

Usage:
    python scripts/generate_data.py --circuit bp_fe --n_configs 1000 \
        --dreamplace_dir /path/to/DREAMPlace/install \
        --output_dir data/dreamplace/bp_fe
"""

import os
import sys
import json
import time
import glob
import shutil
import subprocess
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def random_hyperparams(rng):
    """Sample one DREAMPlace configuration."""
    return {
        'density_weight': float(10 ** rng.uniform(-5, -3)),
        'learning_rate': float(10 ** rng.uniform(-3, -1.5)),
        'gamma': float(rng.uniform(2.0, 10.0)),
        'target_density': float(rng.uniform(0.70, 0.90)),
        'stop_overflow': float(rng.choice([0.05, 0.07, 0.10, 0.15])),
        'random_seed': int(rng.integers(1, 100000)),
        'gp_noise_ratio': float(rng.uniform(0.01, 0.05)),
        'wirelength': str(rng.choice(['weighted_average', 'logsumexp'])),
        'macro_halo_x': int(rng.integers(0, 11)),
        'macro_halo_y': int(rng.integers(0, 11)),
        'iteration': int(rng.choice([800, 1000, 1200, 1500])),
    }


def make_dreamplace_config(circuit, hp, lef_files, def_input, result_dir):
    """Build a DREAMPlace JSON config dict."""
    return {
        'gpu': 1,
        'num_bins_x': 512, 'num_bins_y': 512,
        'global_place_stages': [{
            'num_bins_x': 512, 'num_bins_y': 512,
            'iteration': hp['iteration'],
            'learning_rate': hp['learning_rate'],
            'wirelength': hp['wirelength'],
            'optimizer': 'nesterov',
        }],
        'target_density': hp['target_density'],
        'density_weight': hp['density_weight'],
        'gamma': hp['gamma'],
        'random_seed': hp['random_seed'],
        'ignore_net_degree': 100, 'enable_fillers': 1,
        'gp_noise_ratio': hp['gp_noise_ratio'],
        'global_place_flag': 1, 'legalize_flag': 0,
        'detailed_place_flag': 0, 'detailed_place_engine': '',
        'detailed_place_command': '',
        'stop_overflow': hp['stop_overflow'],
        'dtype': 'float32', 'plot_flag': 0,
        'random_center_init_flag': 1, 'sort_nets_by_degree': 0,
        'num_threads': 8, 'deterministic_flag': 0, 'sol_file_format': 'DEF',
        'macro_place_flag': 1,
        'macro_halo_x': hp['macro_halo_x'],
        'macro_halo_y': hp['macro_halo_y'],
        'lef_input': lef_files,
        'def_input': def_input,
        'result_dir': result_dir,
    }


def run_dreamplace(dreamplace_dir, config_path, timeout=300):
    """Run DREAMPlace and return (success, hpwl)."""
    cmd = f"cd {dreamplace_dir} && python3 dreamplace/Placer.py {config_path} 2>&1"
    hpwl = None
    try:
        proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            if 'wHPWL' in line:
                parts = line.split('wHPWL')
                if len(parts) > 1:
                    try:
                        hpwl = float(parts[1].split(',')[0].strip())
                    except ValueError:
                        pass
        proc.wait(timeout=timeout)
        return proc.returncode == 0, hpwl
    except subprocess.TimeoutExpired:
        proc.kill()
        return False, None


def find_gp_def(result_dir):
    """Find .gp.def output in DREAMPlace result directory."""
    matches = glob.glob(os.path.join(result_dir, '**', '*.gp.def'), recursive=True)
    return matches[0] if matches else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--circuit', required=True)
    parser.add_argument('--dreamplace_dir', required=True,
                        help='Path to DREAMPlace install directory')
    parser.add_argument('--output_dir', default=None)
    parser.add_argument('--n_configs', type=int, default=1000)
    parser.add_argument('--n_target', type=int, default=500)
    parser.add_argument('--master_seed', type=int, default=42)
    parser.add_argument('--skip_existing', action='store_true')
    args = parser.parse_args()

    circuit = args.circuit
    dp_dir = args.dreamplace_dir
    bench_dir = os.path.join(dp_dir, 'benchmarks', 'chipbench', circuit)

    if args.output_dir is None:
        args.output_dir = os.path.join('data', 'dreamplace', circuit)
    os.makedirs(args.output_dir, exist_ok=True)

    # Discover LEF files
    lef_dir = os.path.join(bench_dir, 'lef')
    lef_files = [os.path.join('benchmarks', 'chipbench', circuit, 'lef', f)
                 for f in sorted(os.listdir(lef_dir)) if f.endswith('.lef')]

    def_input = f'benchmarks/chipbench/{circuit}/def/pre_place.def'

    rng = np.random.default_rng(args.master_seed)
    configs = [random_hyperparams(rng) for _ in range(args.n_configs)]

    # Save configs
    for i, hp in enumerate(configs):
        hp['config_id'] = f'cfg_{i:03d}'
    with open(os.path.join(args.output_dir, 'configs.json'), 'w') as f:
        json.dump(configs, f, indent=2)

    n_success = 0
    for hp in configs:
        cid = hp['config_id']
        final_def = os.path.join(args.output_dir, f'{cid}_final.def')

        if args.skip_existing and os.path.exists(final_def):
            n_success += 1
            continue

        # Step 1: mixed-size GP
        result_dir = f'results/train_{circuit}_mixed_{hp["random_seed"]}'
        cfg = make_dreamplace_config(circuit, hp, lef_files, def_input, result_dir)
        cfg_path = os.path.join(bench_dir, f'_tmp_{cid}.json')
        with open(cfg_path, 'w') as f:
            json.dump(cfg, f, indent=2)

        ok, _ = run_dreamplace(dp_dir, cfg_path)
        gp_def = find_gp_def(os.path.join(dp_dir, result_dir))
        if not ok or not gp_def:
            continue

        # Step 2: Legalization
        from ppaplace.data import load_chipbench_circuit
        from ppaplace.legalize import legalize_dreamplace_output
        circuit_dir = os.path.join(dp_dir, 'benchmarks', 'chipbench', circuit)
        circuit_data = load_chipbench_circuit(circuit_dir, use_reference=False)
        leg_name = f'train_{cid}_legalized.def'
        leg_path = os.path.join(bench_dir, 'def', leg_name)
        result = legalize_dreamplace_output(gp_def, circuit_data, leg_path)
        if not result.get('success'):
            continue

        # Step 3: std-cell-only GP
        cfg3 = make_dreamplace_config(
            circuit, hp, lef_files,
            f'benchmarks/chipbench/{circuit}/def/{leg_name}',
            f'results/train_{circuit}_stdcell_{hp["random_seed"]}',
        )
        cfg3.pop('macro_place_flag', None)
        cfg3_path = os.path.join(bench_dir, f'_tmp_{cid}_sc.json')
        with open(cfg3_path, 'w') as f:
            json.dump(cfg3, f, indent=2)

        ok, _ = run_dreamplace(dp_dir, cfg3_path)
        sc_def = find_gp_def(os.path.join(
            dp_dir, f'results/train_{circuit}_stdcell_{hp["random_seed"]}'))
        if sc_def:
            shutil.copy2(sc_def, final_def)
            n_success += 1
            print(f"  {cid}: OK ({n_success}/{args.n_target})")

        # Cleanup temp configs
        for p in [cfg_path, cfg3_path]:
            try:
                os.remove(p)
            except OSError:
                pass

        if n_success >= args.n_target:
            break

    print(f"\nDone: {n_success}/{args.n_target} successful placements")


if __name__ == '__main__':
    main()
