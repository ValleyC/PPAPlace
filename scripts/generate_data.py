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
import shlex
import signal
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def random_hyperparams(rng):
    """Sample one DREAMPlace configuration."""
    macro_halo = int(rng.integers(0, 11))
    return {
        'density_weight': float(10 ** rng.uniform(-5, -3)),
        'learning_rate': float(10 ** rng.uniform(-3, -1.5)),
        'gamma': float(rng.uniform(2.0, 10.0)),
        'target_density': float(rng.uniform(0.70, 0.90)),
        'stop_overflow': float(rng.choice([0.05, 0.07, 0.10, 0.15])),
        'random_seed': int(rng.integers(1, 100000)),
        'gp_noise_ratio': float(rng.uniform(0.01, 0.05)),
        'wirelength': str(rng.choice(['weighted_average', 'logsumexp'])),
        'macro_halo_x': macro_halo,
        'macro_halo_y': macro_halo,
        'iteration': int(rng.choice([800, 1000, 1200, 1500])),
    }


def order_lef_files(lef_dir):
    """Return absolute LEFs in parser-safe technology/cell/macro order.

    DREAMPlace runs from its own installation directory, not the caller's cwd.
    """
    lef_dir = os.path.abspath(os.path.expanduser(lef_dir))
    names = [name for name in os.listdir(lef_dir) if name.endswith('.lef')]

    def priority(name):
        lower = name.lower()
        if 'tech' in lower:
            return 0, lower
        if lower in ('cells.lef',) or 'macro.mod.lef' in lower:
            return 1, lower
        return 2, lower

    return [os.path.join(lef_dir, name) for name in sorted(names, key=priority)]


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


def run_dreamplace(dreamplace_dir, config_path, dreamplace_cmd=None,
                   timeout=300, log_path=None):
    """Run DREAMPlace and return ``(success, hpwl)``.

    ``dreamplace_cmd`` may name a launcher that activates DREAMPlace's Python
    environment (for example ``~/bin/dreamplace-chipbench``).  Using an argv
    list instead of ``shell=True`` also keeps paths and process termination
    predictable on remote machines.
    """
    if dreamplace_cmd:
        cmd = shlex.split(dreamplace_cmd) + [os.path.abspath(config_path)]
    else:
        cmd = [sys.executable,
               os.path.join(os.path.abspath(dreamplace_dir),
                            'dreamplace', 'Placer.py'),
               os.path.abspath(config_path)]
    hpwl = None
    try:
        proc = subprocess.Popen(
            cmd, cwd=dreamplace_dir, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, start_new_session=True)
        output, _ = proc.communicate(timeout=timeout)
        if log_path:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            with open(log_path, 'w', encoding='utf-8') as stream:
                stream.write(output)
        for line in output.splitlines():
            if 'wHPWL' in line:
                parts = line.split('wHPWL')
                if len(parts) > 1:
                    try:
                        hpwl = float(parts[1].split(',')[0].strip())
                    except ValueError:
                        pass
        return proc.returncode == 0, hpwl
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (AttributeError, ProcessLookupError):
            proc.kill()
        output, _ = proc.communicate()
        if log_path:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            with open(log_path, 'w', encoding='utf-8') as stream:
                stream.write(output)
                stream.write(f'\nTIMEOUT after {timeout} seconds\n')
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
    parser.add_argument(
        '--benchmark_root', default=None,
        help='Root containing <circuit>/lef and <circuit>/def; defaults to '
             '<dreamplace_dir>/benchmarks/chipbench')
    parser.add_argument(
        '--dreamplace_cmd', default=None,
        help='Optional DREAMPlace launcher command; defaults to the current '
             'Python interpreter and <dreamplace_dir>/dreamplace/Placer.py')
    parser.add_argument('--timeout', type=int, default=900,
                        help='Per-DREAMPlace-stage timeout in seconds')
    parser.add_argument('--output_dir', default=None)
    parser.add_argument('--n_configs', type=int, default=1000)
    parser.add_argument(
        '--n_target', type=int, default=500,
        help='Stop after this many DREAMPlace successes; use 0 to evaluate '
             'all sampled configurations so later OpenROAD failures can be '
             'replaced by the next successful configuration')
    parser.add_argument('--master_seed', type=int, default=42)
    parser.add_argument(
        '--jobs', type=int, default=1,
        help='Number of configurations to evaluate concurrently. Parallel '
             'execution is supported when --n_target=0; the sampled '
             'configuration list remains deterministic.')
    parser.add_argument('--skip_existing', action='store_true')
    parser.add_argument('--ignore_soft_blockages', action='store_true',
                        help='Generate without inherited SOFT placement guides; keep hard/routing blockages')
    parser.add_argument(
        '--keep_intermediates', action='store_true',
        help='Keep mixed-size, legalized, and std-cell DREAMPlace outputs. '
             'By default only final DEFs, configs, status, and logs are kept.')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be at least 1')
    if args.jobs > 1 and args.n_target != 0:
        parser.error('--jobs > 1 requires --n_target=0')

    circuit = args.circuit
    dp_dir = os.path.abspath(os.path.expanduser(args.dreamplace_dir))
    benchmark_root = (args.benchmark_root or
                      os.path.join(dp_dir, 'benchmarks', 'chipbench'))
    benchmark_root = os.path.abspath(os.path.expanduser(benchmark_root))
    bench_dir = os.path.join(benchmark_root, circuit)

    if args.output_dir is None:
        args.output_dir = os.path.join('data', 'dreamplace', circuit)
    args.output_dir = os.path.abspath(os.path.expanduser(args.output_dir))
    os.makedirs(args.output_dir, exist_ok=True)

    # Discover LEF files
    lef_dir = os.path.join(bench_dir, 'lef')
    lef_files = order_lef_files(lef_dir)

    def_dir = os.path.join(bench_dir, 'def')
    def_candidates = [
        os.path.join(def_dir, 'pre_place.def'),
        os.path.join(def_dir, 'floorplan_unplaced.def'),
        os.path.join(def_dir, 'macro_placed.def'),
    ]
    def_input = next((path for path in def_candidates if os.path.isfile(path)),
                     None)
    if def_input is None:
        raise FileNotFoundError(
            f'No DREAMPlace input DEF found in {def_dir}; expected one of '
            'pre_place.def, floorplan_unplaced.def, or macro_placed.def')

    runtime_config_dir = os.path.join(args.output_dir, 'runtime_configs')
    runtime_result_dir = os.path.join(args.output_dir, 'dreamplace_results')
    os.makedirs(runtime_config_dir, exist_ok=True)
    os.makedirs(runtime_result_dir, exist_ok=True)
    removed_soft_guides = 0
    if args.ignore_soft_blockages:
        from ppaplace.data import remove_soft_placement_blockages
        with open(def_input, encoding='utf-8') as stream:
            cleaned, removed_soft_guides = remove_soft_placement_blockages(stream.read())
        def_input = os.path.join(runtime_config_dir, 'placement_input.def')
        with open(def_input, 'w', encoding='utf-8') as stream:
            stream.write(cleaned)
        print(f'Ignoring {removed_soft_guides} inherited soft placement guides; hard/routing blockages retained.', flush=True)

    rng = np.random.default_rng(args.master_seed)
    configs = [random_hyperparams(rng) for _ in range(args.n_configs)]

    # Save configs
    for i, hp in enumerate(configs):
        hp['config_id'] = f'cfg_{i:03d}'
    with open(os.path.join(args.output_dir, 'configs.json'), 'w') as f:
        json.dump(configs, f, indent=2)

    status_path = os.path.join(args.output_dir, 'generation_status.json')
    try:
        with open(status_path, encoding='utf-8') as stream:
            generation_status = json.load(stream)
    except (OSError, ValueError):
        generation_status = {}

    status_lock = threading.Lock()

    def record_status(cid, status, **details):
        # A single lock protects both the in-memory dictionary and the atomic
        # status-file replacement when configurations run concurrently.
        with status_lock:
            generation_status[cid] = {
                'status': status,
                'updated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                            time.gmtime()),
                **details,
            }
            temporary = status_path + '.tmp'
            with open(temporary, 'w', encoding='utf-8') as stream:
                json.dump(generation_status, stream, indent=2, sort_keys=True)
            os.replace(temporary, status_path)

    # Parsing the circuit for every sampled configuration is prohibitively
    # expensive for the larger ChiPBench designs. Cache it once per process.
    from ppaplace.data import load_chipbench_circuit
    from ppaplace.legalize import legalize_dreamplace_output
    circuit_data = load_chipbench_circuit(bench_dir, use_reference=False)

    def process_config(hp):
        """Run one deterministic sampled configuration.

        All paths are configuration-specific; the only shared mutable state is
        the generation-status file, which ``record_status`` serializes.
        """
        cid = hp['config_id']
        final_def = os.path.join(args.output_dir, f'{cid}_final.def')
        archived_def = final_def + '.zst'
        config_started = time.time()

        with status_lock:
            prior_status = generation_status.get(cid, {}).get('status')
        archived_success = False
        if (args.skip_existing and os.path.isfile(archived_def)
                and prior_status == 'success'):
            archived_success = subprocess.run(
                ['zstd', '-q', '-t', archived_def],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode == 0
        if args.skip_existing and (os.path.exists(final_def)
                                   or archived_success):
            # Preserve original HPWL and timing metadata across a resumable
            # restart. A validated .def.zst is the lossless temporary-corpus
            # representation used for storage-heavy circuits.
            if prior_status != 'success':
                record_status(cid, 'success', final_def=final_def,
                              reused_existing=True)
            return True

        # Step 1: mixed-size GP
        result_dir = os.path.join(runtime_result_dir, f'{cid}_mixed')
        stdcell_result_dir = os.path.join(runtime_result_dir,
                                          f'{cid}_stdcell')
        leg_path = os.path.join(runtime_result_dir, f'{cid}_legalized.def')
        cfg = make_dreamplace_config(circuit, hp, lef_files, def_input, result_dir)
        cfg_path = os.path.join(runtime_config_dir, f'{cid}_mixed.json')
        cfg3_path = os.path.join(runtime_config_dir, f'{cid}_stdcell.json')
        with open(cfg_path, 'w') as f:
            json.dump(cfg, f, indent=2)

        try:
            mixed_started = time.time()
            ok, mixed_hpwl = run_dreamplace(
                dp_dir, cfg_path, args.dreamplace_cmd, args.timeout,
                os.path.join(args.output_dir, 'logs', f'{cid}_mixed.log'))
            mixed_seconds = time.time() - mixed_started
            gp_def = find_gp_def(result_dir)
            if not ok or not gp_def:
                record_status(cid, 'mixed_failed',
                              mixed_seconds=mixed_seconds,
                              total_seconds=time.time() - config_started)
                return False

            # Step 2: Legalization
            legalize_started = time.time()
            result = legalize_dreamplace_output(gp_def, circuit_data, leg_path)
            legalize_seconds = time.time() - legalize_started
            if not result.get('success'):
                record_status(cid, 'legalization_failed',
                              mixed_seconds=mixed_seconds,
                              legalize_seconds=legalize_seconds,
                              total_seconds=time.time() - config_started,
                              legalizer=result)
                return False

            # Step 3: std-cell-only GP
            cfg3 = make_dreamplace_config(
                circuit, hp, lef_files, leg_path, stdcell_result_dir)
            cfg3.pop('macro_place_flag', None)
            with open(cfg3_path, 'w') as f:
                json.dump(cfg3, f, indent=2)

            stdcell_started = time.time()
            ok, stdcell_hpwl = run_dreamplace(
                dp_dir, cfg3_path, args.dreamplace_cmd, args.timeout,
                os.path.join(args.output_dir, 'logs', f'{cid}_stdcell.log'))
            stdcell_seconds = time.time() - stdcell_started
            sc_def = find_gp_def(stdcell_result_dir)
            if ok and sc_def:
                shutil.copy2(sc_def, final_def)
                record_status(
                    cid, 'success', final_def=final_def,
                    mixed_hpwl=mixed_hpwl, stdcell_hpwl=stdcell_hpwl,
                    mixed_seconds=mixed_seconds,
                    legalize_seconds=legalize_seconds,
                    stdcell_seconds=stdcell_seconds,
                    total_seconds=time.time() - config_started)
                return True

            record_status(
                cid, 'stdcell_failed', mixed_hpwl=mixed_hpwl,
                mixed_seconds=mixed_seconds,
                legalize_seconds=legalize_seconds,
                stdcell_seconds=stdcell_seconds,
                total_seconds=time.time() - config_started)
            return False
        finally:
            for path in (cfg_path, cfg3_path):
                try:
                    os.remove(path)
                except OSError:
                    pass
            if not args.keep_intermediates:
                shutil.rmtree(result_dir, ignore_errors=True)
                shutil.rmtree(stdcell_result_dir, ignore_errors=True)
                try:
                    os.remove(leg_path)
                except OSError:
                    pass

    n_success = 0
    if args.jobs == 1:
        for hp in configs:
            if process_config(hp):
                n_success += 1
                target_text = (str(args.n_target) if args.n_target > 0
                               else 'all')
                print(f"  {hp['config_id']}: OK ({n_success}/{target_text})")
            if args.n_target > 0 and n_success >= args.n_target:
                break
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            futures = {executor.submit(process_config, hp): hp
                       for hp in configs}
            completed = 0
            for future in as_completed(futures):
                hp = futures[future]
                completed += 1
                if future.result():
                    n_success += 1
                    print(f"  {hp['config_id']}: OK "
                          f"({n_success} successful, {completed}/"
                          f"{len(configs)} completed)")

    target_text = str(args.n_target) if args.n_target > 0 else 'all sampled'
    print(f"\nDone: {n_success}/{target_text} successful placements")
    with open(os.path.join(args.output_dir, 'generation_complete.json'),
              'w', encoding='utf-8') as stream:
        json.dump({
            'circuit': circuit,
            'sampled_configurations': args.n_configs,
            'dreamplace_successes': n_success,
            'requested_target': args.n_target,
            'master_seed': args.master_seed,
            'ignore_soft_blockages': args.ignore_soft_blockages,
            'removed_soft_placement_guides': removed_soft_guides,
            'completed_at': time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                          time.gmtime()),
        }, stream, indent=2, sort_keys=True)
    if args.n_target > 0 and n_success < args.n_target:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
