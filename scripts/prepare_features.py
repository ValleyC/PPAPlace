#!/usr/bin/env python3
"""Stream release archives into compact features without extracting all DEFs."""

import argparse
import csv
import json
from pathlib import Path
import sys
import tarfile
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ppaplace.data import benchmark_dir, load_chipbench_circuit, parse_placement_state
from ppaplace.representation import FEATURE_VERSION, extract_features


def prepare_circuit(release_root, benchmark_root, circuit, output, device,
                    grid_size=64, limit=None):
    import zstandard
    with (release_root / 'samples.csv').open(newline='', encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r['circuit'] == circuit]
    rows = rows[:limit] if limit else rows
    if not rows:
        raise ValueError(f'No sample-index rows for {circuit}')
    ids = [r['config_id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f'Duplicate sample IDs for {circuit}')
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        with np.load(output, allow_pickle=False) as cache:
            metadata = json.loads(str(cache['metadata']))
            if (metadata['feature_version'] != FEATURE_VERSION
                    or metadata['feature_config']['grid_size'] != grid_size
                    or cache['sample_ids'].tolist() != ids):
                raise ValueError(f'Existing feature cache has different semantics: {output}')
        print(f'{circuit}: reuse {len(ids)} cached samples', flush=True)
        return
    circuit_dir = benchmark_dir(benchmark_root, circuit)
    cdata = load_chipbench_circuit(circuit_dir, circuit)
    by_member = {r['def_member']: r for r in rows}
    samples = {}
    start = time.monotonic()
    for archive_name in sorted({r['archive'] for r in rows}):
        archive_path = release_root / archive_name
        with archive_path.open('rb') as compressed:
            with zstandard.ZstdDecompressor().stream_reader(compressed) as stream:
                with tarfile.open(fileobj=stream, mode='r|') as archive:
                    for member in archive:
                        member_name = member.name[2:] if member.name.startswith('./') else member.name
                        row = by_member.get(member_name)
                        if row is None:
                            continue
                        if not member.isfile():
                            raise ValueError(f'Expected regular DEF member: {member.name}')
                        with archive.extractfile(member) as f:
                            inside = False
                            lines = []
                            for line_bytes in f:
                                line = line_bytes.decode('utf-8')
                                if not inside:
                                    if line.lstrip().startswith('COMPONENTS '):
                                        inside = True
                                    continue
                                if line.lstrip().startswith('END COMPONENTS'):
                                    break
                                lines.append(line)
                        if not inside:
                            raise ValueError(f'No COMPONENTS section: {member.name}')
                        placement = parse_placement_state(member.name, cdata, ''.join(lines))
                        nf, grid = extract_features(placement, cdata, device, grid_size=grid_size)
                        label = [float(row[k]) for k in ('wns', 'tns', 'power', 'area')]
                        if not all(np.isfinite(x).all() for x in (nf, grid, label)):
                            raise ValueError(f'Non-finite sample: {member.name}')
                        samples[row['config_id']] = (nf, grid, label)
                        if len(samples) == 1 or len(samples) % 25 == 0:
                            elapsed = time.monotonic() - start
                            print(f'{circuit}: {len(samples)}/{len(rows)}, {elapsed:.1f}s, '
                                  f'{len(placement["component_positions"])} components, '
                                  f'{len(placement["pin_positions"])} pins', flush=True)
                        if len(samples) == len(rows):
                            break
    if set(samples) != set(ids):
        raise ValueError(f'Missing archive members for {set(ids) - set(samples)}')
    metadata = dict(feature_version=FEATURE_VERSION, feature_config={'grid_size': grid_size},
                    circuit=circuit, count=len(ids), source=str(release_root),
                    benchmark=circuit_dir, label_stage='post_global_route',
                    extraction_seconds=time.monotonic() - start)
    temporary = output.with_suffix('.partial.npz')
    np.savez_compressed(temporary,
        node_features=np.stack([samples[i][0] for i in ids]),
        spatial_grid=np.stack([samples[i][1] for i in ids]),
        targets=np.asarray([samples[i][2] for i in ids], dtype=np.float64),
        edge_index=cdata['edge_index'], edge_weights=cdata['edge_weights'],
        sample_ids=np.asarray(ids), metadata=json.dumps(metadata))
    temporary.replace(output)
    print(f'{circuit}: saved {output} ({output.stat().st_size / 2**20:.1f} MiB)', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release-root', type=Path, required=True)
    p.add_argument('--benchmark-root', type=Path, required=True)
    p.add_argument('--circuits', required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--grid-size', type=int, default=64)
    p.add_argument('--limit', type=int)
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    for circuit in args.circuits.split(','):
        prepare_circuit(args.release_root, args.benchmark_root, circuit,
                        args.output_dir / f'{circuit}.npz', args.device,
                        args.grid_size, args.limit)


if __name__ == '__main__':
    main()
