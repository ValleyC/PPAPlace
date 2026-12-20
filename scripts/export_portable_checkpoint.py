#!/usr/bin/env python3
"""Export a trained checkpoint with cross-platform path metadata.

Run on the originating OS for older files containing concrete pathlib paths.
Weights, architecture, target semantics, and evaluation selections are unchanged.
The source and any existing destination are never overwritten.
"""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ppaplace.checkpoint import portable_checkpoint, predictor_from_checkpoint


def export_checkpoint(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists() or source.resolve() == destination.resolve():
        raise ValueError('Choose a new destination; existing checkpoints are not overwritten')
    checkpoint = torch.load(source, map_location='cpu', weights_only=False)
    original_model = predictor_from_checkpoint(checkpoint)
    converted = portable_checkpoint(checkpoint)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb') as output:
        torch.save(converted, output)
    reloaded = torch.load(destination, map_location='cpu', weights_only=False)
    exported_model = predictor_from_checkpoint(reloaded)
    before, after = original_model.state_dict(), exported_model.state_dict()
    if before.keys() != after.keys() or any(not torch.equal(value, after[key])
                                          for key, value in before.items()):
        raise ValueError('Exported model parameters differ from source')
    return dict(source=str(source), destination=str(destination),
                parameters_identical=True, parameter_tensors=len(before),
                validation_score=checkpoint.get('validation_score'),
                changes='Path metadata serialized as strings; no model or selection changes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(export_checkpoint(args.input, args.output), indent=2))


if __name__ == '__main__':
    main()
