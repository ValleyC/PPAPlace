# Training and evaluation

## Features and targets

Training, evaluation, refinement, and co-optimization use the same complete-
placement feature implementation in `ppaplace.representation`. It includes
standard cells, macros, and full-net pins. Gaussian pin splats, sigmoid boxes,
and smoothed net spans preserve coordinate gradients. The CNN progressively
downsamples its spatial input.

The predictor uses lower-is-better costs `[-WNS, -TNS, Power, Area]`.
Normalization statistics are computed in float64 from training samples only;
exactly constant targets map to zero. Evaluation reports correlations and
top-K selections using the same convention, alongside raw physical labels.

## Prepare features

Download [PPAPlace-5000](https://huggingface.co/datasets/ValleyC/PPAPlace-5000).
The release root should contain `samples.csv` and the circuit archives.
Supply matching ChiPBench benchmark directories with each circuit's `def/`
and `lef/` inputs, plus optional `lef_extra/` macro libraries.

```bash
python scripts/prepare_features.py \
  --release-root /path/to/PPAPlace-5000 \
  --benchmark-root /path/to/ChiPBench/dataset/data \
  --circuits bp_fe,bp_be12,isa_npu,bp_multi,or1200,swerv_wrapper43,vga_lcd,ethernet,dft68,mor1kx \
  --output-dir /path/to/features --device cuda
```

This streams the compressed archives without unpacking all DEFs. Use a new
cache directory when changing source data or feature settings. Use
`--device cpu` when CUDA is unavailable.

## Train

```bash
python scripts/train.py \
  --cache_dir /path/to/features \
  --circuits bp_fe,bp_be12,isa_npu,bp_multi,or1200,swerv_wrapper43,vga_lcd,ethernet,dft68,mor1kx \
  --seed 42 --epochs 200 --eval_every 5 --patience 50 \
  --save checkpoints/ppaplace.pt
```

The default split is 70% training, 15% validation, and 15% reserved test
placements within each circuit. Splits are deterministic; related placements
stay together when group identities are supplied. Checkpoint selection uses
mean validation WNS/TNS Spearman correlation. Reserved test samples are
evaluated after training, not used to select epochs or fit normalization.

For leave-one-circuit-out evaluation, add `--mode loco`. Each fold reserves
one circuit for testing and writes a separate checkpoint and report.
Within-circuit testing and unseen-circuit generalization are distinct measures.

Checkpoints record model dimensions, feature settings, target conventions,
normalization statistics, seeds, and split identities. Feature caches and
checkpoints with incompatible representations cannot be mixed.

## Evaluate

```bash
python scripts/evaluate.py \
  --checkpoint checkpoints/ppaplace.pt \
  --circuits swerv_wrapper,ariane133,black_parrot,bp_be,ariane136 \
  --data_root /path/to/evaluation-data \
  --output results/evaluation.json
```

Supply matching DEF/LEF and label inputs, or use
`--cache_dir /path/to/evaluation-features`. Evaluation excludes recorded
training and validation identities by default. Missing or non-finite labels
are errors, not zero-slack substitutes.

## Refine a placement

```bash
python scripts/refine.py \
  --checkpoint checkpoints/ppaplace.pt \
  --circuit_dir /path/to/ChiPBench/dataset/data/swerv_wrapper \
  --input_def /path/to/input.def \
  --output_def results/refined.def \
  --steps 30 --lr 0.001 --max_displacement 0.05 \
  --report_json results/refinement.json
```

The displacement limit uses normalized placement coordinates. Refinement
optimizes macros with full standard-cell and pin context. Export checks
macro legality and preserves standard-cell coordinates and component
orientations. Macros are fixed only in the exported DEF for the subsequent
standard-cell placement and routing handoff.

Surrogate scores are not physical timing measurements. Measure baseline and
refined placements with identical OpenROAD tools, constraints, and settings.
Report timing, power, congestion, hold violations, and failures together.
Post-global-route estimates are not detailed-route signoff results.

No trained checkpoint or experiment output is included in this source release.
Code tests establish implementation behavior, not manuscript-level PPA results.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```
