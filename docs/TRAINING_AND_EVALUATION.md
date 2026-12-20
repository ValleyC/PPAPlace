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
  --benchmark_root /path/to/ChiPBench/dataset/data \
  --placement_root /path/to/work \
  --output results/evaluation.json
```

The published dataset holds the ten training circuits only. Labeled
placements of the test circuits are generated with `scripts/generate_data.py`
and `scripts/grt_eval.sh`, exactly as for a training circuit. For every
circuit, `--placement_root` must then contain

```text
<placement_root>/<circuit>/cfg_000_final.def
<placement_root>/<circuit>/grt_jsons/cfg_000_grt.json
```

and `--benchmark_root` the circuit's `lef/` and `def/` inputs. ChiPBench
stores `black_parrot` under `bp`; the scripts accept either name.
Alternatively use `--cache_dir /path/to/evaluation-features`. Evaluation
excludes recorded training and validation identities by default. Missing or
non-finite labels are errors, not zero-slack substitutes.

## Place a test circuit

```bash
python scripts/place.py \
  --circuit swerv_wrapper \
  --dreamplace_dir /path/to/DREAMPlace/install \
  --benchmark_root /path/to/ChiPBench/dataset/data \
  --output_dir results/swerv_wrapper/default \
  --ignore_soft_blockages
```

This runs the three passes of `scripts/generate_data.py` (mixed-size global
placement, macro legalization, standard-cell placement with the macros
fixed) with DREAMPlace's default hyperparameters: target density 0.8,
density weight 8e-5, learning rate 0.01, weighted-average wirelength with
gamma 4, 1000 iterations, stop overflow 0.1, and random seed 1000.
`--target_density` and `--seed` change the two that matter most. The output
directory receives `placement.def`, the DREAMPlace configurations
`mixed.json` and `stdcell.json`, and the logs.

Every ChiPBench `pre_place.def` carries SOFT placement blockages left by the
Hier-RTLMP floorplan, and the pinned DREAMPlace treats them as hard
obstacles. `--ignore_soft_blockages` removes them and keeps hard and routing
blockages. Use it for the test circuits: with the guides in place the cells
of `swerv_wrapper` do not fit in the remaining area and the placement does
not converge.

## Refine a placement

```bash
python scripts/refine.py \
  --checkpoint checkpoints/ppaplace.pt \
  --circuit_dir /path/to/ChiPBench/dataset/data/swerv_wrapper \
  --input_def results/swerv_wrapper/default/placement.def \
  --output_def results/swerv_wrapper/refine/macros.def \
  --steps 30 --lr 0.001 --max_displacement 0.05 \
  --report_json results/swerv_wrapper/refine/refinement.json

python scripts/place.py \
  --circuit swerv_wrapper \
  --dreamplace_dir /path/to/DREAMPlace/install \
  --benchmark_root /path/to/ChiPBench/dataset/data \
  --macro_def results/swerv_wrapper/refine/macros.def \
  --output_dir results/swerv_wrapper/refine
```

The displacement limit uses normalized placement coordinates. Refinement
optimizes macros with full standard-cell and pin context. Export checks
macro legality and preserves standard-cell coordinates and component
orientations. Exported macro corners snap to a grid of 10 DEF units and
coordinates are compared in single precision, so a macro that reaches the
limit can exceed it by at most one grid step plus round-off; the export
check allows this amount. Macros are fixed only in the exported DEF
for the subsequent standard-cell placement and routing handoff.

The second command is that standard-cell placement: with `--macro_def`,
`scripts/place.py` runs only its third pass and places the standard cells
again around the refined macros.

## Co-optimize a placement

```bash
python scripts/coopt.py \
  --checkpoint checkpoints/ppaplace.pt \
  --circuit_dir /path/to/ChiPBench/dataset/data/swerv_wrapper \
  --dreamplace_dir /path/to/DREAMPlace/install \
  --config results/swerv_wrapper/default/mixed.json \
  --output_dir results/swerv_wrapper/coopt \
  --weight_mode relative
```

`scripts/coopt.py` runs the mixed-size DREAMPlace pass of the given
configuration and adds the gradient of `ppaplace.coopt.PPACoObjective` to
DREAMPlace's wirelength and density gradient. The interfaces are:

- **Coordinates.** The surrogate reads component centres normalized to
  [-1, 1] over the die, DREAMPlace optimizes scaled and shifted lower-left
  corners. The script converts with the node sizes, scale factor, and shift
  factor of the run and stops if the two descriptions of the input DEF
  disagree. All current coordinates, standard cells included, are passed to
  the surrogate at every evaluation.
- **Gradient.** The surrogate gradient is mapped back by the chain rule and
  applied to movable nodes only. It is added before DREAMPlace's
  preconditioner, so the preconditioner acts on the combined gradient. No
  other scaling is applied than the weight described below.
- **Schedule.** The step counter counts optimizer steps and does not reset
  between DREAMPlace's placement stages. The term is zero for the first
  `--warmup` 200 steps, rises linearly to its weight at step `--total` 1000,
  the iteration count of the DREAMPlace configuration, and is evaluated
  every 10 steps; between evaluations the last gradient is held.
- **Stopping.** DREAMPlace's own stopping criterion is unchanged. A run that
  reaches its stop overflow before step `--total` ends with the weight
  below `--lam`. `trace.jsonl` records the weight of every evaluation and
  the number of steps of the run.
- **Handoff.** Macros are legalized and standard cells keep their
  co-optimized positions; no further standard-cell placement is run. The
  result is routed in `global` mode. To apply refinement after
  co-optimization, pass the resulting `placement.def` to `scripts/refine.py`
  and continue as above.

The weight has two readings, selected by `--weight_mode`:

- `eq9` adds `lambda * d(WNS^ + TNS^)/dx` as written. The surrogate output
  is a normalized score of order one and DREAMPlace's wirelength is a sum
  over all nets, so with `lambda = 0.01` the term is many orders of
  magnitude smaller than the wirelength gradient and the placement stays
  within DREAMPlace's run-to-run variation.
- `relative` scales the surrogate gradient once, at its first evaluation, by
  the ratio of the wirelength gradient norm to the surrogate gradient norm.
  `lambda` is then the size of the term relative to the wirelength gradient,
  which is how DREAMPlace treats its own density weight.

Every evaluation appends both gradient norms to `trace.jsonl` in the output
directory. `--control` measures the term without adding it and gives the
run-to-run reference for the same configuration.

## Route and compare

```bash
export CHIPBENCH_ROOT=/path/to/ChiPBench

bash scripts/route_eval.sh global swerv_wrapper swerv_refine \
  results/swerv_wrapper/refine/route results/swerv_wrapper/refine/placement.def

bash scripts/route_eval.sh baseline swerv_wrapper swerv_rtlmp \
  results/swerv_wrapper/rtlmp/route
```

`scripts/route_eval.sh` runs the ChiPBench flow through detailed routing
and writes `metrics.json` with post-detailed-routing WNS, TNS, congestion,
power, and design-rule violations. `global` keeps the complete placement, as the training labels
do. `macro` keeps only the macros and lets the flow place the standard
cells. `baseline` is ChiPBench's default flow from synthesis with Hier-RTLMP
macro placement, the reference that results are normalized by. Run the
reference in the same environment as the placements it is compared with.

To measure the spread, repeat the sequence with other seeds.
`scripts/train.py --seed` changes the predictor and `scripts/place.py --seed`
changes DREAMPlace's initial placement. Report which one was varied.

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
