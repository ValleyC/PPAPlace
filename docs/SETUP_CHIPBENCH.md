# ChiPBench and OpenROAD setup

[ChiPBench](https://github.com/MIRALab-USTC/ChiPBench) provides the circuits
and OpenROAD flow used for post-global-routing labels and final evaluation.
Exact reproduction uses ChiPBench commit
`ea28bebab06977b348a74d3fd07275bb828ca68e` and OpenROAD
`v2.0-17198-g8396d0866`.

## Obtain ChiPBench

```bash
git clone https://github.com/MIRALab-USTC/ChiPBench.git
cd ChiPBench
git checkout ea28bebab06977b348a74d3fd07275bb828ca68e
```

Follow the upstream repository's dataset instructions and verify that the
following roots exist:

```text
ChiPBench/dataset/data
ChiPBench/flow/designs/nangate45
```

## Native Linux mode

Install the reference OpenROAD, Yosys, and KLayout versions, then export their
locations before invoking PPAPlace:

```bash
export CHIPBENCH_ROOT=/path/to/ChiPBench
export CHIPBENCH_FLOW_DIR="$CHIPBENCH_ROOT/flow"
export CHIPBENCH_DATASET_ROOT="$CHIPBENCH_ROOT/dataset/data"
export OPENROAD_EXE=/path/to/openroad
export YOSYS_EXE=/path/to/yosys
export KLAYOUT_CMD=/path/to/klayout

"$OPENROAD_EXE" -version
test -f "$CHIPBENCH_FLOW_DIR/designs/nangate45/bp_fe_top/config.mk"
```

ChiPBench's flow scripts run inside OpenROAD's embedded Python and import
`networkx` and `tqdm`. Install both for the Python version that the OpenROAD
binary is linked against.

Evaluate placement DEFs with:

```bash
NUM_CORES=8 STAGE_TIMEOUT=7200 bash scripts/grt_eval.sh \
  bp_fe /path/to/defs /path/to/grt_jsons 4
```

Each successful JSON contains the post-GRT timing, power, and area fields used
by PPAPlace. The script uses ChiPBench's global-placement mode for DREAMPlace
outputs and cleans bulky per-run flow products after extracting the labels.

For post-detailed-routing results of a single placement, and for the
Hier-RTLMP reference, use `scripts/route_eval.sh`; see
[training and evaluation](TRAINING_AND_EVALUATION.md#route-and-compare).

## Docker-compatible mode

The same evaluator can run inside a ChiPBench-compatible container. Mount the
repository and data instead of copying large run directories when possible:

```bash
docker run --rm \
  -v "$PWD:/workspace/PPAPlace:ro" \
  -v /path/to/defs:/data/defs:ro \
  -v /path/to/grt_jsons:/data/grt_jsons \
  tuzj/chipbench:v1.0 \
  bash /workspace/PPAPlace/scripts/grt_eval.sh \
    bp_fe /data/defs /data/grt_jsons 4
```

The native reference environment is preferred when reproducing the published
corpus because it makes tool versions and resource controls explicit.

## Evaluation modes

- `macro`: preserve input macro positions and re-place standard cells.
- `global`: preserve the complete DREAMPlace placement state.

PPAPlace's training-label workflow uses the complete global placement.

## Troubleshooting

- **Missing design config:** check circuit aliases (`bp_fe` maps to
  `bp_fe_top`, `bp_be` to `bp_be_top`, and `bp_multi` to `bp_multi_top`).
  `black_parrot` keeps its design name, but its dataset directory and its
  flow products are named `bp`.
- **CTS or routing failure:** retain the failure log but exclude the candidate
  from the selected training corpus.
- **Out of memory:** lower the final `grt_eval.sh` parallelism argument. It is
  an upper bound; the script also uses circuit-specific and live-memory caps.
- **Disk pressure:** keep `KEEP_FLOW_ARTIFACTS=0` for ordinary label
  generation and store experiments outside the repository.
- **Version drift:** record the OpenROAD commit and rerun all compared methods
  with the same binary.
