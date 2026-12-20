# Native Linux reproduction workflow

This guide runs PPAPlace, DREAMPlace, ChiPBench, and OpenROAD directly on a
Linux machine. WSL and Docker are not required.

## Reference toolchain

Exact reproduction should use the following versions:

| Component | Reference version |
| --- | --- |
| PPAPlace | this repository, version 1.0.0 |
| DREAMPlace | commit `c022df96e4ae62962966d0b33ae81c4782363395` |
| PyTorch / CUDA | 2.0.1 / 11.8 |
| ChiPBench | commit `ea28bebab06977b348a74d3fd07275bb828ca68e` |
| OpenROAD | `v2.0-17198-g8396d0866` |
| Yosys | `0.47+116 (4b3c03dab)` |
| KLayout | 0.28.8 |

Newer versions may work, but they can change placement, routing, or timing
results. Record all tool versions with each reproduced experiment.

## Suggested layout

The scripts accept environment variables, so no absolute user or host path is
required. One convenient layout is:

```text
$HOME/Code/PPAPlace
$HOME/opt/DREAMPlace
$HOME/opt/ChiPBench
$HOME/opt/openroad-chipbench
$HOME/experiments/ppaplace
```

Install PPAPlace into the same Python environment used for model training:

```bash
cd "$HOME/Code/PPAPlace"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Build DREAMPlace and prepare the ChiPBench/OpenROAD flow using the two setup
guides in this directory. Then export the installation locations:

```bash
export PPAPLACE_ROOT="$HOME/Code/PPAPlace"
export DREAMPLACE_ROOT="$HOME/opt/DREAMPlace"
export CHIPBENCH_ROOT="$HOME/opt/ChiPBench"
export CHIPBENCH_FLOW_DIR="$CHIPBENCH_ROOT/flow"
export CHIPBENCH_DATASET_ROOT="$CHIPBENCH_ROOT/dataset/data"
export OPENROAD_EXE=/path/to/openroad
export YOSYS_EXE=/path/to/yosys
export KLAYOUT_CMD=/path/to/klayout
```

## Verify the toolchain

Check the individual tools before starting a long run:

```bash
"$OPENROAD_EXE" -version
"$YOSYS_EXE" -V
"$KLAYOUT_CMD" -zz -v
python "$DREAMPLACE_ROOT/dreamplace/Placer.py" --help
python -c "import ppaplace, torch; print(ppaplace.__version__, torch.__version__)"
```

The optional launchers in `scripts/server/` can be installed into
`$HOME/bin` with:

```bash
sh scripts/server/install-launchers.sh
```

Review their environment-variable defaults first if your installation does
not use the suggested layout. The systemd user services are optional; the
pipeline can be run entirely with the direct commands below.

## Generate one circuit

```bash
work="$HOME/experiments/ppaplace/training_data/bp_fe"

python scripts/generate_data.py \
  --circuit bp_fe \
  --dreamplace_dir "$DREAMPLACE_ROOT" \
  --benchmark_root "$CHIPBENCH_DATASET_ROOT" \
  --output_dir "$work" \
  --n_configs 1000 \
  --n_target 0 \
  --jobs 4 \
  --skip_existing
```

This samples a deterministic configuration list and executes all 1,000
candidates. The final standard-cell-only pass preserves the legalized macro
coordinates for that candidate; it does not reuse one macro placement across
the corpus.

## Produce post-global-routing labels

```bash
NUM_CORES=8 STAGE_TIMEOUT=7200 \
  bash scripts/grt_eval.sh \
  bp_fe "$work" "$work/grt_jsons" 4
```

The fourth argument is an upper bound on parallel OpenROAD workers. The script
also applies circuit-size and available-memory limits. Start conservatively on
machines with less than 64 GiB of RAM.

Select the exact 500 usable samples only after labeling:

```bash
python scripts/select_training_data.py \
  --circuit_dir "$work" \
  --target 500
```

Repeat these steps for:

```text
bp_fe bp_be12 isa_npu bp_multi or1200 swerv_wrapper43
vga_lcd ethernet dft68 mor1kx
```

## Audit and train

Use the public audit commands before training:

```bash
python scripts/verify_placement_diversity.py --help
python scripts/audit_live_training_labels.py --help
python scripts/audit_live_training_tensors.py --help
python scripts/audit_reproduction.py --help
```

Train with either the regenerated root or the unpacked
[PPAPlace-5000 dataset](https://huggingface.co/datasets/ValleyC/PPAPlace-5000):

```bash
python scripts/train.py \
  --data_root /path/to/ppaplace-training-5000 \
  --circuits bp_fe,bp_be12,isa_npu,bp_multi,or1200,swerv_wrapper43,vga_lcd,ethernet,dft68,mor1kx \
  --epochs 200 \
  --save checkpoints/ppaplace.pt
```

## Label-fidelity reproduction

The fidelity study uses 20 RTLMP configurations for each of ten circuits.
Run circuits sequentially or with conservative parallelism:

```bash
bash scripts/label_fidelity.sh \
  bp_fe "$HOME/experiments/ppaplace/label_fidelity/raw" 4 4
```

After all 200 artifacts are present, run:

```bash
python scripts/audit_live_fidelity.py --help
python scripts/analyze_label_fidelity.py --help
python scripts/analyze_fidelity_congestion.py --help
```

## Long-run safety

- Keep placement generation and OpenROAD worker counts within physical RAM.
- Store experiments outside the Git repository.
- Use `--skip_existing` for restartable DREAMPlace generation.
- Keep the generated configuration ledger and final manifests with the run.
- Do not treat intermediate or partially sealed directories as final data.
- Run the independent audits again after copying or packaging a corpus.
