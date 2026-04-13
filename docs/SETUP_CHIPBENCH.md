# ChiPBench Setup

[ChiPBench](https://github.com/TILOS-AI-Institute/ChiPBench) provides the end-to-end OpenROAD evaluation flow used to generate post-GRT PPA labels and evaluate final placements.

## Docker Setup (Recommended)

ChiPBench is distributed as a Docker image with all dependencies pre-installed.

```bash
# Pull the ChiPBench Docker image
docker pull tuzj/chipbench:v1.0

# Start container
docker run -d --name chipbench tuzj/chipbench:v1.0 \
    bash -c "while true; do sleep 3600; done"

# Verify
docker exec chipbench ls /ChiPBench/flow/designs/nangate45/
```

### Keep Container Alive

```bash
docker start chipbench
docker exec -d chipbench bash -c 'while true; do sleep 3600; done'
```

## Evaluation Workflow

### 1. Copy DEFs into Docker

```bash
# Copy placement DEFs from host to container
docker cp data/dreamplace/bp_fe/ chipbench:/tmp/training_defs/
```

### 2. Run GRT Evaluation

Copy `scripts/grt_eval.sh` into the container and run:

```bash
docker cp scripts/grt_eval.sh chipbench:/tmp/grt_eval.sh

docker exec chipbench bash /tmp/grt_eval.sh \
    bp_fe /tmp/training_defs /tmp/grt_jsons 8
```

This runs the OpenROAD flow (CTS + global routing) on each DEF with up to 8 parallel workers, producing one JSON per placement.

### 3. Extract Results

```bash
docker cp chipbench:/tmp/grt_jsons/ data/dreamplace/bp_fe/grt_jsons/
```

Each JSON contains post-GRT metrics:
- `globalroute__timing__setup__ws` (WNS)
- `globalroute__timing__setup__tns` (TNS)
- `globalroute__power__total` (Power)

## Evaluation Modes

ChiPBench supports two placement evaluation modes:

- **`mode=macro`**: Only macro positions are taken from input DEF; standard cells are re-placed by OpenROAD. Use for evaluating macro-only methods.
- **`mode=global`**: All component positions (macros + standard cells) are preserved from input DEF. Use for evaluating DREAMPlace outputs where standard cells are already optimized.

PPAPlace uses `mode=global` for evaluating DREAMPlace-based placements.

## Supported Circuits

The 15 ChiPBench circuits used in our experiments:

| Circuit | Macros | Std Cells | Role |
|---------|--------|-----------|------|
| bp_fe | 11 | 33K | Train |
| bp_be12 | 12 | 40K | Train |
| isa_npu | 15 | 55K | Train |
| bp_multi | 20 | 85K | Train |
| or1200 | 24 | 42K | Train |
| swerv_wrapper43 | 43 | 120K | Train |
| vga_lcd | 62 | 165K | Train |
| ethernet | 64 | 82K | Train |
| dft68 | 68 | 90K | Train |
| mor1kx | 78 | 52K | Train |
| swerv_wrapper | 28 | 120K | Test |
| ariane133 | 133 | 180K | Test |
| black_parrot | 52 | 427K | Test |
| bp_be | 10 | 40K | Test |
| ariane136 | 136 | 180K | Test |

## Troubleshooting

**SPECIALNETS errors:** Some circuits (e.g., dft68) include SPECIALNETS sections that cause flow failures. The `grt_eval.sh` script strips these automatically.

**CTS failures:** If CTS fails on a specific DEF, the placement likely has macros blocking clock tree construction. These configurations are excluded from training data.

**Disk space:** Each evaluation produces ~500 MB of intermediate files. The script cleans up after extracting the JSON. Ensure at least 50 GB free space when running parallel evaluations.
