# PPAPlace

This is the official implementation of the paper:

> **PPAPlace: Differentiable Cross-Stage Objectives for Chip Placement Optimization**
>
> *Under review at IEEE/ACM International Conference on Computer-Aided Design (ICCAD), 2026.*

PPAPlace trains a differentiable dual-stream predictor (GAT + CNN) on post-global-routing labels to predict post-route PPA from the full mixed-size placement state. The surrogate gradients are exploited in two deployment modes: **PPAPlace-CoOpt** injects the surrogate as a co-objective into DREAMPlace's analytical loop, and **PPAPlace-Refine** applies post-placement projected gradient descent to any converged placement. On five unseen ChiPBench circuits, PPAPlace-CoOpt+Refine improves average WNS by 14% and TNS by 24% over the hierarchical baseline.

## Installation

```bash
pip install -e .
```

**Dependencies:** PyTorch >= 2.0, NumPy, SciPy.

**External tools** (for data generation and evaluation):
- [DREAMPlace](https://github.com/limbo018/DREAMPlace) — see [docs/SETUP_DREAMPLACE.md](docs/SETUP_DREAMPLACE.md)
- [ChiPBench](https://github.com/TILOS-AI-Institute/ChiPBench) — see [docs/SETUP_CHIPBENCH.md](docs/SETUP_CHIPBENCH.md)

## Data Preparation

### 1. Generate Training Placements

```bash
python scripts/generate_data.py \
    --circuit bp_fe \
    --dreamplace_dir /path/to/DREAMPlace/install \
    --n_configs 1000 --n_target 500
```

Repeat for each training circuit. This runs the 3-stage DREAMPlace pipeline (mixed-size GP, legalization, std-cell GP) with randomized hyperparameters.

### 2. Evaluate Through Post-GRT Flow

Copy output DEFs into the ChiPBench Docker container and run:

```bash
docker exec chipbench bash /scripts/grt_eval.sh bp_fe /data/defs /data/grt_jsons 8
```

See [docs/SETUP_CHIPBENCH.md](docs/SETUP_CHIPBENCH.md) for details.

### 3. Expected Data Layout

```
data/
├── chipbench/              # ChiPBench circuit LEF/DEF
│   ├── bp_fe/
│   │   ├── lef/
│   │   └── def/
│   └── ...
└── dreamplace/             # Generated placements + GRT labels
    ├── bp_fe/
    │   ├── cfg_000_final.def
    │   ├── ...
    │   └── grt_jsons/
    │       ├── cfg_000_grt.json
    │       └── ...
    └── ...
```

## Training

```bash
python scripts/train.py \
    --circuits bp_fe,bp_be12,isa_npu,bp_multi,or1200,swerv_wrapper43,vga_lcd,ethernet,dft68,mor1kx \
    --epochs 200 --save checkpoints/ppaplace.pt
```

For leave-one-circuit-out cross-validation:

```bash
python scripts/train.py --mode loco --circuits bp_fe,ethernet,dft68
```

## Inference

### PPAPlace-Refine (Post-Placement Gradient Refinement)

```bash
python scripts/refine.py \
    --checkpoint checkpoints/ppaplace.pt \
    --circuit_dir data/chipbench/swerv_wrapper \
    --input_def results/swerv_wrapper.gp.def \
    --output_def results/swerv_wrapper_refined.def \
    --steps 30 --lr 0.001
```

### PPAPlace-CoOpt (DREAMPlace Co-Objective)

CoOpt injects the surrogate into DREAMPlace's analytical loop. See `ppaplace/coopt.py` for the `PPACoObjective` class that computes the PPA loss and gradients for integration with DREAMPlace's `PlaceObj`.

### Evaluation

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/ppaplace.pt \
    --circuits swerv_wrapper,ariane133,black_parrot,bp_be,ariane136 \
    --data_root data
```

## Repository Structure

```
PPAPlace/
├── ppaplace/                   # Core library
│   ├── model.py                # PPAPredictor (GAT + CNN → MLP)
│   ├── features.py             # Spatial grid & node features (NumPy + differentiable PyTorch)
│   ├── loss.py                 # MSE + pairwise ranking loss
│   ├── data.py                 # DEF/LEF parsing, circuit loading, DEF writing
│   ├── legalize.py             # Macro legalization
│   ├── refine.py               # PPAPlace-Refine (Algorithm 2)
│   └── coopt.py                # PPAPlace-CoOpt (Algorithm 1)
├── scripts/                    # Runnable entry points
│   ├── train.py                # Training (train_all / LOCO cross-validation)
│   ├── evaluate.py             # Ranking evaluation on held-out circuits
│   ├── refine.py               # End-to-end PPAPlace-Refine
│   ├── generate_data.py        # DREAMPlace training data generation
│   └── grt_eval.sh             # ChiPBench post-GRT evaluation (Docker)
├── configs/
│   └── default.yaml            # Default hyperparameters
├── docs/
│   ├── SETUP_DREAMPLACE.md     # DREAMPlace build & benchmark setup
│   └── SETUP_CHIPBENCH.md      # ChiPBench Docker setup & evaluation workflow
├── requirements.txt
└── setup.py
```
