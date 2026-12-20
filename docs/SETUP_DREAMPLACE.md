# DREAMPlace setup

PPAPlace uses [DREAMPlace](https://github.com/limbo018/DREAMPlace) for
analytical placement. Exact reproduction uses commit
`c022df96e4ae62962966d0b33ae81c4782363395` with PyTorch 2.0.1 and CUDA 11.8.

## Prerequisites

- Linux (the reference environment uses Ubuntu 22.04)
- A CUDA-capable NVIDIA GPU and matching driver
- CMake 3.14 or newer
- A compiler supported by the selected CUDA toolkit
- Boost, Bison, Flex, and zlib development packages
- Git LFS and Git submodule support

Follow DREAMPlace's upstream build instructions for the exact CUDA and
PyTorch combination on your machine. A typical source build is:

```bash
git clone --recursive https://github.com/limbo018/DREAMPlace.git
cd DREAMPlace
git checkout c022df96e4ae62962966d0b33ae81c4782363395
git submodule update --init --recursive

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install the PyTorch build appropriate for your CUDA environment here.

mkdir -p build
cd build
cmake .. \
  -DCMAKE_INSTALL_PREFIX=../install \
  -DPython_EXECUTABLE="$(command -v python)"
cmake --build . --parallel "$(nproc)"
cmake --install .
```

Notes for the pinned commit:

- The Python interpreter is selected with `-DPython_EXECUTABLE`. The older
  spelling `-DPYTHON_EXECUTABLE` is ignored.
- `-DCMAKE_CUDA_ARCHITECTURES=native` builds only for the installed GPU but
  needs CMake 3.24 or newer; earlier versions reject the value.
- The unit tests bundled with OpenTimer may not compile on recent systems
  (observed with glibc 2.35). They are not needed. Build with
  `cmake --build . --parallel "$(nproc)" -- -k` to continue past them, then
  install.
- In a conda environment, pin `mkl=2023.1.0` with PyTorch 2.0.1; newer MKL
  builds break `import torch`.

Do not apply source-level CUDA compatibility patches blindly. If the pinned
commit does not support a newer GPU architecture or toolkit, first try the
current upstream DREAMPlace instructions and record any necessary deviation
from the reference toolchain.

## Connect the ChiPBench circuits

PPAPlace accepts the ChiPBench dataset root directly through
`--benchmark_root`; copying benchmarks into DREAMPlace is not required:

```bash
python scripts/generate_data.py \
  --circuit bp_fe \
  --dreamplace_dir /path/to/DREAMPlace \
  --benchmark_root /path/to/ChiPBench/dataset/data \
  --output_dir /path/to/work/bp_fe \
  --n_configs 1 \
  --n_target 0
```

Use a one-configuration smoke test before launching the full 1,000-candidate
run. A successful candidate directory contains DREAMPlace logs and a final
placement DEF.

`scripts/place.py` places one circuit with DREAMPlace's default settings
and `scripts/coopt.py` runs PPAPlace-CoOpt; see
[training and evaluation](TRAINING_AND_EVALUATION.md). Both take the same
`--dreamplace_dir`, the DREAMPlace install directory that contains
`dreamplace/Placer.py`.

## Timing-driven baseline

If reproducing a timing-driven DREAMPlace baseline, use the upstream branch
and version reported by the experiment, and evaluate its output through the
same ChiPBench/OpenROAD flow as every other method. Do not mix timing labels
from different OpenROAD builds in one comparison.
