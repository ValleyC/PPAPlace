# DREAMPlace Setup

PPAPlace uses [DREAMPlace](https://github.com/limbo018/DREAMPlace) for analytical placement. This guide covers building DREAMPlace and preparing ChiPBench circuit benchmarks.

## Prerequisites

- Linux (Ubuntu 20.04+ recommended)
- CUDA 11.0+ with compatible GPU
- CMake 3.14+
- Python 3.8+
- Boost, Bison, Flex, zlib

## Build DREAMPlace

```bash
git clone --recursive https://github.com/limbo018/DREAMPlace.git
cd DREAMPlace

# Configure (adjust sm_XX for your GPU architecture)
mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=../install \
         -DCUDA_ARCH="80" \
         -DPYTHON_EXECUTABLE=$(which python3)

make -j$(nproc)
make install
cd ../install
```

### Common Build Fixes

**CUDA 12+ CUB namespace conflict:**
```cpp
// In any file with CUB errors, add before CUB includes:
#define CUB_NS_PREFIX namespace DREAMPlace {
#define CUB_NS_POSTFIX }
```

**Blackwell GPUs (sm_120):** Add `120` to the CUDA_ARCH list in CMakeLists.txt.

**NumPy 2.0 compatibility:** Replace `np.bytes_` with `np.bytes_` or `bytes` in Python files that raise deprecation errors.

## Prepare ChiPBench Benchmarks

Download [ChiPBench](https://github.com/TILOS-AI-Institute/ChiPBench) circuit data and copy LEF/DEF files into DREAMPlace's benchmark directory:

```bash
DREAMPLACE_DIR=/path/to/DREAMPlace/install
CHIPBENCH_DIR=/path/to/ChiPBench/dataset/data

for CIRCUIT in bp_fe bp_be12 isa_npu bp_multi or1200 swerv_wrapper43 \
               vga_lcd ethernet dft68 mor1kx \
               swerv_wrapper ariane133 black_parrot bp_be ariane136; do
    mkdir -p $DREAMPLACE_DIR/benchmarks/chipbench/$CIRCUIT/lef
    mkdir -p $DREAMPLACE_DIR/benchmarks/chipbench/$CIRCUIT/def

    cp $CHIPBENCH_DIR/$CIRCUIT/lef/*.lef \
       $DREAMPLACE_DIR/benchmarks/chipbench/$CIRCUIT/lef/

    cp $CHIPBENCH_DIR/$CIRCUIT/def/pre_place.def \
       $DREAMPLACE_DIR/benchmarks/chipbench/$CIRCUIT/def/

    # Copy macro_placed.def if it exists (used as reference placement)
    if [ -f "$CHIPBENCH_DIR/$CIRCUIT/def/macro_placed.def" ]; then
        cp $CHIPBENCH_DIR/$CIRCUIT/def/macro_placed.def \
           $DREAMPLACE_DIR/benchmarks/chipbench/$CIRCUIT/def/
    fi
done
```

## Verify Installation

```bash
cd $DREAMPLACE_DIR
python3 dreamplace/Placer.py benchmarks/chipbench/bp_fe/test_config.json
```

A successful run produces a `.gp.def` file in the configured result directory.

## DREAMPlace 4.0 (Timing-Driven)

DREAMPlace 4.0 adds pre-route STA net weighting via OpenTimer. To use it as a baseline:

```bash
git clone https://github.com/limbo018/DREAMPlace.git -b timing_driven
# Build as above, then run with timing-driven config:
python3 dreamplace/Placer.py config_with_timing.json
```

We run DREAMPlace 4.0 with its default net-weighting parameters and evaluate through the same ChiPBench post-route flow as all other methods.
