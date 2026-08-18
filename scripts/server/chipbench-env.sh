#!/bin/sh
# Source this file before invoking ChiPBench make targets.

export CHIPBENCH_ROOT="${CHIPBENCH_ROOT:-$HOME/opt/ChiPBench}"
export CHIPBENCH_FLOW_DIR="${CHIPBENCH_FLOW_DIR:-$CHIPBENCH_ROOT/flow}"
export CHIPBENCH_DATASET_ROOT="${CHIPBENCH_DATASET_ROOT:-$CHIPBENCH_ROOT/dataset/data}"
export OPENROAD_EXE="${OPENROAD_EXE:-$HOME/bin/openroad-chipbench}"
export YOSYS_EXE="${YOSYS_EXE:-$HOME/bin/yosys-chipbench}"
export KLAYOUT_CMD="${KLAYOUT_CMD:-$HOME/bin/klayout-chipbench}"
export PATH="$HOME/bin:$PATH"
