#!/bin/sh
set -eu
. "$HOME/bin/chipbench-env.sh"

echo "CHIPBENCH_ROOT=$CHIPBENCH_ROOT"
test -d "$CHIPBENCH_FLOW_DIR"
test -x "$OPENROAD_EXE"
test -x "$YOSYS_EXE"
test -x "$KLAYOUT_CMD"
test -x "$HOME/bin/dreamplace-chipbench"
test -x "$HOME/bin/ppaplace-generate"
test -x "$HOME/bin/ppaplace-grt"

"$OPENROAD_EXE" -version
"$YOSYS_EXE" -V
"$KLAYOUT_CMD" -zz -v
"$HOME/bin/dreamplace-chipbench" --help >/dev/null
"$HOME/bin/ppaplace-generate" --help >/dev/null
"${CONDA_EXE:-$HOME/miniconda3/bin/conda}" run -n "${DREAMPLACE_CONDA_ENV:-dreamplace}" python -c \
  'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'

echo "Native DREAMPlace/ChiPBench/OpenROAD toolchain: PASS"
