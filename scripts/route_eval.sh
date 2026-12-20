#!/bin/bash
# Run one design through the complete ChiPBench flow and collect the
# post-detailed-routing metrics.
#
#   route_eval.sh baseline <circuit> <name> <output_dir>
#       ChiPBench's default flow from synthesis with Hier-RTLMP macro
#       placement. This is the reference that results are normalized by.
#   route_eval.sh global <circuit> <name> <output_dir> <placement.def>
#       Keep the complete placement of the DEF (macros and standard cells).
#   route_eval.sh macro <circuit> <name> <output_dir> <placement.def>
#       Keep the macros of the DEF; the flow places the standard cells.
#
# Environment:
#   CHIPBENCH_ROOT   ChiPBench checkout (required)
#   OPENROAD_EXE, YOSYS_EXE, KLAYOUT_CMD   as in docs/SETUP_CHIPBENCH.md
#   PYTHON           interpreter with ChiPBench's requirements (default python3)
#   NUM_CORES        threads per run (default 8)
#   FLOW_TIMEOUT     seconds for the whole flow (default 172800)
#   KEEP_FLOW_ARTIFACTS=1   keep ChiPBench's bulky results and objects
#
# <output_dir> receives metrics.json, flow.log, logs/ and reports/. Compare
# only runs made with the same tools, constraints and settings.

set -uo pipefail

KIND=${1:-}; CIRCUIT=${2:-}; NAME=${3:-}; OUT=${4:-}; DEF=${5:-}
case "$KIND" in
    baseline) [ -n "$OUT" ] ;;
    global|macro) [ -n "$DEF" ] ;;
    *) false ;;
esac || {
    echo "Usage: route_eval.sh baseline|global|macro <circuit> <name> <output_dir> [placement.def]" >&2
    exit 2
}
if ! [[ "$NAME" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "<name> must contain only letters, digits, underscores, or hyphens." >&2
    exit 2
fi
: "${CHIPBENCH_ROOT:?export CHIPBENCH_ROOT (see docs/SETUP_CHIPBENCH.md)}"
CHIPBENCH_ROOT=$(cd "$CHIPBENCH_ROOT" && pwd)
PYTHON=${PYTHON:-python3}
export NUM_CORES=${NUM_CORES:-8}
FLOW_TIMEOUT=${FLOW_TIMEOUT:-172800}

# Design directories: bp_fe, bp_be and bp_multi are named <circuit>_top.
KEY=$CIRCUIT
[ -f "$CHIPBENCH_ROOT/flow/designs/nangate45/$KEY/config.mk" ] || KEY=${CIRCUIT}_top
CONFIG=$CHIPBENCH_ROOT/flow/designs/nangate45/$KEY/config.mk
[ -f "$CONFIG" ] || { echo "No design config for $CIRCUIT under $CHIPBENCH_ROOT/flow/designs/nangate45" >&2; exit 2; }
# Flow products are stored under the design nickname (black_parrot uses bp).
NICKNAME=$(sed -n 's/^export[[:space:]]\+DESIGN_NICKNAME[[:space:]]*=[[:space:]]*//p' "$CONFIG" | head -n 1)
[ -n "$NICKNAME" ] || NICKNAME=$KEY

mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
if [ -s "$OUT/metrics.json" ]; then
    echo "$OUT/metrics.json exists; choose a new output directory" >&2
    exit 2
fi
if [ "$KIND" != baseline ]; then
    cp "$DEF" "$OUT/$NAME.def" || exit 2
fi

echo "start $KIND $CIRCUIT $NAME cores=$NUM_CORES $(date)"
started=$(date +%s)
cd "$CHIPBENCH_ROOT"
for product in results logs reports objects; do
    rm -rf "flow/$product/nangate45/$NICKNAME/$NAME"
done
if [ "$KIND" = baseline ]; then
    (cd flow && timeout --kill-after=60s "$FLOW_TIMEOUT" \
        make DESIGN_CONFIG="$CONFIG" FLOW_VARIANT="$NAME") > "$OUT/flow.log" 2>&1
    flow_status=$?
else
    rm -rf "benchmarking_result/$NAME"
    timeout --kill-after=60s "$FLOW_TIMEOUT" "$PYTHON" benchmarking/benchmarking.py \
        --mode="$KIND" --config_setting="flow/designs/nangate45/$KEY/config.mk" \
        --def_path="$OUT/$NAME.def" --evaluate_name="$NAME" > "$OUT/flow.log" 2>&1
    flow_status=$?
fi

LOGS=flow/logs/nangate45/$NICKNAME/$NAME
"$PYTHON" - "$LOGS" "$OUT/metrics.json" <<'PY'
import json
import sys
sys.path.insert(0, 'benchmarking')
from getMetric import get_metrics_single
try:
    metrics = get_metrics_single(sys.argv[1])
except Exception as error:
    print('NO_METRICS', repr(error))
    sys.exit(1)
with open(sys.argv[2], 'w') as stream:
    json.dump(metrics, stream, indent=1)
print('METRICS', json.dumps(metrics))
PY
metrics_status=$?

mkdir -p "$OUT/logs" "$OUT/reports"
cp -r "$LOGS"/. "$OUT/logs/" 2>/dev/null
cp -r "flow/reports/nangate45/$NICKNAME/$NAME"/. "$OUT/reports/" 2>/dev/null
cp "flow/results/nangate45/$NICKNAME/$NAME/6_final.def" "$OUT/" 2>/dev/null
echo "end $NAME flow_status=$flow_status metrics_status=$metrics_status seconds=$(( $(date +%s) - started )) $(date)"
if [ "$metrics_status" -ne 0 ]; then
    exit 1
fi
if [ "${KEEP_FLOW_ARTIFACTS:-0}" != 1 ]; then
    for product in results objects; do
        rm -rf "flow/$product/nangate45/$NICKNAME/$NAME"
    done
fi
