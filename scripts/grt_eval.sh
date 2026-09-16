#!/bin/bash
# Evaluate placement DEFs through ChiPBench post-GRT flow.
#
# Runs either natively or inside the ChiPBench Docker container. Processes up
# to MAX_PARALLEL DEFs concurrently. For a native installation, source
# scripts/server/chipbench-env.sh first or export CHIPBENCH_FLOW_DIR and
# OPENROAD_EXE.
#
# Usage (inside Docker):
#   bash grt_eval.sh <circuit> <def_dir> <output_dir> [max_parallel]
#
# Example:
#   docker exec <container> bash /scripts/grt_eval.sh bp_fe /data/defs /data/grt_jsons 8

set -euo pipefail

CIRCUIT=${1:-}
DEF_DIR=${2:-}
OUTPUT_DIR=${3:-}
REQUESTED_MAX_PARALLEL=${4:-8}
STAGE_TIMEOUT=${STAGE_TIMEOUT:-7200}
GRT_TIMEOUT=${GRT_TIMEOUT:-$STAGE_TIMEOUT}
STOP_AFTER_LABELS=${STOP_AFTER_LABELS:-0}
PPAPLACE_PRESERVE_INPUT=${PPAPLACE_PRESERVE_INPUT:-0}
PPAPLACE_FLOW_PREFIX=${PPAPLACE_FLOW_PREFIX:-eval}
PPAPLACE_SCRIPTS_DIR=$(cd "$(dirname "$0")" && pwd)

if [[ "$PPAPLACE_PRESERVE_INPUT" != 0 && "$PPAPLACE_PRESERVE_INPUT" != 1 ]]; then
    echo "PPAPLACE_PRESERVE_INPUT must be 0 (legacy) or 1 (preserved candidate handoff)." >&2
    exit 2
fi
if ! [[ "$PPAPLACE_FLOW_PREFIX" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "PPAPLACE_FLOW_PREFIX must contain only letters, digits, underscores, or hyphens." >&2
    exit 2
fi

if [ -z "$CIRCUIT" ] || [ -z "$DEF_DIR" ] || [ -z "$OUTPUT_DIR" ]; then
    echo "Usage: grt_eval.sh <circuit> <def_dir> <output_dir> [max_parallel]"
    exit 1
fi
if ! [[ "$STOP_AFTER_LABELS" =~ ^[0-9]+$ ]]; then
    echo "STOP_AFTER_LABELS must be a nonnegative integer." >&2
    exit 2
fi

# OpenROAD memory scales strongly with netlist size.  The 64 GiB reproduction
# server also runs the independent fidelity sweep, so cap concurrent GRT
# workers by circuit to avoid swap exhaustion/OOM on the largest designs.
# The caller's value remains an upper bound, allowing a more conservative
# launch without changing this script.
case "$CIRCUIT" in
    isa_npu|bp_multi)
        MEMORY_SAFE_PARALLEL=1
        DEFAULT_WORKER_MEMORY_MIB=8192
        ;;
    black_parrot)
        MEMORY_SAFE_PARALLEL=2
        DEFAULT_WORKER_MEMORY_MIB=8192
        ;;
    swerv_wrapper43|vga_lcd|swerv_wrapper|ariane133|ariane136)
        MEMORY_SAFE_PARALLEL=2
        DEFAULT_WORKER_MEMORY_MIB=5120
        ;;
    mor1kx|bp_be)
        MEMORY_SAFE_PARALLEL=4
        DEFAULT_WORKER_MEMORY_MIB=3584
        ;;
    bp_fe|bp_be12|or1200|ethernet|dft68)
        MEMORY_SAFE_PARALLEL=16
        DEFAULT_WORKER_MEMORY_MIB=2048
        ;;
    *)
        MEMORY_SAFE_PARALLEL=8
        DEFAULT_WORKER_MEMORY_MIB=3072
        ;;
esac
MAX_PARALLEL=$REQUESTED_MAX_PARALLEL
if (( MAX_PARALLEL > MEMORY_SAFE_PARALLEL )); then
    MAX_PARALLEL=$MEMORY_SAFE_PARALLEL
fi

# Other research jobs share the server. Limit a new batch from the currently
# available memory as well as from the per-circuit hard cap. This check only
# chooses how many independent configurations start; it does not change an
# OpenROAD command or any generated label.
MEMORY_RESERVE_MIB=${PPAPLACE_MEMORY_RESERVE_MIB:-8192}
WORKER_MEMORY_MIB=${PPAPLACE_GRT_WORKER_MIB:-$DEFAULT_WORKER_MEMORY_MIB}
MEMORY_POLL_SECONDS=${PPAPLACE_MEMORY_POLL_SECONDS:-60}
if ! [[ "$MEMORY_RESERVE_MIB" =~ ^[0-9]+$ ]] || \
   ! [[ "$WORKER_MEMORY_MIB" =~ ^[1-9][0-9]*$ ]] || \
   ! [[ "$MEMORY_POLL_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
    echo "PPAPLACE_MEMORY_RESERVE_MIB must be nonnegative; PPAPLACE_GRT_WORKER_MIB and PPAPLACE_MEMORY_POLL_SECONDS must be positive integers." >&2
    exit 2
fi
MINIMUM_REQUIRED_MEMORY_MIB=$((MEMORY_RESERVE_MIB + WORKER_MEMORY_MIB))
while true; do
    AVAILABLE_MEMORY_MIB=$(awk \
        '/^MemAvailable:/ { print int($2 / 1024); exit }' /proc/meminfo)
    if [[ -z "$AVAILABLE_MEMORY_MIB" ]]; then
        echo "Cannot read MemAvailable from /proc/meminfo." >&2
        exit 2
    fi
    if (( AVAILABLE_MEMORY_MIB >= MINIMUM_REQUIRED_MEMORY_MIB )); then
        break
    fi
    echo "Waiting for post-GRT memory: circuit=$CIRCUIT available_mib=$AVAILABLE_MEMORY_MIB required_mib=$MINIMUM_REQUIRED_MEMORY_MIB reserve_mib=$MEMORY_RESERVE_MIB worker_mib=$WORKER_MEMORY_MIB"
    sleep "$MEMORY_POLL_SECONDS"
done
MEMORY_LIMITED_PARALLEL=$(((
    AVAILABLE_MEMORY_MIB - MEMORY_RESERVE_MIB) / WORKER_MEMORY_MIB))
if (( MAX_PARALLEL > MEMORY_LIMITED_PARALLEL )); then
    MAX_PARALLEL=$MEMORY_LIMITED_PARALLEL
fi
echo "Post-GRT concurrency: requested=$REQUESTED_MAX_PARALLEL effective=$MAX_PARALLEL circuit=$CIRCUIT hard_cap=$MEMORY_SAFE_PARALLEL available_mib=$AVAILABLE_MEMORY_MIB reserve_mib=$MEMORY_RESERVE_MIB worker_mib=$WORKER_MEMORY_MIB"

CHIPBENCH_DIR=${CHIPBENCH_FLOW_DIR:-${CHIPBENCH_ROOT:-/ChiPBench}/flow}

# Workers change into the flow directory. Resolve caller-relative paths before
# constructing configs, logs, and scratch paths so that this does not retarget
# inputs or outputs when the caller uses the documented relative directories.
CHIPBENCH_DIR=$(cd "$CHIPBENCH_DIR" && pwd)
DEF_DIR=$(cd "$DEF_DIR" && pwd)
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR=$(cd "$OUTPUT_DIR" && pwd)

# Map circuit names to ChiPBench design config paths
get_design_config() {
    local design_key
    case "$1" in
        bp_fe) design_key=bp_fe_top ;;
        bp_be) design_key=bp_be_top ;;
        bp_multi) design_key=bp_multi_top ;;
        *) design_key=$1 ;;
    esac
    echo "$CHIPBENCH_DIR/designs/nangate45/$design_key/config.mk"
}

CONFIG=$(get_design_config "$CIRCUIT")
if [ ! -f "$CONFIG" ]; then
    echo "Design config not found: $CONFIG"
    exit 1
fi
DESIGN_NICKNAME=$(sed -n \
    's/^export[[:space:]]\+DESIGN_NICKNAME[[:space:]]*=[[:space:]]*//p' \
    "$CONFIG" | head -n 1)
if [ -z "$DESIGN_NICKNAME" ]; then
    DESIGN_NICKNAME=$(basename "$(dirname "$CONFIG")")
fi

if [ ! -x "${OPENROAD_EXE:-}" ]; then
    echo "OPENROAD_EXE is not executable: ${OPENROAD_EXE:-<unset>}" >&2
    echo "Source scripts/server/chipbench-env.sh (native) or /ChiPBench/env.sh (Docker)." >&2
    exit 1
fi

eval_one_def() {
    local DEF_PATH=$1
    local BASENAME
    BASENAME=$(basename "$DEF_PATH" .def)
    local EVAL_NAME="${PPAPLACE_FLOW_PREFIX}_${BASENAME}"
    local JSON_OUT="$OUTPUT_DIR/${BASENAME}_grt.json"
    local RUN_LOG="$OUTPUT_DIR/logs/${BASENAME}.log"
    local RESULT_PATH="$CHIPBENCH_DIR/results/nangate45/$DESIGN_NICKNAME/$EVAL_NAME"
    local FLOW_LOG_PATH="$CHIPBENCH_DIR/logs/nangate45/$DESIGN_NICKNAME/$EVAL_NAME"
    local REPORT_PATH="$CHIPBENCH_DIR/reports/nangate45/$DESIGN_NICKNAME/$EVAL_NAME"
    local OBJECT_PATH="$CHIPBENCH_DIR/objects/nangate45/$DESIGN_NICKNAME/$EVAL_NAME"
    local JSON_TEMP="$OUTPUT_DIR/.${BASENAME}_grt.json.tmp"

    if [ -f "$JSON_OUT" ]; then
        return 0
    fi
    # Large batches tolerate individual flow failures, but once the requested
    # number of atomically published labels exists there is no value in
    # launching the remaining queued candidates. Concurrent workers that were
    # already in flight may publish a small excess; select_training_data.py
    # deterministically retains exactly the target and moves those extras.
    if (( STOP_AFTER_LABELS > 0 )); then
        local PUBLISHED_LABELS
        PUBLISHED_LABELS=$(find "$OUTPUT_DIR" -maxdepth 1 -type f \
            -name 'cfg_*_final_grt.json' -printf '.' | wc -c)
        if (( PUBLISHED_LABELS >= STOP_AFTER_LABELS )); then
            return 0
        fi
    fi

    # A host reboot cannot run the previous worker's EXIT trap. Start an
    # unsealed retry from clean flow scratch, and publish its JSON atomically
    # so a second reboot cannot leave a truncated file that looks complete.
    rm -rf -- "$RESULT_PATH" "$FLOW_LOG_PATH" "$REPORT_PATH" "$OBJECT_PATH"
    rm -f -- "$JSON_TEMP"

    # Preprocess DEF: strip backslash-escaped names if needed
    local CLEAN_DEF
    CLEAN_DEF=$(mktemp "${TMPDIR:-/tmp}/ppaplace_${BASENAME}.XXXXXX.def")
    # Expand and shell-quote paths while the function locals are in scope.
    # Each xargs invocation is a dedicated bash process. EXIT therefore
    # cleans failed and successful variants without firing between stages.
    local cleanup_command
    if [ "${KEEP_FLOW_ARTIFACTS:-0}" != 1 ]; then
        printf -v cleanup_command 'rm -f -- %q %q; rm -rf -- %q %q %q %q' \
            "$CLEAN_DEF" "$JSON_TEMP" "$RESULT_PATH" "$FLOW_LOG_PATH" \
            "$REPORT_PATH" "$OBJECT_PATH"
    else
        printf -v cleanup_command 'rm -f -- %q %q' "$CLEAN_DEF" "$JSON_TEMP"
    fi
    trap "$cleanup_command" EXIT
    if [[ "$PPAPLACE_PRESERVE_INPUT" == 1 ]]; then
        cp "$DEF_PATH" "$CLEAN_DEF"
    else
        sed 's/\\//g' "$DEF_PATH" > "$CLEAN_DEF"
        # Historical compatibility path; new comparisons should explicitly
        # preserve candidate constraints and fixed macro locations.
        sed -i '/^BLOCKAGES/,/^END BLOCKAGES/d' "$CLEAN_DEF"
    fi

    # Run flow stages: def2db -> place-global -> CTS -> GRT
    cd "$CHIPBENCH_DIR"

    mkdir -p "$(dirname "$RUN_LOG")"
    : > "$RUN_LOG"

    # Let GNU timeout own a separate process group.  In foreground mode it
    # only signals make, allowing OpenROAD grandchildren to survive a stage
    # timeout as orphaned CPU consumers.
    timeout --kill-after=60s "$STAGE_TIMEOUT" make \
         NUM_CORES="${NUM_CORES:-8}" DESIGN_CONFIG="$CONFIG" \
         FLOW_VARIANT="$EVAL_NAME" \
         TARGET_DEF_PATH="$CLEAN_DEF" \
         TARGET_DB_PATH=3_3_place_gp.odb \
         def2db >>"$RUN_LOG" 2>&1 || return 1

    if [[ "$PPAPLACE_PRESERVE_INPUT" == 1 ]]; then
        PPAPLACE_CHECK_ODB="$RESULT_PATH/3_3_place_gp.odb" \
            timeout --kill-after=60s "$STAGE_TIMEOUT" "$OPENROAD_EXE" -exit -no_init \
                "$PPAPLACE_SCRIPTS_DIR/validate_fixed_macros.tcl" >>"$RUN_LOG" 2>&1 || return 1
    else
        timeout --kill-after=60s "$STAGE_TIMEOUT" make \
         NUM_CORES="${NUM_CORES:-8}" DESIGN_CONFIG="$CONFIG" \
         FLOW_VARIANT="$EVAL_NAME" \
         macro-pre_macro_GPFlow >>"$RUN_LOG" 2>&1 || return 1
    fi

    timeout --kill-after=60s "$STAGE_TIMEOUT" make \
         NUM_CORES="${NUM_CORES:-8}" DESIGN_CONFIG="$CONFIG" \
         FLOW_VARIANT="$EVAL_NAME" \
         do-place-global >>"$RUN_LOG" 2>&1 || return 1

    timeout --kill-after=60s "$STAGE_TIMEOUT" make \
         NUM_CORES="${NUM_CORES:-8}" DESIGN_CONFIG="$CONFIG" \
         FLOW_VARIANT="$EVAL_NAME" \
         do-cts >>"$RUN_LOG" 2>&1 || return 1

    timeout --kill-after=60s "$GRT_TIMEOUT" make \
         NUM_CORES="${NUM_CORES:-8}" DESIGN_CONFIG="$CONFIG" \
         FLOW_VARIANT="$EVAL_NAME" \
         do-grt >>"$RUN_LOG" 2>&1 || return 1

    # Extract GRT metrics JSON
    local GRT_JSON="$CHIPBENCH_DIR/logs/nangate45/$DESIGN_NICKNAME/$EVAL_NAME/5_1_grt.json"
    if [ -f "$GRT_JSON" ]; then
        python3 "$PPAPLACE_SCRIPTS_DIR/check_grt_output.py" "$GRT_JSON" \
            --result-dir "$RESULT_PATH" >>"$RUN_LOG" 2>&1 || return 1
        cp "$GRT_JSON" "$JSON_TEMP"
        test -s "$JSON_TEMP"
        mv "$JSON_TEMP" "$JSON_OUT"
    else
        echo "Missing expected GRT metrics: $GRT_JSON" >>"$RUN_LOG"
        return 1
    fi

}

export -f eval_one_def
export OUTPUT_DIR CHIPBENCH_DIR CONFIG CIRCUIT DESIGN_NICKNAME STAGE_TIMEOUT GRT_TIMEOUT
export STOP_AFTER_LABELS
export PPAPLACE_PRESERVE_INPUT PPAPLACE_SCRIPTS_DIR PPAPLACE_FLOW_PREFIX

# Process all DEFs in deterministic configuration order.  The stop-after
# boundary can leave up to MAX_PARALLEL candidates in flight, so filesystem
# traversal order must not decide which configurations are attempted first.
set +e
find "$DEF_DIR" -maxdepth 1 -name "*.def" -type f -print0 | \
    sort -z | \
    xargs -0 -r -P "$MAX_PARALLEL" -I {} bash -c 'eval_one_def "$@"' _ {}
STATUS=$?
set -e

N_DONE=$(find "$OUTPUT_DIR" -maxdepth 1 -type f -name '*.json' -printf '.' | wc -c)
echo "Done: $N_DONE GRT JSONs in $OUTPUT_DIR"
exit "$STATUS"
