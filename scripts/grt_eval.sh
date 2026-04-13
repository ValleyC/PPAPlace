#!/bin/bash
# Evaluate placement DEFs through ChiPBench post-GRT flow.
#
# Runs inside the ChiPBench Docker container. Processes up to
# MAX_PARALLEL DEFs concurrently.
#
# Usage (inside Docker):
#   bash grt_eval.sh <circuit> <def_dir> <output_dir> [max_parallel]
#
# Example:
#   docker exec <container> bash /scripts/grt_eval.sh bp_fe /data/defs /data/grt_jsons 8

set -e

CIRCUIT=$1
DEF_DIR=$2
OUTPUT_DIR=$3
MAX_PARALLEL=${4:-8}

if [ -z "$CIRCUIT" ] || [ -z "$DEF_DIR" ] || [ -z "$OUTPUT_DIR" ]; then
    echo "Usage: grt_eval.sh <circuit> <def_dir> <output_dir> [max_parallel]"
    exit 1
fi

CHIPBENCH_DIR="/ChiPBench/flow"
DESIGN_DIR="$CHIPBENCH_DIR/designs/nangate45/$CIRCUIT"

mkdir -p "$OUTPUT_DIR"

# Map circuit names to ChiPBench design config paths
get_design_config() {
    echo "$CHIPBENCH_DIR/designs/nangate45/$1/config.mk"
}

CONFIG=$(get_design_config "$CIRCUIT")
if [ ! -f "$CONFIG" ]; then
    echo "Design config not found: $CONFIG"
    exit 1
fi

eval_one_def() {
    local DEF_PATH=$1
    local BASENAME=$(basename "$DEF_PATH" .def)
    local EVAL_NAME="eval_${BASENAME}"
    local JSON_OUT="$OUTPUT_DIR/${BASENAME}_grt.json"

    if [ -f "$JSON_OUT" ]; then
        return 0
    fi

    # Preprocess DEF: strip backslash-escaped names if needed
    local CLEAN_DEF="/tmp/${BASENAME}_clean.def"
    sed 's/\\//g' "$DEF_PATH" > "$CLEAN_DEF"

    # Remove BLOCKAGES section if present (causes issues with some circuits)
    sed -i '/^BLOCKAGES/,/^END BLOCKAGES/d' "$CLEAN_DEF"

    # Run flow stages: def2db -> place-global -> CTS -> GRT
    cd "$CHIPBENCH_DIR"

    make DESIGN_CONFIG="$CONFIG" \
         FLOW_VARIANT="$EVAL_NAME" \
         ADDITIONAL_DEF="$CLEAN_DEF" \
         do-def2db 2>/dev/null || return 1

    make DESIGN_CONFIG="$CONFIG" \
         FLOW_VARIANT="$EVAL_NAME" \
         do-place-global 2>/dev/null || return 1

    make DESIGN_CONFIG="$CONFIG" \
         FLOW_VARIANT="$EVAL_NAME" \
         do-cts 2>/dev/null || return 1

    make DESIGN_CONFIG="$CONFIG" \
         FLOW_VARIANT="$EVAL_NAME" \
         do-grt 2>/dev/null || return 1

    # Extract GRT metrics JSON
    local GRT_JSON="$CHIPBENCH_DIR/logs/nangate45/$CIRCUIT/$EVAL_NAME/5_1_grt.json"
    if [ -f "$GRT_JSON" ]; then
        cp "$GRT_JSON" "$JSON_OUT"
    fi

    # Cleanup
    rm -f "$CLEAN_DEF"
    rm -rf "$CHIPBENCH_DIR/results/nangate45/$CIRCUIT/$EVAL_NAME"
    rm -rf "$CHIPBENCH_DIR/logs/nangate45/$CIRCUIT/$EVAL_NAME"
}

export -f eval_one_def
export OUTPUT_DIR CHIPBENCH_DIR CONFIG CIRCUIT

# Process all DEFs in parallel
find "$DEF_DIR" -name "*.def" -type f | \
    xargs -P "$MAX_PARALLEL" -I {} bash -c 'eval_one_def "$@"' _ {}

N_DONE=$(ls "$OUTPUT_DIR"/*.json 2>/dev/null | wc -l)
echo "Done: $N_DONE GRT JSONs in $OUTPUT_DIR"
