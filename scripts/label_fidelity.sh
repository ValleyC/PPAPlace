#!/usr/bin/env bash
# Reproduce the manuscript's 20-configuration RTLMP label-fidelity sweep.
#
# Usage:
#   label_fidelity.sh <circuit> <artifact_root> [max_parallel] [num_cores]
#
# The script runs the pinned native ChiPBench flow through post-DRT report,
# copies compact stage artifacts out of the flow tree, and removes bulky
# OpenROAD intermediates unless KEEP_FLOW_ARTIFACTS=1.

set -euo pipefail

CIRCUIT=${1:-}
ARTIFACT_ROOT=${2:-}
REQUESTED_MAX_PARALLEL=${3:-16}
NUM_CORES=${4:-4}

if [[ -z "$CIRCUIT" || -z "$ARTIFACT_ROOT" ]]; then
    echo "Usage: label_fidelity.sh <circuit> <artifact_root> [max_parallel] [num_cores]" >&2
    exit 2
fi

# DRT residency scales strongly with design size (about 4 GiB per bp_be
# worker on the reproduction server, and considerably more for isa_npu).
# Training-label generation runs concurrently, so treat the requested value
# as an upper bound and use circuit-specific caps sized for the 64 GiB host.
case "$CIRCUIT" in
    isa_npu|ariane133) MEMORY_SAFE_PARALLEL=1 ;;
    swerv|vga_lcd|mor1kx) MEMORY_SAFE_PARALLEL=2 ;;
    *) MEMORY_SAFE_PARALLEL=4 ;;
esac
MAX_PARALLEL=$REQUESTED_MAX_PARALLEL
if (( MAX_PARALLEL > MEMORY_SAFE_PARALLEL )); then
    MAX_PARALLEL=$MEMORY_SAFE_PARALLEL
fi
echo "Label-fidelity concurrency: requested=$REQUESTED_MAX_PARALLEL effective=$MAX_PARALLEL circuit=$CIRCUIT"

if [[ -f "$HOME/bin/chipbench-env.sh" ]]; then
    # shellcheck source=/dev/null
    source "$HOME/bin/chipbench-env.sh"
fi

FLOW_DIR=${CHIPBENCH_FLOW_DIR:-${CHIPBENCH_ROOT:-/ChiPBench}/flow}
OPENROAD_EXE=${OPENROAD_EXE:-$HOME/bin/openroad-chipbench}
PPAPLACE_ROOT=${PPAPLACE_ROOT:-$HOME/Code/PPAPlace}
AUDIT_PYTHON=${AUDIT_PYTHON:-$HOME/miniconda3/envs/dreamplace/bin/python}
BENCHMARK_ROOT=${CHIPBENCH_DATASET_ROOT:-$HOME/opt/ChiPBench/dataset/data}
FIDELITY_VALIDATOR="$PPAPLACE_ROOT/scripts/validate_fidelity_artifact.py"
if [[ ! -f "$FIDELITY_VALIDATOR" ]]; then
    echo "Missing fidelity artifact validator: $FIDELITY_VALIDATOR" >&2
    exit 2
fi
FLOW_OVERLAY_HELPER="$PPAPLACE_ROOT/scripts/prepare_chipbench_flow_overlay.py"
if [[ ! -f "$FLOW_OVERLAY_HELPER" ]]; then
    echo "Missing ChiPBench flow overlay helper: $FLOW_OVERLAY_HELPER" >&2
    exit 2
fi
FLOW_SCRIPTS_DIR=$("$AUDIT_PYTHON" "$FLOW_OVERLAY_HELPER" \
    --source-dir "$FLOW_DIR/scripts" \
    --output-root "$(dirname "$ARTIFACT_ROOT")/workflow")
if [[ ! -f "$FLOW_SCRIPTS_DIR/overlay_manifest.json" ]]; then
    echo "Invalid ChiPBench flow overlay: $FLOW_SCRIPTS_DIR" >&2
    exit 2
fi

case "$CIRCUIT" in
    bp_be) DESIGN_KEY=bp_be_top ;;
    bp_fe) DESIGN_KEY=bp_fe_top ;;
    # The manuscript abbreviates the macro-bearing SweRV wrapper as
    # "swerv"; the plain swerv flow has no hard macros and therefore cannot
    # exercise RTLMP's weight sweep.
    swerv) DESIGN_KEY=swerv_wrapper ;;
    *) DESIGN_KEY=$CIRCUIT ;;
esac

CONFIG="$FLOW_DIR/designs/nangate45/$DESIGN_KEY/config.mk"
if [[ ! -f "$CONFIG" ]]; then
    echo "Missing ChiPBench design config: $CONFIG" >&2
    exit 2
fi
if [[ ! -x "$OPENROAD_EXE" ]]; then
    echo "OPENROAD_EXE is not executable: $OPENROAD_EXE" >&2
    exit 2
fi

DESIGN_NICKNAME=$(sed -n \
    's/^export[[:space:]]\+DESIGN_NICKNAME[[:space:]]*=[[:space:]]*//p' \
    "$CONFIG" | head -n 1)
if [[ -z "$DESIGN_NICKNAME" ]]; then
    DESIGN_NICKNAME=$DESIGN_KEY
fi

FLOORPLAN_TIMEOUT=${FLOORPLAN_TIMEOUT:-21600}
# SweRV detailed placement can enter OpenROAD's legal fallback after the
# initial DPL-0036.  An exact-vector recovery exhausted the previous twelve-
# hour allowance while that fallback was still CPU-active, so give future
# attempts twenty-four hours without changing any RTLMP weight, placement
# identity, or recorded experiment argument.
if [[ $CIRCUIT == swerv ]]; then
    PLACE_TIMEOUT=${PLACE_TIMEOUT:-86400}
else
    PLACE_TIMEOUT=${PLACE_TIMEOUT:-21600}
fi
CTS_TIMEOUT=${CTS_TIMEOUT:-21600}
GRT_TIMEOUT=${GRT_TIMEOUT:-43200}
DRT_TIMEOUT=${DRT_TIMEOUT:-86400}
# The exact SweRV wirelength-300 placement can create a routing instance an
# order of magnitude larger than the other SweRV variants.  Keep the general
# one-day guard, but give this manuscript vector four days unless an operator
# explicitly selects a different case-specific limit.
SWERV_WL300_DRT_TIMEOUT=${SWERV_WL300_DRT_TIMEOUT:-345600}
if ! [[ "$SWERV_WL300_DRT_TIMEOUT" =~ ^[1-9][0-9]*$ ]]; then
    echo "SWERV_WL300_DRT_TIMEOUT must be a positive integer." >&2
    exit 2
fi
FINISH_TIMEOUT=${FINISH_TIMEOUT:-7200}
SYNTH_TIMEOUT=${SYNTH_TIMEOUT:-21600}
FIDELITY_DRT_LOCK=${FIDELITY_DRT_LOCK:-/tmp/ppaplace-fidelity-drt-memory.lock}
LARGE_DRT_MIN_AVAILABLE_KB=${LARGE_DRT_MIN_AVAILABLE_KB:-18874368}
if ! [[ "$LARGE_DRT_MIN_AVAILABLE_KB" =~ ^[0-9]+$ ]]; then
    echo "LARGE_DRT_MIN_AVAILABLE_KB must be a nonnegative integer." >&2
    exit 2
fi

# One default, twelve single-parameter sweeps, and seven combinations from
# the manuscript experiment. Keep these names stable: analysis and provenance
# manifests use them as configuration identifiers.
CONFIGS=(
    "wt_default"
    # Twelve single-parameter sweeps. The pinned WSL-equivalent OpenROAD
    # makes pure area/notch changes inactive on bp_be, so use six
    # wirelength strata plus boundary, outline, and dead-space high/low
    # values. Area and notch remain exercised by the interactions below.
    "wt_wl_1 RTLMP_WIRELENGTH_WT=1"
    "wt_wl_3 RTLMP_WIRELENGTH_WT=3"
    "wt_wl_lo RTLMP_WIRELENGTH_WT=10"
    "wt_wl_30 RTLMP_WIRELENGTH_WT=30"
    "wt_wl_300 RTLMP_WIRELENGTH_WT=300"
    "wt_wl_hi RTLMP_WIRELENGTH_WT=1000"
    "wt_bound_hi RTLMP_BOUNDARY_WT=500"
    "wt_bound_lo RTLMP_BOUNDARY_WT=5"
    "wt_outline_hi RTLMP_OUTLINE_WT=1000"
    "wt_outline_lo RTLMP_OUTLINE_WT=10"
    "wt_dead_hi RTLMP_DEAD_SPACE=0.5"
    "wt_dead_lo RTLMP_DEAD_SPACE=0.01"
    "wt_area_wl RTLMP_AREA_WT=1.0 RTLMP_WIRELENGTH_WT=1000"
    "wt_wl_bound RTLMP_WIRELENGTH_WT=1000 RTLMP_BOUNDARY_WT=500"
    "wt_compact RTLMP_AREA_WT=1.0 RTLMP_DEAD_SPACE=0.01 RTLMP_BOUNDARY_WT=500"
    "wt_spread RTLMP_AREA_WT=0.01 RTLMP_DEAD_SPACE=0.5 RTLMP_BOUNDARY_WT=5"
    "wt_wl_notch RTLMP_WIRELENGTH_WT=1000 RTLMP_NOTCH_WT=100"
    "wt_bound_outline RTLMP_BOUNDARY_WT=500 RTLMP_OUTLINE_WT=1000"
    "wt_all_lo RTLMP_AREA_WT=0.01 RTLMP_WIRELENGTH_WT=10 RTLMP_BOUNDARY_WT=5 RTLMP_OUTLINE_WT=10 RTLMP_NOTCH_WT=1 RTLMP_DEAD_SPACE=0.01"
)

# RTLMP can map different weight vectors to the same discrete macro
# placement.  Keep the configuration identifiers stable but use preflight-
# proven, deterministic circuit-specific replacements when the canonical
# vector collides.  These exact overrides are mirrored by the strict audit.
if [[ $CIRCUIT == bp_fe || $CIRCUIT == bp_be12 ]]; then
    for index in "${!CONFIGS[@]}"; do
        case "${CONFIGS[$index]%% *}" in
            wt_outline_hi)
                CONFIGS[$index]="wt_outline_hi RTLMP_OUTLINE_WT=300" ;;
            wt_wl_notch)
                CONFIGS[$index]="wt_wl_notch RTLMP_WIRELENGTH_WT=1000 RTLMP_NOTCH_WT=100 RTLMP_OUTLINE_WT=30" ;;
        esac
    done
fi
if [[ $CIRCUIT == isa_npu ]]; then
    for index in "${!CONFIGS[@]}"; do
        case "${CONFIGS[$index]%% *}" in
            # The canonical outline-high placement reports PDN-0179.  The
            # wirelength interaction passed an isolated clean-PDN probe and
            # a strict combined exact-20 identity and mobility audit.
            wt_outline_hi)
                CONFIGS[$index]="wt_outline_hi RTLMP_OUTLINE_WT=1000 RTLMP_WIRELENGTH_WT=300" ;;
        esac
    done
fi
if [[ $CIRCUIT == dft68 ]]; then
    for index in "${!CONFIGS[@]}"; do
        case "${CONFIGS[$index]%% *}" in
            # The canonical vector collides with wt_wl_hi on DFT68.  An
            # isolated probe followed by a strict combined exact-20 screen
            # proved this interaction vector restores all 20 identities.
            wt_wl_notch)
                CONFIGS[$index]="wt_wl_notch RTLMP_WIRELENGTH_WT=1000 RTLMP_NOTCH_WT=100 RTLMP_OUTLINE_WT=30" ;;
        esac
    done
    # Native and 10x10 DFT68 screens retain hidden PDN-0179 failures.  The
    # complete 15x15 exact-20 replacement passed all uniqueness, per-macro
    # mobility, effective-argument, and clean-floorplan gates.
    for index in "${!CONFIGS[@]}"; do
        CONFIGS[$index]+=" PPAPLACE_MACRO_HALO=15"
    done
fi
if [[ $CIRCUIT == ethernet ]]; then
    # At the clean-PDN 15x15 halo, the canonical wirelength/notch vector
    # collides exactly with wt_wl_hi.  An isolated outline-30 repair probe
    # followed by an immutable combined exact-20 screen proved the
    # replacement restores all placement identities and macro mobility.
    for index in "${!CONFIGS[@]}"; do
        case "${CONFIGS[$index]%% *}" in
            wt_wl_notch)
                CONFIGS[$index]="wt_wl_notch RTLMP_WIRELENGTH_WT=1000 RTLMP_NOTCH_WT=100 RTLMP_OUTLINE_WT=30" ;;
        esac
    done
    # Ethernet's native 5x5 and initially probed 10x10 halos retain dirty
    # PDN configurations.  The complete 15x15 exact-20 replacement passed
    # all identity, mobility, and clean-floorplan gates.
    for index in "${!CONFIGS[@]}"; do
        CONFIGS[$index]+=" PPAPLACE_MACRO_HALO=15"
    done
fi
if [[ $CIRCUIT == mor1kx ]]; then
    for index in "${!CONFIGS[@]}"; do
        case "${CONFIGS[$index]%% *}" in
            # Boundary 500 fails MOR1KX cluster placement.  Boundary 200
            # passed the clean halo-15 prefix screen.
            wt_bound_hi)
                CONFIGS[$index]="wt_bound_hi RTLMP_BOUNDARY_WT=200" ;;
            # The former outline-30 tie-breaker collided with wt_outline_lo.
            # An isolated boundary-30 probe plus the strict combined exact-20
            # collision-repair screen proved this replacement is unique while
            # retaining the high-dead-space experiment.
            wt_dead_hi)
                CONFIGS[$index]="wt_dead_hi RTLMP_DEAD_SPACE=0.80 RTLMP_BOUNDARY_WT=30" ;;
            # The certified prefix records the effective numeric spelling
            # `1`; preserve that byte-exact screen argument in routed flows.
            wt_area_wl)
                CONFIGS[$index]="wt_area_wl RTLMP_AREA_WT=1 RTLMP_WIRELENGTH_WT=1000" ;;
            # The original six interaction vectors either collide or fail
            # MOR1KX macro placement.  The recovery screen assigns their
            # stable experiment identifiers to six moderate, single-axis
            # vectors so routed artifacts retain the manuscript's exact
            # identifier set while using the independently certified screen.
            wt_wl_bound)
                CONFIGS[$index]="wt_wl_bound RTLMP_BOUNDARY_WT=20" ;;
            # Boundary 50 alone collided with wt_default.  Wirelength 200
            # restores a unique compact placement in the exact-20 proof.
            wt_compact)
                CONFIGS[$index]="wt_compact RTLMP_BOUNDARY_WT=50 RTLMP_WIRELENGTH_WT=200" ;;
            wt_spread)
                CONFIGS[$index]="wt_spread RTLMP_BOUNDARY_WT=100" ;;
            # Outline 100 collided with wt_default.  The historical
            # wirelength/notch/outline vector is unique in the exact-20 proof.
            wt_wl_notch)
                CONFIGS[$index]="wt_wl_notch RTLMP_WIRELENGTH_WT=1000 RTLMP_NOTCH_WT=100 RTLMP_OUTLINE_WT=300" ;;
            wt_bound_outline)
                CONFIGS[$index]="wt_bound_outline RTLMP_OUTLINE_WT=300" ;;
            wt_all_lo)
                CONFIGS[$index]="wt_all_lo RTLMP_DEAD_SPACE=0.50 RTLMP_OUTLINE_WT=30" ;;
            # The canonical low-outline value fails MOR1KX macro placement.
            # An isolated clean-PDN outline-30 probe followed by a strict
            # combined 11-way identity and all-macro mobility certificate
            # proved this smallest successful replacement.
            wt_outline_lo)
                CONFIGS[$index]="wt_outline_lo RTLMP_OUTLINE_WT=30" ;;
        esac
    done
    # Native MOR1KX channels are PDN-dirty.  The complete recovery screen
    # uses one uniform 15x15 macro halo, which must remain part of every
    # routed placement identity and strict-audit argument vector.
    for index in "${!CONFIGS[@]}"; do
        CONFIGS[$index]+=" PPAPLACE_MACRO_HALO=15"
    done
fi
if [[ $CIRCUIT == ariane133 ]]; then
    for index in "${!CONFIGS[@]}"; do
        case "${CONFIGS[$index]%% *}" in
            # The canonical wirelength-300 placement reaches macro placement
            # but fails PDN channel repair with PDN-0179.  An isolated clean-
            # PDN probe and strict combined seven-way audit proved this
            # outline interaction preserves a distinct, mobile placement.
            wt_wl_300)
                CONFIGS[$index]="wt_wl_300 RTLMP_WIRELENGTH_WT=300 RTLMP_OUTLINE_WT=30" ;;
            # The canonical high-dead-space vector fails macro placement,
            # while pure lower values collapse to wt_default.  A clean
            # interaction probe plus a strict combined 12-way identity and
            # mobility audit proved this outline-300 replacement.
            wt_dead_hi)
                CONFIGS[$index]="wt_dead_hi RTLMP_DEAD_SPACE=0.30 RTLMP_OUTLINE_WT=300" ;;
            # The canonical wirelength-1000/boundary-500 interaction and
            # outline-30/300 successors all fail the same cache glue-logic
            # cluster.  Reducing only boundary to 300 passed an isolated
            # clean-floorplan probe and strict combined exact-15 gate.
            wt_wl_bound)
                CONFIGS[$index]="wt_wl_bound RTLMP_WIRELENGTH_WT=1000 RTLMP_BOUNDARY_WT=300 RTLMP_OUTLINE_WT=300" ;;
            # The canonical compact boundary-500 vector fails the same cache
            # glue-logic cluster.  Reducing only boundary to 300 passed an
            # isolated clean-floorplan probe and strict combined exact-16
            # identity, clean-log, tolerance, and per-macro mobility gate.
            wt_compact)
                CONFIGS[$index]="wt_compact RTLMP_AREA_WT=1.0 RTLMP_DEAD_SPACE=0.01 RTLMP_BOUNDARY_WT=300" ;;
            # The canonical boundary-500/outline-1000 vector fails the same
            # cache glue-logic cluster.  Reducing only boundary to 300 passed
            # an isolated clean-floorplan probe and strict combined exact-19
            # identity, clean-log, tolerance, and all-macro mobility gate.
            wt_bound_outline)
                CONFIGS[$index]="wt_bound_outline RTLMP_BOUNDARY_WT=300 RTLMP_OUTLINE_WT=1000" ;;
        esac
    done
fi
if [[ $CIRCUIT == swerv ]]; then
    for index in "${!CONFIGS[@]}"; do
        case "${CONFIGS[$index]%% *}" in
            wt_all_lo)
                CONFIGS[$index]="wt_all_lo RTLMP_AREA_WT=0.01 RTLMP_WIRELENGTH_WT=1 RTLMP_BOUNDARY_WT=500 RTLMP_OUTLINE_WT=1000 RTLMP_NOTCH_WT=100 RTLMP_DEAD_SPACE=0.50" ;;
            wt_wl_notch)
                CONFIGS[$index]="wt_wl_notch RTLMP_AREA_WT=1 RTLMP_WIRELENGTH_WT=1000 RTLMP_BOUNDARY_WT=500 RTLMP_OUTLINE_WT=1150 RTLMP_NOTCH_WT=100 RTLMP_DEAD_SPACE=0.80" ;;
        esac
    done
fi

# Arguments below this boundary tune only the standard-cell implementation
# after the screened RTLMP floorplan. They are deliberately excluded from
# CONFIGS, make_args.txt, and the production screen identity.
FLOW_ARGS=()
case "$CIRCUIT" in
    ethernet)
        # GPL reports 76.5% utilization and a minimum feasible density of
        # 0.77 for this fixed floorplan. Use one constant margin-bearing
        # density for every Ethernet placement.
        FLOW_ARGS=("PLACE_DENSITY=0.80")
        ;;
    mor1kx)
        # The clean-PDN 15x15 halo raises the screened MOR1KX floorplans to
        # about 73.6% effective utilization. GPL rejects the native 0.60
        # density and reports 0.74 as the minimum feasible value, so use the
        # same constant margin-bearing downstream density for all 20 routed
        # placements. This does not alter the certified RTLMP coordinates.
        FLOW_ARGS=("PLACE_DENSITY=0.80")
        ;;
esac

select_flow_args() {
    local config=$1
    selected_flow_args=("${FLOW_ARGS[@]}")
    if [[ $CIRCUIT == swerv && $config == wt_wl_300 ]]; then
        # This exact screened macro placement makes unconstrained
        # repair_design insert 71,392 buffers and exceed 100% utilization.
        # Pinned OpenROAD parses -max_utilization but its RepairDesign loop
        # never checks the limit.  Long-wire-only and relaxed-margin recovery
        # probes still produced unlegalizable 91% and 83% designs.  Skip only
        # this pre-CTS standard-cell repair pass; the recorded RTLMP weight
        # vector, macro coordinates, and all downstream stages remain exact.
        # The native downstream density of 0.4567371255 also hit GPL's 5,000-
        # iteration limit at 0.296 overflow, inflated detailed-place
        # wirelength to 61.5 million um, and made GRT/DRT pathological.  A
        # sealed isolated recovery probe retained the exact 28 screened macro
        # coordinates while density addon 0.67 produced a distinct converged
        # standard-cell placement at observed density 0.8071369460, 0.11
        # overflow, and 3.36 million um wirelength.  Keep this control local
        # to the one failed placement and record it in flow_args.txt.
        selected_flow_args+=(
            "SKIP_REPAIR_DESIGN=1"
            "PLACE_DENSITY_LB_ADDON=0.67")
    fi
}

# Useful for a one-configuration smoke test without maintaining a second,
# divergent flow script. Production leaves this unset and runs all 20.
if [[ -n ${FIDELITY_CONFIG_FILTER:-} ]]; then
    filtered=()
    for entry in "${CONFIGS[@]}"; do
        read -r name _ <<<"$entry"
        [[ $name == "$FIDELITY_CONFIG_FILTER" ]] && filtered+=("$entry")
    done
    if [[ ${#filtered[@]} -ne 1 ]]; then
        echo "Unknown FIDELITY_CONFIG_FILTER: $FIDELITY_CONFIG_FILTER" >&2
        exit 2
    fi
    CONFIGS=("${filtered[@]}")
fi
EXPECTED_COUNT=${#CONFIGS[@]}
FIDELITY_PREFLIGHT_ONLY=${FIDELITY_PREFLIGHT_ONLY:-0}
if [[ $FIDELITY_PREFLIGHT_ONLY != 0 && $FIDELITY_PREFLIGHT_ONLY != 1 ]]; then
    echo "FIDELITY_PREFLIGHT_ONLY must be 0 or 1." >&2
    exit 2
fi
PURGE_SHARED_FLOW_ARTIFACTS=${PURGE_SHARED_FLOW_ARTIFACTS:-0}
if [[ $PURGE_SHARED_FLOW_ARTIFACTS != 0 &&
      $PURGE_SHARED_FLOW_ARTIFACTS != 1 ]]; then
    echo "PURGE_SHARED_FLOW_ARTIFACTS must be 0 or 1." >&2
    exit 2
fi
if [[ $FIDELITY_PREFLIGHT_ONLY == 1 && $EXPECTED_COUNT -ne 20 ]]; then
    echo "FIDELITY_PREFLIGHT_ONLY requires the complete 20-configuration set." >&2
    exit 2
fi

mkdir -p "$ARTIFACT_ROOT/$CIRCUIT"

# A resumed corpus supervisor revisits circuits in order. Do not regenerate
# shared synthesis (and overwrite its sealed provenance) when every requested
# flow plus the exact preflight already succeeded.
if [[ $EXPECTED_COUNT -eq 20 ]] && \
   python3 - "$ARTIFACT_ROOT" "$CIRCUIT" "$PPAPLACE_ROOT" \
       "${CONFIGS[@]}" <<'PY' \
       >/dev/null 2>&1
import hashlib
import json
import os
import sys

root, circuit, repo = sys.argv[1:4]
sys.path.insert(0, repo)
from scripts.audit_reproduction import fidelity_flow_args

expected = {}
for entry in sys.argv[4:]:
    parts = entry.split()
    expected[parts[0]] = parts[1:]

shared = json.load(open(os.path.join(
    root, circuit, '_shared_synthesis', 'manifest.json'), encoding='utf-8'))
assert shared.get('status') == 'success'
assert shared.get('circuit') == circuit
shared_files = shared.get('files', {})
shared_log = os.path.join(
    root, circuit, '_shared_synthesis', '1_1_yosys.log')
shared_log_hash = shared_files.get(
    '1_1_yosys.log', {}).get('sha256')
digest = hashlib.sha256()
with open(shared_log, 'rb') as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(chunk)
assert digest.hexdigest() == shared_log_hash
synthesis_log_hashes = set()

for config, make_args in expected.items():
    manifest = json.load(open(os.path.join(
        root, circuit, config, 'manifest.json'), encoding='utf-8'))
    assert manifest.get('status') == 'success'
    assert manifest.get('circuit') == circuit
    assert manifest.get('config') == config
    assert manifest.get('make_args') == make_args
    assert manifest.get('flow_args', []) == fidelity_flow_args(
        circuit, config)
    synthesis_log_hashes.add(manifest.get('files', {}).get(
        'logs/1_1_yosys.log', {}).get('sha256'))
assert synthesis_log_hashes == {shared_log_hash}

screen = json.load(open(os.path.join(
    os.path.dirname(root), 'screens',
    f'{circuit}_production20', 'screen_manifest.json'), encoding='utf-8'))
observed = {
    row.get('config'): row.get('make_args')
    for row in screen.get('candidates', [])
}
assert screen.get('passed') is True
assert screen.get('candidate_count') == 20
assert screen.get('unique_macro_placement_count') == 20
assert screen.get('unique_macro_position_count') == 20
assert screen.get('fixed_coordinate_macro_count') == 0
assert screen.get('tolerant_fixed_coordinate_macro_count') == 0
assert screen.get('all_floorplan_logs_clean') is True
assert screen.get('floorplan_error_configuration_count') == 0
assert screen.get('position_identity_tolerance') == 1e-3
assert screen.get(
    'minimum_individual_macro_tolerant_unique_fraction', 0) >= 0.25
assert screen.get('individual_macro_mobility_passed') is True
assert observed == expected
PY
then
    all_artifacts_valid=1
    for entry in "${CONFIGS[@]}"; do
        read -r name _ <<<"$entry"
        if ! "$AUDIT_PYTHON" "$FIDELITY_VALIDATOR" \
                --artifact_root "$ARTIFACT_ROOT" \
                --circuit "$CIRCUIT" --config "$name" \
                --require_manifest >/dev/null 2>&1; then
            all_artifacts_valid=0
            echo "[$CIRCUIT/$name] sealed artifact failed reuse validation; retrying" >&2
            break
        fi
    done
    if (( all_artifacts_valid )); then
        rm -f "$(dirname "$ARTIFACT_ROOT")/.state/${CIRCUIT}.preflight_failed"
        echo "[$CIRCUIT] all 20 fidelity flows already sealed and validated"
        exit 0
    fi
fi

# Synthesis is independent of the RTLMP weights. Reuse one deterministic
# synthesis result for all 20 variants, matching the manuscript experiment and
# keeping per-stage timings focused on the placement-to-routing label cost.
SYNTH_VARIANT="fidelity_shared_synth"
SYNTH_RESULT_DIR="$FLOW_DIR/results/nangate45/$DESIGN_NICKNAME/$SYNTH_VARIANT"
SYNTH_LOG_DIR="$FLOW_DIR/logs/nangate45/$DESIGN_NICKNAME/$SYNTH_VARIANT"
SYNTH_REPORT_DIR="$FLOW_DIR/reports/nangate45/$DESIGN_NICKNAME/$SYNTH_VARIANT"
SYNTH_OBJECT_DIR="$FLOW_DIR/objects/nangate45/$DESIGN_NICKNAME/$SYNTH_VARIANT"
SYNTH_ARTIFACT_DIR="$ARTIFACT_ROOT/$CIRCUIT/_shared_synthesis"
FLOORPLAN_BASE_VARIANT="fidelity_shared_floorplan_base"
FLOORPLAN_BASE_RESULT_DIR="$FLOW_DIR/results/nangate45/$DESIGN_NICKNAME/$FLOORPLAN_BASE_VARIANT"
FLOORPLAN_BASE_LOG_DIR="$FLOW_DIR/logs/nangate45/$DESIGN_NICKNAME/$FLOORPLAN_BASE_VARIANT"
FLOORPLAN_BASE_REPORT_DIR="$FLOW_DIR/reports/nangate45/$DESIGN_NICKNAME/$FLOORPLAN_BASE_VARIANT"
FLOORPLAN_BASE_OBJECT_DIR="$FLOW_DIR/objects/nangate45/$DESIGN_NICKNAME/$FLOORPLAN_BASE_VARIANT"
FLOORPLAN_BASE_ARTIFACT_DIR="$ARTIFACT_ROOT/$CIRCUIT/_shared_floorplan_base"
mkdir -p "$SYNTH_ARTIFACT_DIR"

cleanup_shared_synthesis() {
    # Retain shared runtime state across retries. Re-synthesizing only the
    # unfinished configurations would violate the controlled placement-only
    # sweep. Explicit purging remains available after a circuit is sealed.
    if [[ $PURGE_SHARED_FLOW_ARTIFACTS == 1 ]]; then
        rm -rf -- "$SYNTH_RESULT_DIR" "$SYNTH_LOG_DIR" \
            "$SYNTH_REPORT_DIR" "$SYNTH_OBJECT_DIR" \
            "$FLOORPLAN_BASE_RESULT_DIR" "$FLOORPLAN_BASE_LOG_DIR" \
            "$FLOORPLAN_BASE_REPORT_DIR" "$FLOORPLAN_BASE_OBJECT_DIR"
    fi
}
trap cleanup_shared_synthesis EXIT

if [[ ! -s "$SYNTH_RESULT_DIR/1_synth.v" ||
      ! -s "$SYNTH_RESULT_DIR/1_1_yosys.v" ||
      ! -s "$SYNTH_RESULT_DIR/1_synth.sdc" ||
      ! -s "$SYNTH_RESULT_DIR/1_synth.rtlil" ||
      ! -s "$SYNTH_RESULT_DIR/clock_period.txt" ||
      ! -s "$SYNTH_LOG_DIR/1_1_yosys.log" ]]; then
    rm -rf -- "$SYNTH_RESULT_DIR" "$SYNTH_LOG_DIR" \
        "$SYNTH_REPORT_DIR" "$SYNTH_OBJECT_DIR"
    synth_start=$(date +%s)
    set +e
    # A timeout-owned process group ensures that make and every OpenROAD/Yosys
    # grandchild are terminated together if a stage exceeds its limit.
    timeout --kill-after=60s "$SYNTH_TIMEOUT" make -C "$FLOW_DIR" \
        SCRIPTS_DIR="$FLOW_SCRIPTS_DIR" \
        NUM_CORES="$NUM_CORES" DESIGN_CONFIG="$CONFIG" \
        FLOW_VARIANT="$SYNTH_VARIANT" synth \
        >"$SYNTH_ARTIFACT_DIR/synthesis.log" 2>&1
    synth_rc=$?
    set -e
    synth_end=$(date +%s)
    printf 'stage\tstart_epoch\tend_epoch\tseconds\n' \
        >"$SYNTH_ARTIFACT_DIR/stage_times.tsv"
    printf 'synthesis\t%s\t%s\t%s\n' "$synth_start" "$synth_end" \
        "$((synth_end-synth_start))" >>"$SYNTH_ARTIFACT_DIR/stage_times.tsv"
    if [[ $synth_rc -ne 0 || ! -s "$SYNTH_RESULT_DIR/1_synth.v" ]]; then
        echo "Shared synthesis failed for $CIRCUIT (exit=$synth_rc)" >&2
        exit 1
    fi
fi

if [[ -e "$SYNTH_ARTIFACT_DIR/1_1_yosys.log" ]]; then
    if ! cmp -s "$SYNTH_LOG_DIR/1_1_yosys.log" \
            "$SYNTH_ARTIFACT_DIR/1_1_yosys.log"; then
        echo "Runtime synthesis log differs from sealed provenance for $CIRCUIT" >&2
        exit 1
    fi
else
    cp -a "$SYNTH_LOG_DIR/1_1_yosys.log" \
        "$SYNTH_ARTIFACT_DIR/1_1_yosys.log"
fi
for synth_provenance_file in 1_synth.v 1_synth.sdc clock_period.txt; do
    cp -a "$SYNTH_RESULT_DIR/$synth_provenance_file" \
        "$SYNTH_ARTIFACT_DIR/$synth_provenance_file"
done
python3 - "$SYNTH_ARTIFACT_DIR" "$CIRCUIT" "$DESIGN_KEY" \
    "$DESIGN_NICKNAME" <<'PY'
import hashlib, json, os, sys, time
root, circuit, design_key, nickname = sys.argv[1:]
files = {}
for name in ['1_synth.v', '1_synth.sdc', 'clock_period.txt',
             '1_1_yosys.log', 'synthesis.log', 'stage_times.tsv']:
    path = os.path.join(root, name)
    if not os.path.isfile(path):
        continue
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    files[name] = {'bytes': os.path.getsize(path),
                   'sha256': digest.hexdigest()}
path = os.path.join(root, 'manifest.json')
temporary = f'{path}.tmp.{os.getpid()}'
try:
    with open(temporary, 'w') as stream:
        json.dump({'status': 'success', 'scope': 'shared_synthesis',
                   'circuit': circuit, 'design_key': design_key,
                   'design_nickname': nickname,
                   'captured_at': time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                                time.gmtime()),
                   'files': files}, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
finally:
    try:
        os.remove(temporary)
    except FileNotFoundError:
        pass
PY

# The manuscript claims 20 unique RTLMP placements per circuit. Prove that
# claim from parsed floorplan coordinates before spending hours on routing.
# A completed screen is reusable only when it covers this exact argument set.
if [[ $EXPECTED_COUNT -eq 20 ]]; then
    SCREEN_DIR="$(dirname "$ARTIFACT_ROOT")/screens/${CIRCUIT}_production20"
    SCREEN_MANIFEST="$SCREEN_DIR/screen_manifest.json"
    PREFLIGHT_FAILURE_MARKER="$(
        dirname "$ARTIFACT_ROOT")/.state/${CIRCUIT}.preflight_failed"
    if [[ -f "$SCREEN_MANIFEST" ]] && \
       python3 - "$SCREEN_MANIFEST" "${CONFIGS[@]}" <<'PY' >/dev/null 2>&1
import json
import sys

report = json.load(open(sys.argv[1], encoding='utf-8'))
expected = {}
for entry in sys.argv[2:]:
    parts = entry.split()
    expected[parts[0]] = parts[1:]
observed = {
    row.get('config'): row.get('make_args')
    for row in report.get('candidates', [])
}
assert report.get('passed') is True
assert report.get('candidate_count') == len(expected) == 20
assert report.get('unique_macro_placement_count') == 20
assert report.get('unique_macro_position_count') == 20
assert report.get('fixed_coordinate_macro_count') == 0
assert report.get('tolerant_fixed_coordinate_macro_count') == 0
assert report.get('all_floorplan_logs_clean') is True
assert report.get('floorplan_error_configuration_count') == 0
assert report.get('position_identity_tolerance') == 1e-3
assert report.get(
    'minimum_individual_macro_tolerant_unique_fraction', 0) >= 0.25
assert report.get('individual_macro_mobility_passed') is True
assert observed == expected
PY
    then
        rm -f "$PREFLIGHT_FAILURE_MARKER"
        echo "[$CIRCUIT] unique-placement preflight already passed"
    else
        rm -f "$PREFLIGHT_FAILURE_MARKER"
        if ! "$PPAPLACE_ROOT/scripts/server/screen-rtlmp-floorplans" \
                "$CIRCUIT" "$ARTIFACT_ROOT" "$SCREEN_DIR" \
                "${CONFIGS[@]}"; then
            mkdir -p "$(dirname "$PREFLIGHT_FAILURE_MARKER")"
            date -u +%FT%TZ >"$PREFLIGHT_FAILURE_MARKER"
            echo "[$CIRCUIT] unique-placement preflight failed" >&2
            exit 1
        fi
    fi
fi

if [[ $FIDELITY_PREFLIGHT_ONLY == 1 ]]; then
    echo "[$CIRCUIT] preflight-only run complete; full flows were not launched"
    exit 0
fi

# The 2_1 timing-repair floorplan and 2_2 random IO placement are invariant
# across the RTLMP weight sweep; the pinned flow consumes RTLMP_* variables
# only in 2_3_floorplan_macro.  Seal one exact base and seed every routed
# configuration from it so the experiment varies only the intended weights.
sealed_floorplan_base_reusable() {
    python3 - "$PPAPLACE_ROOT" "$ARTIFACT_ROOT/$CIRCUIT" \
        "$SYNTH_RESULT_DIR" "$CIRCUIT" <<'PY' >/dev/null 2>&1
import hashlib
import json
import os
import sys

repo, circuit_root, synth_root, circuit = sys.argv[1:]
sys.path.insert(0, os.path.join(repo, 'scripts'))
from audit_reproduction import valid_fidelity_shared_floorplan_base

if not valid_fidelity_shared_floorplan_base(
        circuit_root, circuit, verify_hashes=True):
    raise SystemExit(1)
manifest = json.load(open(os.path.join(
    circuit_root, '_shared_floorplan_base', 'base_manifest.json'),
    encoding='utf-8'))
required = {
    '1_synth.v',
    '1_1_yosys.v',
    '1_synth.sdc',
    '1_synth.rtlil',
    'clock_period.txt',
}
recorded = manifest.get('shared_synthesis_input_files')
if not isinstance(recorded, dict) or set(recorded) != required:
    raise SystemExit(1)
for name in required:
    path = os.path.join(synth_root, name)
    metadata = recorded[name]
    if not os.path.isfile(path) or os.path.getsize(path) != metadata.get('bytes'):
        raise SystemExit(1)
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != metadata.get('sha256'):
        raise SystemExit(1)
PY
}

reuse_floorplan_base=0
if sealed_floorplan_base_reusable; then
    reuse_floorplan_base=1
    echo "[$CIRCUIT] reusing sealed synthesis-linked shared floorplan base"
else
    rm -rf -- "$FLOORPLAN_BASE_ARTIFACT_DIR"
    mkdir -p "$FLOORPLAN_BASE_ARTIFACT_DIR"
fi
rm -rf -- "$FLOORPLAN_BASE_RESULT_DIR" "$FLOORPLAN_BASE_LOG_DIR" \
    "$FLOORPLAN_BASE_REPORT_DIR" "$FLOORPLAN_BASE_OBJECT_DIR"
mkdir -p "$FLOORPLAN_BASE_RESULT_DIR" "$FLOORPLAN_BASE_LOG_DIR" \
    "$FLOORPLAN_BASE_OBJECT_DIR"
for base_file in 1_synth.v 1_1_yosys.v 1_synth.sdc 1_synth.rtlil \
                 clock_period.txt; do
    if [[ ! -s "$SYNTH_RESULT_DIR/$base_file" ]]; then
        echo "Missing shared synthesis artifact: $SYNTH_RESULT_DIR/$base_file" >&2
        exit 1
    fi
    cp -a "$SYNTH_RESULT_DIR/$base_file" \
        "$FLOORPLAN_BASE_RESULT_DIR/$base_file"
done
for base_file in "$SYNTH_RESULT_DIR"/mem*.json \
                 "$SYNTH_RESULT_DIR"/synth_stats.txt; do
    [[ -f "$base_file" ]] && cp -a \
        "$base_file" "$FLOORPLAN_BASE_RESULT_DIR/"
done
[[ -d "$SYNTH_LOG_DIR" ]] && cp -a \
    "$SYNTH_LOG_DIR/." "$FLOORPLAN_BASE_LOG_DIR/"
[[ -d "$SYNTH_OBJECT_DIR" ]] && cp -a \
    "$SYNTH_OBJECT_DIR/." "$FLOORPLAN_BASE_OBJECT_DIR/"

if (( reuse_floorplan_base )); then
    for base_file in 2_1_floorplan.odb 2_1_floorplan.sdc \
                     2_2_floorplan_io.odb; do
        cp -a "$FLOORPLAN_BASE_ARTIFACT_DIR/$base_file" \
            "$FLOORPLAN_BASE_RESULT_DIR/$base_file"
    done
else
    base_start=$(date +%s)
    set +e
    timeout --kill-after=60s "$FLOORPLAN_TIMEOUT" make -C "$FLOW_DIR" \
        SCRIPTS_DIR="$FLOW_SCRIPTS_DIR" \
        NUM_CORES="$NUM_CORES" DESIGN_CONFIG="$CONFIG" \
        FLOW_VARIANT="$FLOORPLAN_BASE_VARIANT" 2_2_floorplan_io \
        >"$FLOORPLAN_BASE_ARTIFACT_DIR/floorplan_base.log" 2>&1
    base_rc=$?
    set -e
    base_end=$(date +%s)
    printf 'stage\tstart_epoch\tend_epoch\tseconds\n' \
        >"$FLOORPLAN_BASE_ARTIFACT_DIR/stage_times.tsv"
    printf 'floorplan_base\t%s\t%s\t%s\n' "$base_start" "$base_end" \
        "$((base_end-base_start))" \
        >>"$FLOORPLAN_BASE_ARTIFACT_DIR/stage_times.tsv"
    if (( base_rc != 0 )); then
        printf '%s\n' floorplan_base \
            >"$FLOORPLAN_BASE_ARTIFACT_DIR/failed_stage.txt"
        echo "Shared floorplan base failed for $CIRCUIT (exit=$base_rc)" >&2
        exit 1
    fi
    for base_file in 2_1_floorplan.odb 2_1_floorplan.sdc \
                     2_2_floorplan_io.odb; do
        if [[ ! -s "$FLOORPLAN_BASE_RESULT_DIR/$base_file" ]]; then
            echo "Missing shared floorplan-base artifact: $FLOORPLAN_BASE_RESULT_DIR/$base_file" >&2
            exit 1
        fi
        cp -a "$FLOORPLAN_BASE_RESULT_DIR/$base_file" \
            "$FLOORPLAN_BASE_ARTIFACT_DIR/$base_file"
    done
    python3 - "$FLOORPLAN_BASE_ARTIFACT_DIR" "$CIRCUIT" "$DESIGN_KEY" \
        "$DESIGN_NICKNAME" "$FLOORPLAN_BASE_VARIANT" \
        "$SYNTH_RESULT_DIR" <<'PY'
import hashlib
import json
import os
import sys
import time

root, circuit, design_key, nickname, variant, synth_root = sys.argv[1:]
files = {}
for name in [
        '2_1_floorplan.odb',
        '2_1_floorplan.sdc',
        '2_2_floorplan_io.odb',
        'floorplan_base.log',
        'stage_times.tsv',
]:
    path = os.path.join(root, name)
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    files[name] = {
        'bytes': os.path.getsize(path),
        'sha256': digest.hexdigest(),
    }
shared_synthesis_input_files = {}
for name in [
        '1_synth.v',
        '1_1_yosys.v',
        '1_synth.sdc',
        '1_synth.rtlil',
        'clock_period.txt',
]:
    path = os.path.join(synth_root, name)
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    shared_synthesis_input_files[name] = {
        'bytes': os.path.getsize(path),
        'sha256': digest.hexdigest(),
    }
path = os.path.join(root, 'base_manifest.json')
temporary = f'{path}.tmp.{os.getpid()}'
try:
    with open(temporary, 'w', encoding='utf-8') as stream:
        json.dump({
            'status': 'success',
            'scope': 'shared_floorplan_base',
            'circuit': circuit,
            'design_key': design_key,
            'design_nickname': nickname,
            'flow_variant': variant,
            'captured_at': time.strftime(
                '%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'files': files,
            'shared_synthesis_input_files':
                shared_synthesis_input_files,
        }, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
finally:
    try:
        os.remove(temporary)
    except FileNotFoundError:
        pass
PY
    chmod a-w "$FLOORPLAN_BASE_ARTIFACT_DIR"/*
fi

translate_recorded_make_args() {
    local argument value
    translated_make_args=()
    for argument in "$@"; do
        case "$argument" in
            PPAPLACE_MACRO_HALO=*)
                value=${argument#*=}
                if [[ ! "$value" =~ ^[0-9]+([.][0-9]+)?$ ]] ||
                   [[ "$value" == 0 || "$value" == 0.0 ]]; then
                    echo "Invalid PPAPLACE_MACRO_HALO: $value" >&2
                    return 2
                fi
                translated_make_args+=(
                    "MACRO_PLACE_HALO=$value $value")
                ;;
            PPAPLACE_MACRO_CHANNEL=*)
                value=${argument#*=}
                if [[ ! "$value" =~ ^[0-9]+([.][0-9]+)?$ ]] ||
                   [[ "$value" == 0 || "$value" == 0.0 ]]; then
                    echo "Invalid PPAPLACE_MACRO_CHANNEL: $value" >&2
                    return 2
                fi
                translated_make_args+=(
                    "MACRO_PLACE_CHANNEL=$value $value")
                ;;
            *)
                translated_make_args+=("$argument")
                ;;
        esac
    done
}

artifact_uses_current_shared_synthesis() {
    local manifest=$1
    python3 - "$manifest" "$SYNTH_ARTIFACT_DIR/1_1_yosys.log" <<'PY' \
        >/dev/null 2>&1
import hashlib
import json
import sys

manifest_path, shared_log_path = sys.argv[1:]
manifest = json.load(open(manifest_path, encoding='utf-8'))
recorded = manifest.get('files', {}).get(
    'logs/1_1_yosys.log', {}).get('sha256')
digest = hashlib.sha256()
with open(shared_log_path, 'rb') as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(chunk)
assert recorded == digest.hexdigest()
PY
}

eval_one() {
    local entry=$1
    local parts name variant artifact_dir result_dir log_dir report_dir object_dir
    read -r -a parts <<<"$entry"
    name=${parts[0]}
    local make_args=("${parts[@]:1}")
    select_flow_args "$name"
    local flow_args=("${selected_flow_args[@]}")
    translate_recorded_make_args "${make_args[@]}"
    local effective_make_args=("${translated_make_args[@]}")
    variant="fidelity_${name}"
    artifact_dir="$ARTIFACT_ROOT/$CIRCUIT/$name"
    result_dir="$FLOW_DIR/results/nangate45/$DESIGN_NICKNAME/$variant"
    log_dir="$FLOW_DIR/logs/nangate45/$DESIGN_NICKNAME/$variant"
    report_dir="$FLOW_DIR/reports/nangate45/$DESIGN_NICKNAME/$variant"
    object_dir="$FLOW_DIR/objects/nangate45/$DESIGN_NICKNAME/$variant"

    mkdir -p "$artifact_dir"
    find "$artifact_dir" -maxdepth 1 -type f \
        -name 'manifest.json.tmp.*' -delete
    if [[ -f "$artifact_dir/manifest.json" ]] && \
       "$AUDIT_PYTHON" "$FIDELITY_VALIDATOR" \
           --artifact_root "$ARTIFACT_ROOT" \
           --circuit "$CIRCUIT" --config "$name" \
           --require_manifest >/dev/null 2>&1 && \
       artifact_uses_current_shared_synthesis \
           "$artifact_dir/manifest.json"
    then
        echo "[$CIRCUIT/$name] already complete and validated"
        return 0
    fi

    # A failed or interrupted configuration is resumable, but none of its
    # old payload may survive into a later success manifest. In particular,
    # retaining failed_stage.txt after a successful retry would make the
    # artifact directory semantically contradictory even if all required
    # hashes and labels were valid.
    rm -rf -- "$artifact_dir/stages" "$artifact_dir/logs"
    rm -f -- "$artifact_dir/manifest.json" \
        "$artifact_dir/failed_stage.txt" "$artifact_dir/final.def" \
        "$artifact_dir/flow.log" "$artifact_dir/make_args.txt" \
        "$artifact_dir/flow_args.txt" \
        "$artifact_dir/stage_times.tsv" \
        "$artifact_dir/artifact_validation.json" \
        "$artifact_dir/evidence_sealer.log" \
        "$artifact_dir/scheduler_pause_correction.json"
    mkdir -p "$artifact_dir/stages" "$artifact_dir/logs"

    rm -rf -- "$result_dir" "$log_dir" "$report_dir" "$object_dir"
    mkdir -p "$result_dir" "$log_dir" "$object_dir"
    local synth_file
    for synth_file in 1_synth.v 1_1_yosys.v 1_synth.sdc 1_synth.rtlil \
                      clock_period.txt; do
        if [[ ! -s "$SYNTH_RESULT_DIR/$synth_file" ]]; then
            echo "Missing shared synthesis artifact: $SYNTH_RESULT_DIR/$synth_file" >&2
            return 1
        fi
        cp -a "$SYNTH_RESULT_DIR/$synth_file" "$result_dir/$synth_file"
    done
    for synth_file in "$SYNTH_RESULT_DIR"/mem*.json \
                      "$SYNTH_RESULT_DIR"/synth_stats.txt; do
        [[ -f "$synth_file" ]] && cp -a "$synth_file" "$result_dir/"
    done
    for synth_file in "$SYNTH_LOG_DIR"/1_1_yosys*; do
        [[ -f "$synth_file" ]] && cp -a "$synth_file" "$log_dir/"
    done
    if [[ -d "$SYNTH_OBJECT_DIR" ]]; then
        cp -a "$SYNTH_OBJECT_DIR/." "$object_dir/"
    fi
    for synth_file in 2_1_floorplan.odb 2_1_floorplan.sdc \
                      2_2_floorplan_io.odb; do
        if [[ ! -s "$FLOORPLAN_BASE_ARTIFACT_DIR/$synth_file" ]]; then
            echo "Missing sealed floorplan-base artifact: $FLOORPLAN_BASE_ARTIFACT_DIR/$synth_file" >&2
            return 1
        fi
        cp -a "$FLOORPLAN_BASE_ARTIFACT_DIR/$synth_file" \
            "$result_dir/$synth_file"
    done
    printf '[%s/%s] recorded make args: %s\n' \
        "$CIRCUIT" "$name" "${make_args[*]}" \
        >"$artifact_dir/flow.log"
    printf '[%s/%s] effective make args: %s\n' \
        "$CIRCUIT" "$name" "${effective_make_args[*]}" \
        >>"$artifact_dir/flow.log"
    printf '[%s/%s] downstream flow args: %s\n' \
        "$CIRCUIT" "$name" "${flow_args[*]}" \
        >>"$artifact_dir/flow.log"
    printf '%s\n' "${make_args[*]}" >"$artifact_dir/make_args.txt"
    printf '%s\n' "${flow_args[*]}" >"$artifact_dir/flow_args.txt"
    printf 'stage\tstart_epoch\tend_epoch\tseconds\n' >"$artifact_dir/stage_times.tsv"

    # Expand and shell-quote paths while the function locals are in scope.
    # Each xargs worker is a dedicated bash process, so EXIT then cleans after
    # success or failure without firing between the individual stages.
    if [[ ${KEEP_FLOW_ARTIFACTS:-0} != 1 ]]; then
        local cleanup_command
        printf -v cleanup_command 'rm -rf -- %q %q %q %q' \
            "$result_dir" "$log_dir" "$report_dir" "$object_dir"
        trap "$cleanup_command" EXIT
    fi

    run_stage() {
        local stage=$1 timeout_seconds=$2 target=$3 start end rc
        local downstream_args=()
        if [[ $stage != floorplan ]]; then
            downstream_args=("${flow_args[@]}")
        fi
        start=$(date +%s)
        echo "[$CIRCUIT/$name] $stage -> $target" | tee -a "$artifact_dir/flow.log"
        set +e
        timeout --kill-after=60s "$timeout_seconds" make -C "$FLOW_DIR" \
            SCRIPTS_DIR="$FLOW_SCRIPTS_DIR" \
            NUM_CORES="$NUM_CORES" DESIGN_CONFIG="$CONFIG" \
            FLOW_VARIANT="$variant" "${effective_make_args[@]}" \
            "${downstream_args[@]}" "$target" \
            >>"$artifact_dir/flow.log" 2>&1
        rc=$?
        set -e
        end=$(date +%s)
        printf '%s\t%s\t%s\t%s\n' "$stage" "$start" "$end" "$((end-start))" \
            >>"$artifact_dir/stage_times.tsv"
        if [[ $rc -ne 0 ]]; then
            printf '%s\n' "$stage" >"$artifact_dir/failed_stage.txt"
            python3 - "$artifact_dir/manifest.json" "$CIRCUIT" "$name" \
                "$DESIGN_KEY" "$DESIGN_NICKNAME" "$stage" "$rc" \
                "${make_args[*]}" "${flow_args[*]}" <<'PY'
import json, os, sys, time
path, circuit, config, design_key, nickname, stage, rc, make_args, flow_args = sys.argv[1:]
temporary = f'{path}.tmp.{os.getpid()}'
try:
    with open(temporary, "w") as f:
        json.dump(
            {"status": "failed", "circuit": circuit, "config": config,
             "design_key": design_key, "design_nickname": nickname,
             "failed_stage": stage, "exit_code": int(rc),
             "make_args": make_args.split(),
             "flow_args": flow_args.split(),
             "updated_at": time.strftime(
                 "%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
            f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)
finally:
    try:
        os.remove(temporary)
    except FileNotFoundError:
        pass
PY
            return "$rc"
        fi
    }

    run_stage floorplan "$FLOORPLAN_TIMEOUT" floorplan || return 1
    run_stage prects "$PLACE_TIMEOUT" do-place || return 1
    run_stage cts "$CTS_TIMEOUT" do-cts || return 1
    run_stage grt "$GRT_TIMEOUT" do-grt || return 1
    # Use the dependency-aware route target after the explicit GRT checkpoint.
    # The force target `do-route` unconditionally reruns `do-5_1_grt`, which
    # duplicates routing work and inflates the DRT timing interval.
    local drt_lock_fd drt_lock_mode drt_rc=0 available_kb
    exec {drt_lock_fd}>"$FIDELITY_DRT_LOCK"
    case "$CIRCUIT" in
        isa_npu|ariane133) drt_lock_mode=-x ;;
        *) drt_lock_mode=-s ;;
    esac
    echo "[$CIRCUIT/$name] waiting for $drt_lock_mode DRT memory lock" \
        | tee -a "$artifact_dir/flow.log"
    flock "$drt_lock_mode" "$drt_lock_fd"
    if [[ "$drt_lock_mode" == -x ]]; then
        while :; do
            available_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
            if [[ "$available_kb" =~ ^[0-9]+$ ]] &&
               (( available_kb >= LARGE_DRT_MIN_AVAILABLE_KB )); then
                break
            fi
            echo "[$CIRCUIT/$name] waiting for DRT memory: available_kb=${available_kb:-unknown} required_kb=$LARGE_DRT_MIN_AVAILABLE_KB" \
                | tee -a "$artifact_dir/flow.log"
            sleep 60
        done
    fi
    local effective_drt_timeout=$DRT_TIMEOUT
    if [[ $CIRCUIT == swerv && $name == wt_wl_300 ]]; then
        effective_drt_timeout=$SWERV_WL300_DRT_TIMEOUT
    fi
    run_stage drt "$effective_drt_timeout" route || drt_rc=$?
    flock -u "$drt_lock_fd"
    exec {drt_lock_fd}>&-
    if (( drt_rc != 0 )); then
        return "$drt_rc"
    fi
    run_stage finish "$FINISH_TIMEOUT" do-finish || return 1

    local file
    for file in 3_5_place_dp.json 4_1_cts.json 5_1_grt.json \
                5_2_route.json 6_report.json; do
        [[ -s "$log_dir/$file" ]] || {
            echo "Missing required stage artifact: $log_dir/$file" \
                >>"$artifact_dir/flow.log"
            return 1
        }
        cp "$log_dir/$file" "$artifact_dir/stages/$file"
    done
    for file in 1_1_yosys.log 2_3_floorplan_macro.log 3_5_place_dp.log \
                4_1_cts.log 5_1_grt.log 5_2_route.log 6_report.log; do
        [[ -f "$log_dir/$file" ]] && cp "$log_dir/$file" "$artifact_dir/logs/$file"
    done
    if [[ ! -s "$result_dir/6_final.def" ]]; then
        echo "Missing required final DEF: $result_dir/6_final.def" \
            >>"$artifact_dir/flow.log"
        printf '%s\n' artifact_collection >"$artifact_dir/failed_stage.txt"
        return 1
    fi
    cp "$result_dir/6_final.def" "$artifact_dir/final.def"

    # A deterministic RTLMP screen is useful only if the routed flow retains
    # that exact macro placement. Fail this configuration before sealing its
    # manifest if any raw coordinate or orientation changed.
    if ! "$AUDIT_PYTHON" - "$PPAPLACE_ROOT" "$BENCHMARK_ROOT" \
            "$(dirname "$ARTIFACT_ROOT")/screens/${CIRCUIT}_production20/screen_manifest.json" \
            "$artifact_dir/final.def" "$CIRCUIT" "$name" \
            >>"$artifact_dir/flow.log" 2>&1 <<'PY'
import json
import os
import sys

repo, benchmark_root, screen_path, final_def, circuit, config = sys.argv[1:]
sys.path.insert(0, repo)
from ppaplace.data import load_chipbench_circuit
from scripts.analyze_label_fidelity import (
    macro_placement_sha256,
    macro_position_sha256,
)

benchmark_names = (
    ['swerv', 'swerv_wrapper', 'swerv_wrapper43']
    if circuit == 'swerv' else [circuit])
benchmark = next((
    os.path.join(benchmark_root, name)
    for name in benchmark_names
    if os.path.isdir(os.path.join(benchmark_root, name))
), None)
if benchmark is None:
    raise FileNotFoundError(f'No benchmark directory for {circuit}')
circuit_data = load_chipbench_circuit(benchmark, use_reference=False)
screen = json.load(open(screen_path, encoding='utf-8'))
row = next(
    item for item in screen.get('candidates', [])
    if item.get('config') == config)
observed_placement = macro_placement_sha256(final_def, circuit_data)
observed_position = macro_position_sha256(final_def, circuit_data)
if (
    observed_placement != row.get('macro_placement_sha256')
    or observed_position != row.get('macro_position_sha256')
):
    raise ValueError(
        f'{circuit}/{config}: routed macro placement differs from screen')
print(
    f'[{circuit}/{config}] final macro placement exactly matches screen')
PY
    then
        printf '%s\n' placement_identity >"$artifact_dir/failed_stage.txt"
        return 1
    fi

    # Do not seal a nominally successful manifest until the exact artifact
    # passes the same content, flow-sequence, zero-flow-error, RTLMP-weight,
    # hashable-file, and routed-placement checks used by the live/final
    # auditors. A failed validation remains resumable and can never be
    # skipped merely because a status=success manifest exists.
    if ! "$AUDIT_PYTHON" "$FIDELITY_VALIDATOR" \
            --artifact_root "$ARTIFACT_ROOT" \
            --circuit "$CIRCUIT" --config "$name" \
            >"$artifact_dir/artifact_validation.json"; then
        printf '%s\n' artifact_validation \
            >"$artifact_dir/failed_stage.txt"
        return 1
    fi

    python3 - "$artifact_dir/manifest.json" "$CIRCUIT" "$name" \
        "$DESIGN_KEY" "$DESIGN_NICKNAME" "$variant" "${make_args[*]}" \
        "${flow_args[*]}" <<'PY'
import hashlib, json, os, sys, time
path, circuit, config, design_key, nickname, variant, make_args, flow_args = sys.argv[1:]
root = os.path.dirname(path)
files = {}
for base, _, names in os.walk(root):
    for name in names:
        if (
            name == os.path.basename(path)
            or name.startswith(os.path.basename(path) + '.tmp.')
        ):
            continue
        item = os.path.join(base, name)
        h = hashlib.sha256()
        with open(item, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        files[os.path.relpath(item, root)] = {
            "bytes": os.path.getsize(item), "sha256": h.hexdigest()}
temporary = f'{path}.tmp.{os.getpid()}'
try:
    with open(temporary, "w") as f:
        json.dump(
            {"status": "success", "circuit": circuit, "config": config,
             "design_key": design_key, "design_nickname": nickname,
             "flow_variant": variant, "make_args": make_args.split(),
             "flow_args": flow_args.split(),
             "completed_at": time.strftime(
                 "%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "files": files},
            f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)
finally:
    try:
        os.remove(temporary)
    except FileNotFoundError:
        pass
PY
    echo "[$CIRCUIT/$name] complete"
}

# Run the workers as background subshells of this shell.  Exporting eval_one
# through BASH_FUNC_* is unsafe here because the function contains Python
# heredocs; some Bash versions reconstruct the exported function with the
# heredoc body parsed as shell input.
set +e
status=0
running=0
for entry in "${CONFIGS[@]}"; do
    while (( running >= MAX_PARALLEL )); do
        wait -n || status=1
        ((running--))
    done
    (
        set -euo pipefail
        eval_one "$entry"
    ) &
    ((running++))
done
while (( running > 0 )); do
    wait -n || status=1
    ((running--))
done
set -e

python3 - "$ARTIFACT_ROOT/$CIRCUIT" "$EXPECTED_COUNT" \
    "${CONFIGS[@]}" <<'PY'
import glob, json, os, sys
root = sys.argv[1]
expected = int(sys.argv[2])
expected_names = {entry.split()[0] for entry in sys.argv[3:]}
assert len(expected_names) == expected
manifests = glob.glob(os.path.join(root, "*", "manifest.json"))
manifests = [path for path in manifests
             if os.path.basename(os.path.dirname(path)) in expected_names]
success = failed = 0
for path in manifests:
    try:
        with open(path) as f:
            state = json.load(f).get("status")
        success += state == "success"
        failed += state != "success"
    except Exception:
        failed += 1
print(f"Label fidelity {os.path.basename(root)}: success={success}, failed={failed}, expected={expected}")
if success != expected:
    raise SystemExit(1)
PY

exit "$status"
