#!/usr/bin/env python3
"""Completion audit for the manuscript data/fidelity reproduction."""

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import stat
import struct
import sys
import tarfile


TRAINING_CIRCUITS = [
    'bp_fe', 'bp_be12', 'isa_npu', 'bp_multi', 'or1200',
    'swerv_wrapper43', 'vga_lcd', 'ethernet', 'dft68', 'mor1kx',
]
FINAL_TRAINING_SNAPSHOT_NAME = (
    'operator_training_frozen_exact5000_final')
FINAL_TRAINING_POINTER_NAME = (
    'operator_training_exact5000_final_pointer.json')
FINAL_TRAINING_CERTIFICATE_NAME = (
    'operator_training_exact5000_final_certified')
EXPECTED_FROZEN_CERTIFICATE_CHECKS = {
    'pointer_contract_valid',
    'snapshot_manifest_hash_valid',
    'snapshot_circuit_contract_valid',
    'snapshot_artifact_hardlinks_valid',
    'content_reports_exact_and_passed',
    'combined_tensor_report_exact_and_passed',
    'all_production_tensor_checks_passed',
    'snapshot_filename_sets_stable_during_audits',
    'snapshot_artifact_content_hashes_recorded',
    'report_hashes_recorded',
}
EXPECTED_SAMPLING_CHECKS = {
    'configuration_count_is_1000',
    'target_density_within_manuscript_range',
    'density_weight_within_manuscript_range',
    'learning_rate_within_manuscript_range',
    'gamma_within_manuscript_range',
    'gp_noise_ratio_within_manuscript_range',
    'random_seed_within_manuscript_range',
    'macro_halo_x_within_manuscript_range',
    'macro_halo_y_within_manuscript_range',
    'stop_overflow_uses_exact_manuscript_choices',
    'wirelength_uses_exact_manuscript_choices',
    'iteration_uses_exact_manuscript_choices',
    'macro_halo_is_symmetric',
    'all_1000_parameter_vectors_unique',
}
EXPECTED_TRAINING_CONTENT_CHECKS = {
    'configs_have_exact_contiguous_ids',
    'checked_files_have_known_unique_config_ids',
    'generation_status_success_for_checked_files',
    'component_identity_matches_input_def',
    'valid_component_orientations',
    'all_macros_legal_within_core_and_nonoverlapping',
    'all_macros_fixed_only_for_downstream_handoff',
    'all_individual_macros_move_across_corpus',
    'individual_macro_unique_fraction_threshold',
    'individual_macro_span_threshold',
}
FIDELITY_CIRCUITS = [
    'bp_be', 'bp_fe', 'bp_be12', 'isa_npu', 'swerv',
    'vga_lcd', 'ethernet', 'dft68', 'mor1kx', 'ariane133',
]
FIDELITY_CONFIGS = [
    'wt_default', 'wt_wl_1', 'wt_wl_3', 'wt_wl_lo', 'wt_wl_30',
    'wt_wl_300', 'wt_wl_hi',
    'wt_bound_hi', 'wt_bound_lo', 'wt_outline_hi', 'wt_outline_lo',
    'wt_dead_hi', 'wt_dead_lo',
    'wt_area_wl', 'wt_wl_bound', 'wt_compact', 'wt_spread',
    'wt_wl_notch', 'wt_bound_outline', 'wt_all_lo',
]
MANUSCRIPT_WNS_REFERENCE = {
    'HPWL': [0.12, -0.15, 0.08, -0.21, 0.05,
             -0.18, -0.09, 0.14, -0.11, 0.03],
    'Pre-CTS STA': [0.15, 0.09, -0.07, 0.18, -0.11,
                    0.06, -0.14, 0.22, 0.03, 0.12],
    'Post CTS': [0.83, 0.64, 0.71, 0.38, -0.12,
                 0.25, -0.31, 0.47, 0.19, 0.77],
    'Post GRT': [0.80, 0.91, 0.87, 0.85, 0.89,
                 0.82, 0.78, 0.84, 0.86, 0.94],
}
MANUSCRIPT_RUNTIME_REFERENCE = {
    'HPWL': ('lt', 0.01),
    'Pre-CTS STA': ('close', 0.08, 0.005),
    'Post CTS': ('close', 0.14, 0.005),
    'Post GRT': ('close', 0.20, 0.005),
    'Post DRT': ('close', 3.7, 0.05),
}
FIDELITY_CONFIG_ARGS = {
    'wt_default': [],
    'wt_wl_1': ['RTLMP_WIRELENGTH_WT=1'],
    'wt_wl_3': ['RTLMP_WIRELENGTH_WT=3'],
    'wt_wl_lo': ['RTLMP_WIRELENGTH_WT=10'],
    'wt_wl_30': ['RTLMP_WIRELENGTH_WT=30'],
    'wt_wl_300': ['RTLMP_WIRELENGTH_WT=300'],
    'wt_wl_hi': ['RTLMP_WIRELENGTH_WT=1000'],
    'wt_bound_hi': ['RTLMP_BOUNDARY_WT=500'],
    'wt_bound_lo': ['RTLMP_BOUNDARY_WT=5'],
    'wt_outline_hi': ['RTLMP_OUTLINE_WT=1000'],
    'wt_outline_lo': ['RTLMP_OUTLINE_WT=10'],
    'wt_dead_hi': ['RTLMP_DEAD_SPACE=0.5'],
    'wt_dead_lo': ['RTLMP_DEAD_SPACE=0.01'],
    'wt_area_wl': [
        'RTLMP_AREA_WT=1.0', 'RTLMP_WIRELENGTH_WT=1000'],
    'wt_wl_bound': [
        'RTLMP_WIRELENGTH_WT=1000', 'RTLMP_BOUNDARY_WT=500'],
    'wt_compact': [
        'RTLMP_AREA_WT=1.0', 'RTLMP_DEAD_SPACE=0.01',
        'RTLMP_BOUNDARY_WT=500'],
    'wt_spread': [
        'RTLMP_AREA_WT=0.01', 'RTLMP_DEAD_SPACE=0.5',
        'RTLMP_BOUNDARY_WT=5'],
    'wt_wl_notch': [
        'RTLMP_WIRELENGTH_WT=1000', 'RTLMP_NOTCH_WT=100'],
    'wt_bound_outline': [
        'RTLMP_BOUNDARY_WT=500', 'RTLMP_OUTLINE_WT=1000'],
    'wt_all_lo': [
        'RTLMP_AREA_WT=0.01', 'RTLMP_WIRELENGTH_WT=10',
        'RTLMP_BOUNDARY_WT=5', 'RTLMP_OUTLINE_WT=10',
        'RTLMP_NOTCH_WT=1', 'RTLMP_DEAD_SPACE=0.01'],
}
FIDELITY_CONFIG_ARG_OVERRIDES = {
    # The canonical outline-high, wirelength-high, and wirelength/notch
    # vectors collapse to one discrete macro placement on bp_fe.  These two
    # deterministic replacements were independently screened against all 18
    # canonical identities before production routing.
    'bp_fe': {
        'wt_outline_hi': ['RTLMP_OUTLINE_WT=300'],
        'wt_wl_notch': [
            'RTLMP_WIRELENGTH_WT=1000',
            'RTLMP_NOTCH_WT=100',
            'RTLMP_OUTLINE_WT=30',
        ],
    },
    # bp_be12 has the same two canonical discrete-placement collisions.
    # A dedicated two-vector probe proved both replacements unique against
    # the other 18 canonical placements before this production override.
    'bp_be12': {
        'wt_outline_hi': ['RTLMP_OUTLINE_WT=300'],
        'wt_wl_notch': [
            'RTLMP_WIRELENGTH_WT=1000',
            'RTLMP_NOTCH_WT=100',
            'RTLMP_OUTLINE_WT=30',
        ],
    },
    # The canonical ISA-NPU outline-high placement is unique and mobile but
    # its floorplan reports PDN-0179.  A clean isolated wirelength
    # interaction followed by an immutable combined exact-20 screen proved
    # the replacement is error-free and preserves all placement identities.
    'isa_npu': {
        'wt_outline_hi': [
            'RTLMP_OUTLINE_WT=1000',
            'RTLMP_WIRELENGTH_WT=300',
        ],
    },
    # The canonical DFT68 wt_wl_notch vector produced exactly the same macro
    # placement as wt_wl_hi.  A standalone replacement probe and a strict
    # combined exact-20 screen proved this interaction vector is unique.
    'dft68': {
        'wt_wl_notch': [
            'RTLMP_WIRELENGTH_WT=1000',
            'RTLMP_NOTCH_WT=100',
            'RTLMP_OUTLINE_WT=30',
        ],
    },
    # Ethernet's canonical wirelength/notch vector collides exactly with
    # wt_wl_hi at the clean-PDN 15x15 halo.  A standalone outline-30 probe
    # followed by an immutable combined exact-20 screen proved this
    # interaction restores all placement identities and macro mobility.
    'ethernet': {
        'wt_wl_notch': [
            'RTLMP_WIRELENGTH_WT=1000',
            'RTLMP_NOTCH_WT=100',
            'RTLMP_OUTLINE_WT=30',
        ],
    },
    # Pure dead-space values through 0.80 collapse exactly to wt_default on
    # MOR1KX.  Boundary 500 and the original interaction vectors also fail or
    # collide.  The clean halo-15 recovery preserves the stable experiment
    # identifiers while assigning certified moderate vectors.  A subsequent
    # immutable exact-20 collision-repair proof replaced only wt_dead_hi,
    # wt_compact, and wt_wl_notch; the producer, routing handoff, and verifier
    # must use the same final mapping below.
    'mor1kx': {
        'wt_bound_hi': [
            'RTLMP_BOUNDARY_WT=200',
        ],
        'wt_dead_hi': [
            'RTLMP_DEAD_SPACE=0.80',
            'RTLMP_BOUNDARY_WT=30',
        ],
        'wt_area_wl': [
            'RTLMP_AREA_WT=1',
            'RTLMP_WIRELENGTH_WT=1000',
        ],
        'wt_wl_bound': [
            'RTLMP_BOUNDARY_WT=20',
        ],
        'wt_compact': [
            'RTLMP_BOUNDARY_WT=50',
            'RTLMP_WIRELENGTH_WT=200',
        ],
        'wt_spread': [
            'RTLMP_BOUNDARY_WT=100',
        ],
        'wt_wl_notch': [
            'RTLMP_WIRELENGTH_WT=1000',
            'RTLMP_NOTCH_WT=100',
            'RTLMP_OUTLINE_WT=300',
        ],
        'wt_bound_outline': [
            'RTLMP_OUTLINE_WT=300',
        ],
        'wt_all_lo': [
            'RTLMP_DEAD_SPACE=0.50',
            'RTLMP_OUTLINE_WT=30',
        ],
        # Outline 10 fails macro placement.  The isolated outline-30,
        # halo-15 probe and immutable combined 11-way screen passed every
        # identity, clean-floorplan, and per-macro mobility check.
        'wt_outline_lo': [
            'RTLMP_OUTLINE_WT=30',
        ],
    },
    # The canonical wirelength-300 Ariane133 floorplan reports PDN-0179.
    # A clean isolated replacement plus an immutable combined seven-way
    # audit proved this interaction is error-free, unique, and fully mobile.
    # The canonical high-dead-space floorplan fails macro placement, while
    # pure lower dead-space values collapse exactly to wt_default.  A clean
    # isolated interaction probe and immutable combined 12-way audit proved
    # the outline-300 replacement is unique and keeps every macro mobile.
    # The canonical wirelength-1000/boundary-500 interaction and outline-30
    # and outline-300 successors all fail the same cache glue-logic cluster.
    # Retaining wirelength 1000 while reducing boundary to 300 passed an
    # isolated clean-floorplan probe and immutable combined exact-15 audit.
    # The canonical compact area/dead-space/boundary-500 vector fails the
    # same cache glue-logic cluster.  Reducing only boundary to 300 passed an
    # isolated clean-floorplan probe and immutable combined exact-16 audit.
    # The canonical boundary-500/outline-1000 vector also fails that cluster.
    # Reducing only boundary to 300 passed an isolated clean-floorplan probe
    # and immutable combined exact-19 identity and all-macro mobility audit.
    'ariane133': {
        'wt_wl_300': [
            'RTLMP_WIRELENGTH_WT=300',
            'RTLMP_OUTLINE_WT=30',
        ],
        'wt_dead_hi': [
            'RTLMP_DEAD_SPACE=0.30',
            'RTLMP_OUTLINE_WT=300',
        ],
        'wt_wl_bound': [
            'RTLMP_WIRELENGTH_WT=1000',
            'RTLMP_BOUNDARY_WT=300',
            'RTLMP_OUTLINE_WT=300',
        ],
        'wt_compact': [
            'RTLMP_AREA_WT=1.0',
            'RTLMP_DEAD_SPACE=0.01',
            'RTLMP_BOUNDARY_WT=300',
        ],
        'wt_bound_outline': [
            'RTLMP_BOUNDARY_WT=300',
            'RTLMP_OUTLINE_WT=1000',
        ],
    },
    # The original SweRV wt_wl_notch placement collided with another
    # production vector, and all five weakest DCCM banks had only three
    # tolerant position groups.  The exact-142 deterministic repair search
    # proved this pair yields five groups for every weak bank while
    # preserving the required 1-default/12-single/7-multi composition.
    'swerv': {
        'wt_all_lo': [
            'RTLMP_AREA_WT=0.01',
            'RTLMP_WIRELENGTH_WT=1',
            'RTLMP_BOUNDARY_WT=500',
            'RTLMP_OUTLINE_WT=1000',
            'RTLMP_NOTCH_WT=100',
            'RTLMP_DEAD_SPACE=0.50',
        ],
        'wt_wl_notch': [
            'RTLMP_AREA_WT=1',
            'RTLMP_WIRELENGTH_WT=1000',
            'RTLMP_BOUNDARY_WT=500',
            'RTLMP_OUTLINE_WT=1150',
            'RTLMP_NOTCH_WT=100',
            'RTLMP_DEAD_SPACE=0.80',
        ],
    },
}

FIDELITY_CIRCUIT_BASELINE_ARGS = {
    # Ethernet's native 5x5 and initially probed 10x10 halos retain dirty
    # PDN configurations.  A complete 15x15 exact-20 screen, including the
    # independently repaired wirelength/notch vector, passed all identity,
    # mobility, and clean-floorplan gates.
    'ethernet': ['PPAPLACE_MACRO_HALO=15'],
    # The native and 10x10 DFT68 baselines retain PDN-0179 failures.  A
    # complete independent 15x15 exact-20 screen passed with 20 unique
    # placements, every macro mobile, and every floorplan log clean.
    'dft68': ['PPAPLACE_MACRO_HALO=15'],
    # MOR1KX's native channels are PDN-dirty.  Its independently screened
    # recovery corpus uses the same uniform 15x15 halo for all 20 vectors.
    'mor1kx': ['PPAPLACE_MACRO_HALO=15'],
}

# These arguments control only the post-RTLMP implementation flow. Keep them
# separate from `fidelity_config_args`: that function defines the controlled
# 20-way macro-placement experiment and must continue to match the sealed
# production screen exactly.
FIDELITY_CIRCUIT_FLOW_ARGS = {
    # The screened Ethernet floorplan has 76.5% standard-cell utilization.
    # OpenROAD GPL rejects the design's native 0.60 density and reports 0.77
    # as the minimum feasible value, so use one fixed circuit-wide 0.80
    # downstream density for all 20 placements.
    'ethernet': ['PLACE_DENSITY=0.80'],
    # The uniform halo-15 MOR1KX screen has about 73.6% effective
    # standard-cell utilization. OpenROAD GPL rejects the native 0.60
    # density and reports 0.74 as the minimum feasible value. Keep one fixed
    # margin-bearing density across the controlled 20-way RTLMP sweep.
    'mor1kx': ['PLACE_DENSITY=0.80'],
}

# Configuration-local post-RTLMP implementation controls.  These are kept
# separate from the controlled macro-placement arguments above: they may
# constrain standard-cell implementation, but must never change the screened
# RTLMP weight vector or its macro coordinates.
FIDELITY_CONFIG_FLOW_ARGS = {
    'swerv': {
        # The canonical wirelength-300 macro placement is unique and mobile,
        # but its unconstrained repair_design pass inserted 71,392 buffers and
        # raised resized utilization to 108%, which is physically impossible
        # to legalize.  Pinned OpenROAD commit 8396d0866 parses
        # -max_utilization but RepairDesign.cc never consults overMaxArea(), so
        # that documented option cannot constrain this code path.  A 10,000um
        # wire limit still reached 91% utilization, while relaxed slew/cap
        # margins reached 83%; neither result was legalizable.  Bypass only
        # this pre-CTS standard-cell repair pass.  The exact screened RTLMP
        # macro placement and every downstream placement/signoff stage remain
        # mandatory and audited.  The original post-RTLMP default density of
        # 0.4567371255 then failed to converge (5,000 GPL iterations, 0.296
        # overflow), inflated detailed-place wirelength to 61.5 million um,
        # and produced a pathological 20,317-second GRT.  An isolated
        # placement certificate proved PLACE_DENSITY_LB_ADDON=0.67 retains
        # the exact 28-macro placement while producing a distinct converged
        # standard-cell placement (630 iterations, 0.11 overflow, 3.36
        # million um estimated wirelength) and a 592-second GRT.  Record and
        # audit that configuration-local recovery control explicitly.
        'wt_wl_300': [
            'SKIP_REPAIR_DESIGN=1',
            'PLACE_DENSITY_LB_ADDON=0.67',
        ],
    },
}


def fidelity_config_args(circuit, config):
    config_args = FIDELITY_CONFIG_ARG_OVERRIDES.get(
        circuit, {}).get(config, FIDELITY_CONFIG_ARGS[config])
    return [
        *config_args,
        *FIDELITY_CIRCUIT_BASELINE_ARGS.get(circuit, []),
    ]


def fidelity_flow_args(circuit, config=None):
    args = list(FIDELITY_CIRCUIT_FLOW_ARGS.get(circuit, []))
    if config is not None:
        args.extend(
            FIDELITY_CONFIG_FLOW_ARGS.get(circuit, {}).get(config, []))
    return args


RTLMP_DEFAULT_WEIGHTS = {
    'area_weight': 0.1,
    'wirelength_weight': 100.0,
    'boundary_weight': 50.0,
    'outline_weight': 100.0,
    'notch_weight': 10.0,
    'target_dead_space': 0.05,
}
RTLMP_ARG_TO_LOG_WEIGHT = {
    'RTLMP_AREA_WT': 'area_weight',
    'RTLMP_WIRELENGTH_WT': 'wirelength_weight',
    'RTLMP_BOUNDARY_WT': 'boundary_weight',
    'RTLMP_OUTLINE_WT': 'outline_weight',
    'RTLMP_NOTCH_WT': 'notch_weight',
    'RTLMP_DEAD_SPACE': 'target_dead_space',
}
COMPONENT_ONE_LINE = re.compile(
    r'^\s*-\s+(\S+)\s+\S+\s+\+\s+(PLACED|FIXED)\s+'
    r'\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+(\S+)')
COMPONENT_START = re.compile(r'^\s*-\s+(\S+)\s+\S+')
COMPONENT_PLACEMENT = re.compile(
    r'^\s*\+\s+(PLACED|FIXED)\s+'
    r'\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+(\S+)')
FIDELITY_REQUIRED = [
    'stages/3_5_place_dp.json', 'stages/4_1_cts.json',
    'stages/5_1_grt.json', 'stages/5_2_route.json',
    'stages/6_report.json', 'stage_times.tsv', 'flow.log', 'make_args.txt',
    'logs/1_1_yosys.log', 'logs/2_3_floorplan_macro.log',
    'logs/3_5_place_dp.log', 'logs/4_1_cts.log',
    'logs/5_1_grt.log', 'logs/5_2_route.log', 'logs/6_report.log',
    'final.def',
]


def fidelity_required_files(circuit, config=None):
    required = list(FIDELITY_REQUIRED)
    if fidelity_flow_args(circuit, config):
        required.append('flow_args.txt')
    return required


def valid_fidelity_flow_args(flow_log, circuit, config=None):
    expected_args = fidelity_flow_args(circuit, config)
    recognized_prefixes = (
        'PLACE_DENSITY=', 'PLACE_DENSITY_LB_ADDON=',
        'REPAIR_DESIGN_MAX_WIRE_LENGTH=',
        'REPAIR_DESIGN_MAX_UTILIZATION=', 'SKIP_REPAIR_DESIGN=')
    if any(not argument.startswith(recognized_prefixes)
           for argument in expected_args):
        return False

    expected_density = [
        float(argument.split('=', 1)[1])
        for argument in expected_args
        if argument.startswith('PLACE_DENSITY=')
    ]
    if len(expected_density) > 1:
        return False
    expected_density_addon = [
        float(argument.split('=', 1)[1])
        for argument in expected_args
        if argument.startswith('PLACE_DENSITY_LB_ADDON=')
    ]
    if (
        len(expected_density_addon) > 1
        or (expected_density and expected_density_addon)
    ):
        return False
    observed_density = []
    for match in re.finditer(
            r'(?m)^global_placement\b[^\n]*\s-density\s+([0-9.eE+-]+)',
            flow_log):
        try:
            observed_density.append(float(match.group(1)))
        except ValueError:
            return False
    if expected_density and (
        len(observed_density) != 1
        or not math.isclose(
            observed_density[0], expected_density[0],
            rel_tol=0.0, abs_tol=1e-12)
    ):
        return False
    if expected_density_addon:
        density_reports = []
        for match in re.finditer(
                r'(?m)^Placement density is\s+([0-9.eE+-]+),\s+'
                r'computed from PLACE_DENSITY_LB_ADDON\s+'
                r'([0-9.eE+-]+)\s+and lower bound\s+'
                r'([0-9.eE+-]+)\s*$', flow_log):
            try:
                density_reports.append(tuple(
                    float(match.group(index)) for index in (1, 2, 3)))
            except ValueError:
                return False
        matching_density_reports = [
            row for row in density_reports
            if math.isclose(
                row[1], expected_density_addon[0],
                rel_tol=0.0, abs_tol=1e-12)
        ]
        # macro_place.tcl may report its own internal density during the
        # floorplan stage, where downstream flow arguments are deliberately
        # excluded.  Bind the audit to the single report whose addon equals
        # the recorded post-RTLMP control and to the single explicit
        # standard-cell global_placement command.
        if len(matching_density_reports) != 1 or len(observed_density) != 1:
            return False
        computed_density, observed_addon, lower_bound = (
            matching_density_reports[0])
        if (
            not math.isfinite(lower_bound)
            or lower_bound < 0.0
            or lower_bound > 1.0
            or not math.isclose(
                observed_addon, expected_density_addon[0],
                rel_tol=0.0, abs_tol=1e-12)
            or not math.isclose(
                observed_density[0], computed_density,
                rel_tol=0.0, abs_tol=1e-12)
        ):
            return False

    expected_repair_cap = [
        float(argument.split('=', 1)[1])
        for argument in expected_args
        if argument.startswith('REPAIR_DESIGN_MAX_UTILIZATION=')
    ]
    if len(expected_repair_cap) > 1:
        return False
    observed_repair_cap = []
    for match in re.finditer(
            r'(?m)^repair_design\b[^\n]*\s-max_utilization\s+'
            r'([0-9.eE+-]+)', flow_log):
        try:
            observed_repair_cap.append(float(match.group(1)))
        except ValueError:
            return False
    if expected_repair_cap:
        if (
            len(observed_repair_cap) != 1
            or not math.isclose(
                observed_repair_cap[0], expected_repair_cap[0],
                rel_tol=0.0, abs_tol=1e-12)
        ):
            return False
    elif observed_repair_cap:
        # Never accept an unrecorded implementation cap merely because the
        # circuit otherwise has no fixed downstream arguments.
        return False

    expected_max_wire_length = [
        float(argument.split('=', 1)[1])
        for argument in expected_args
        if argument.startswith('REPAIR_DESIGN_MAX_WIRE_LENGTH=')
    ]
    if len(expected_max_wire_length) > 1:
        return False
    observed_max_wire_length = []
    for match in re.finditer(
            r'(?m)^repair_design\b[^\n]*\s-max_wire_length\s+'
            r'([0-9.eE+-]+)', flow_log):
        try:
            observed_max_wire_length.append(float(match.group(1)))
        except ValueError:
            return False
    if expected_max_wire_length:
        if (
            len(observed_max_wire_length) != 1
            or not math.isclose(
                observed_max_wire_length[0], expected_max_wire_length[0],
                rel_tol=0.0, abs_tol=1e-12)
        ):
            return False
    elif observed_max_wire_length:
        return False

    expected_skip_repair = [
        argument.split('=', 1)[1]
        for argument in expected_args
        if argument.startswith('SKIP_REPAIR_DESIGN=')
    ]
    if (
        len(expected_skip_repair) > 1
        or any(value != '1' for value in expected_skip_repair)
    ):
        return False
    skip_marker = 'Skipping pre-CTS repair_design by explicit request.'
    observed_skip_count = flow_log.count(skip_marker)
    if expected_skip_repair:
        if observed_skip_count != 1:
            return False
    elif observed_skip_count:
        return False
    return True


ANALYSIS_HASHED = [
    'per_placement_metrics.csv', 'per_circuit_correlations.csv',
    'manuscript_wns_comparison.csv', 'placement_collisions.csv',
    'summary.json',
    'manuscript_values.json', 'table_rank_corr.tex',
    'table_rank_corr_wns_wide.tex',
    'label_fidelity_correlations.png',
    'label_fidelity_correlations.pdf',
]
ANALYSIS_REQUIRED = ANALYSIS_HASHED + ['analysis_manifest.json']
CONGESTION_ANALYSIS_FILES = [
    'per_placement_congestion.csv',
    'per_circuit_congestion_summary.csv',
    'summary.json',
    'analysis_manifest.json',
]
PROVENANCE_REQUIRED = [
    'ppaplace_commit.txt', 'dreamplace_commit.txt', 'chipbench_commit.txt',
    'manuscript_ICCAD2026_Ruogu.tex',
    'attachment_3_label_fidelity_and_chipbench.md', 'source_sha256.txt',
    'workflow_sha256.txt', 'chipbench_flow_sha256.txt',
    'dreamplace_conda_explicit.txt', 'dreamplace_pip_freeze.txt',
    'analysis_python_environment.txt', 'toolchain_and_hardware.txt',
    'tool_binary_sha256.txt', 'dreamplace_install_sha256.txt',
    'environment_sha256.txt', 'working_tree.patch',
    'reproduction_instructions.md', 'workflow_sources.tar.gz',
    'provenance_index_sha256.txt',
]
PROVENANCE_WORKFLOW_PATHS = [
    'README.md',
    'requirements.txt',
    'setup.py',
    'configs/default.yaml',
    'ppaplace/__init__.py',
    'ppaplace/coopt.py',
    'ppaplace/data.py',
    'ppaplace/features.py',
    'ppaplace/legalize.py',
    'ppaplace/loss.py',
    'ppaplace/model.py',
    'ppaplace/refine.py',
    'scripts/generate_data.py',
    'scripts/grt_eval.sh',
    'scripts/train.py',
    'scripts/label_fidelity.sh',
    'scripts/prepare_chipbench_flow_overlay.py',
    'scripts/promote_fidelity_screen_base.py',
    'scripts/audit_promoted_fidelity_base.py',
    'scripts/analyze_label_fidelity.py',
    'scripts/analyze_fidelity_congestion.py',
    'scripts/audit_route_diagnostics.py',
    'scripts/analyze_swerv_repair_probes.py',
    'scripts/select_training_data.py',
    'scripts/verify_placement_diversity.py',
    'scripts/archive_training_defs.py',
    'scripts/audit_candidate_archives.py',
    'scripts/audit_candidate_position_tolerance.py',
    'scripts/audit_live_fidelity.py',
    'scripts/validate_fidelity_artifact.py',
    'scripts/seal_fidelity_artifact.py',
    'scripts/extend_shared_synthesis_log.py',
    'scripts/audit_live_training_labels.py',
    'scripts/audit_live_training_tensors.py',
    'scripts/seal_live_training_frontier.py',
    'scripts/freeze_training_snapshot.py',
    'scripts/certify_frozen_training_snapshot.py',
    'scripts/audit_reproduction.py',
    'scripts/refresh_provenance.py',
    'scripts/server/run-training-corpus',
    'scripts/server/run-training-labels',
    'scripts/server/run-training-label-lane-service',
    'scripts/server/monitor-training-label-tail',
    'scripts/server/run-label-fidelity-corpus',
    'scripts/server/ppaplace-label-fidelity-corpus.service',
    'scripts/server/ppaplace-fidelity-preflight-queue.service',
    'scripts/server/ppaplace-reproduction-watchdog.service',
    'scripts/server/ppaplace-reproduction-finalizer.service',
    'scripts/server/ppaplace-training-label-lane@.service',
    'scripts/server/ppaplace-training.slice',
    'scripts/server/chipbench-env.sh',
    'scripts/server/chipbench-make',
    'scripts/server/dreamplace-chipbench',
    'scripts/server/install-launchers.sh',
    'scripts/server/klayout-chipbench',
    'scripts/server/openroad-chipbench',
    'scripts/server/ppaplace-generate',
    'scripts/server/ppaplace-grt',
    'scripts/server/verify-toolchain.sh',
    'scripts/server/yosys-chipbench',
    'scripts/server/reproduction-status',
    'docs/SERVER_NATIVE_WORKFLOW.md',
    'scripts/server/screen-rtlmp-floorplans',
    'scripts/summarize_rtlmp_screen.py',
    'scripts/migrate_fidelity_screen_manifests.py',
    'scripts/server/run-reproduction-finalizer',
    'scripts/server/run-reproduction-watchdog',
    'scripts/server/run-content-integrity-backfill',
    'scripts/server/run-fidelity-preflight-queue',
    'scripts/server/run-swerv-repair-probes',
    'scripts/server/guard-swerv-wl300-timeout-extension.py',
    'scripts/server/run-mor1kx-halo15-b200-recovery',
    'scripts/server/ppaplace-mor1kx-halo15-b200-recovery.service',
    'scripts/server/run-mor1kx-certified-routing-handoff',
    'scripts/server/ppaplace-mor1kx-certified-routing-handoff.service',
    'tests/test_fidelity_position_identity.py',
    'tests/test_freeze_training_snapshot.py',
    'tests/test_certify_frozen_training_snapshot.py',
    'tests/test_mixed_size_features.py',
    'tests/test_training_position_identity.py',
]
PROVENANCE_INSTALLED_WRAPPERS = [
    'chipbench-env.sh',
    'chipbench-make',
    'dreamplace-chipbench',
    'klayout-chipbench',
    'openroad-chipbench',
    'ppaplace-generate',
    'ppaplace-grt',
    'reproduction-status',
    'run-training-corpus',
    'run-training-labels',
    'run-label-fidelity-corpus',
    'run-mor1kx-halo15-b200-recovery',
    'run-mor1kx-certified-routing-handoff',
    'run-reproduction-finalizer',
    'run-reproduction-watchdog',
    'yosys-chipbench',
]
PROVENANCE_INSTALLED_USER_UNITS = [
    'ppaplace-label-fidelity-corpus.service',
    'ppaplace-reproduction-finalizer.service',
    'ppaplace-reproduction-watchdog.service',
    'ppaplace-training-label-lane@.service',
    'ppaplace-training.slice',
    'ppaplace-mor1kx-halo15-b200-recovery.service',
    'ppaplace-mor1kx-certified-routing-handoff.service',
]
PROVENANCE_CHIPBENCH_PATHS = [
    'Makefile',
    'scripts/pre_macro_GPFlow.py',
    'designs/nangate45/bp_fe_top/config.mk',
    'designs/nangate45/bp_be_top/config.mk',
    'designs/nangate45/bp_be12/config.mk',
    'designs/nangate45/isa_npu/config.mk',
    'designs/nangate45/bp_multi_top/config.mk',
    'designs/nangate45/or1200/config.mk',
    'designs/nangate45/swerv_wrapper/config.mk',
    'designs/nangate45/swerv_wrapper43/config.mk',
    'designs/nangate45/vga_lcd/config.mk',
    'designs/nangate45/ethernet/config.mk',
    'designs/nangate45/dft68/config.mk',
    'designs/nangate45/mor1kx/config.mk',
    'designs/nangate45/ariane133/config.mk',
]
PINNED_COMMITS = {
    'ppaplace_commit.txt': 'b2b013e60080722c86eff2e392b36866c66062dc',
    'dreamplace_commit.txt': 'c022df96e4ae62962966d0b33ae81c4782363395',
    'chipbench_commit.txt': 'ea28bebab06977b348a74d3fd07275bb828ca68e',
}


def load_json(path):
    with open(path, encoding='utf-8') as stream:
        return json.load(stream)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256_list(path, base_dir):
    checked = 0
    names = []
    with open(path, encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            fields = line.rstrip('\n').split(None, 1)
            if len(fields) != 2:
                return False, checked, names
            expected, name = fields
            name = name.lstrip('*')
            names.append(name)
            target = name if os.path.isabs(name) else os.path.join(base_dir,
                                                                    name)
            if (not os.path.isfile(target)
                    or sha256(target) != expected.lower()):
                return False, checked, names
            checked += 1
    return checked > 0, checked, names


def verify_workflow_source_archive(directory):
    expected_hashes = {}
    with open(os.path.join(directory, 'workflow_sha256.txt'),
              encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            fields = line.rstrip('\n').split(None, 1)
            if len(fields) != 2:
                return False
            expected_hashes[fields[1].lstrip('*')] = fields[0].lower()
    archive_path = os.path.join(directory, 'workflow_sources.tar.gz')
    with tarfile.open(archive_path, 'r:gz') as archive:
        members = archive.getmembers()
        if (
            len(members) != len(PROVENANCE_WORKFLOW_PATHS)
            or set(member.name for member in members)
               != set(PROVENANCE_WORKFLOW_PATHS)
            or any(not member.isfile() for member in members)
            or set(expected_hashes) != set(PROVENANCE_WORKFLOW_PATHS)
        ):
            return False
        for member in members:
            stream = archive.extractfile(member)
            if stream is None:
                return False
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
            if digest.hexdigest() != expected_hashes[member.name]:
                return False
    return True


def finite_labels(sample):
    try:
        values = {
            key: float(sample[key])
            for key in ('WNS', 'TNS', 'Power', 'Area')
        }
    except (KeyError, TypeError, ValueError):
        return False
    return (all(math.isfinite(value) for value in values.values())
            and values['Power'] >= 0
            and values['Area'] > 0)


def source_training_labels(path):
    data = load_json(path)
    flow_error_count = data.get('globalroute__flow__errors__count')
    values = {
        'WNS': data.get('globalroute__timing__setup__ws'),
        'TNS': data.get('globalroute__timing__setup__tns'),
        'Power': data.get('globalroute__power__total'),
        'Area': data.get('globalroute__design__core__area'),
    }
    if (any(value is None or not math.isfinite(float(value))
            for value in values.values())
            or isinstance(flow_error_count, bool)
            or not isinstance(flow_error_count, (int, float))
            or not math.isfinite(float(flow_error_count))
            or float(flow_error_count) != 0.0
            or float(values['Power']) < 0
            or float(values['Area']) <= 0):
        raise ValueError(
            f'Missing/non-finite source label or nonzero flow error count '
            f'in {path}')
    return {key: float(value) for key, value in values.items()}


def expected_training_configs():
    """Reproduce generate_data.py's exact seed-42 sampling sequence."""
    import numpy as np

    rng = np.random.default_rng(42)
    rows = []
    for index in range(1000):
        macro_halo = int(rng.integers(0, 11))
        row = {
            'density_weight': float(10 ** rng.uniform(-5, -3)),
            'learning_rate': float(10 ** rng.uniform(-3, -1.5)),
            'gamma': float(rng.uniform(2.0, 10.0)),
            'target_density': float(rng.uniform(0.70, 0.90)),
            'stop_overflow': float(
                rng.choice([0.05, 0.07, 0.10, 0.15])),
            'random_seed': int(rng.integers(1, 100000)),
            'gp_noise_ratio': float(rng.uniform(0.01, 0.05)),
            'wirelength': str(
                rng.choice(['weighted_average', 'logsumexp'])),
            'macro_halo_x': macro_halo,
            'macro_halo_y': macro_halo,
            'iteration': int(rng.choice([800, 1000, 1200, 1500])),
            'config_id': f'cfg_{index:03d}',
        }
        rows.append(row)
    return rows


def def_all_coordinate_signature(path):
    digest = hashlib.sha256()
    component_count = 0
    in_components = False
    current_name = None

    def record(name, x_text, y_text, orientation):
        nonlocal component_count
        digest.update(
            f'{name}\0{int(x_text)}\0{int(y_text)}\0{orientation}\n'.encode())
        component_count += 1

    with open(path, encoding='utf-8', errors='replace') as stream:
        for line in stream:
            if line.startswith('COMPONENTS '):
                in_components = True
                continue
            if in_components and line.startswith('END COMPONENTS'):
                break
            if not in_components:
                continue
            one_line = COMPONENT_ONE_LINE.match(line)
            if one_line:
                name, _, x_text, y_text, orientation = one_line.groups()
                record(name, x_text, y_text, orientation)
                current_name = None
                continue
            start = COMPONENT_START.match(line)
            if start:
                current_name = start.group(1)
                continue
            placement = COMPONENT_PLACEMENT.match(line)
            if current_name is not None and placement:
                _, x_text, y_text, orientation = placement.groups()
                record(current_name, x_text, y_text, orientation)
                current_name = None
    if component_count == 0:
        raise ValueError(f'No placed components parsed from {path}')
    return digest.hexdigest(), component_count


def _fidelity_placement_metrics_from_records(
        def_path, circuit_data, records):
    names = circuit_data['_macro_names']
    macro_names = set(names)
    sizes = circuit_data['_sizes_def']
    x_min, y_min, x_max, y_max = circuit_data['_norm_bbox']
    if set(records) != macro_names:
        missing = sorted(macro_names - set(records))
        raise ValueError(
            f'{def_path}: missing {len(missing)} macro placements')

    placement_digest = hashlib.sha256()
    xy_digest = hashlib.sha256()
    for name in sorted(records):
        x_value, y_value, orientation, _ = records[name]
        placement_digest.update(
            f'{name}\0{x_value}\0{y_value}\0{orientation}\n'.encode())
        xy_digest.update(
            f'{name}\0{x_value}\0{y_value}\n'.encode())

    positions = []
    for index, name in enumerate(names):
        x_value, y_value, _, _ = records[name]
        center_x = x_value + float(sizes[index, 0]) / 2.0
        center_y = y_value + float(sizes[index, 1]) / 2.0
        positions.append((
            2.0 * (center_x - x_min) / (x_max - x_min) - 1.0,
            2.0 * (center_y - y_min) / (y_max - y_min) - 1.0,
        ))
    flattened = [value for position in positions for value in position]
    position_digest = hashlib.sha256(
        struct.pack(f'={len(flattened)}d', *flattened)).hexdigest()

    hpwl = 0.0
    for net in circuit_data['nets']:
        xs = [positions[index][0] + dx for index, dx, _ in net]
        ys = [positions[index][1] + dy for index, _, dy in net]
        if len(xs) >= 2:
            hpwl += max(xs) - min(xs) + max(ys) - min(ys)
    return {
        'macro_placement_sha256': placement_digest.hexdigest(),
        'macro_position_xy_sha256': xy_digest.hexdigest(),
        'macro_position_sha256': position_digest,
        'macro_hpwl': float(hpwl),
        'macro_records': records,
        'macro_positions_normalized': positions,
    }


def fidelity_placement_metrics(def_path, circuit_data):
    macro_names = set(circuit_data['_macro_names'])
    records = {}
    current_name = None
    with open(def_path, encoding='utf-8', errors='replace') as stream:
        for line in stream:
            one_line = COMPONENT_ONE_LINE.match(line)
            if one_line:
                name, status, x_text, y_text, orientation = one_line.groups()
                if name in macro_names:
                    records[name] = (
                        int(x_text), int(y_text), orientation, status)
                current_name = None
                continue
            start = COMPONENT_START.match(line)
            if start:
                current_name = start.group(1)
                continue
            placement = COMPONENT_PLACEMENT.match(line)
            if current_name in macro_names and placement:
                status, x_text, y_text, orientation = placement.groups()
                records[current_name] = (
                    int(x_text), int(y_text), orientation, status)
                current_name = None
    return _fidelity_placement_metrics_from_records(
        def_path, circuit_data, records)


def def_all_and_fidelity_placement_metrics(def_path, circuit_data):
    """Compute both DEF identities in one file pass.

    Training DEF component records contain both the full placement identity
    and the macro-only identity. Parse each record once so the live audit does
    not repeat all regex and text-decoding work on very large DEFs.
    """
    all_digest = hashlib.sha256()
    component_count = 0
    in_components = False
    current_name = None

    macro_names = set(circuit_data['_macro_names'])
    macro_records = {}

    def record(name, status, x_text, y_text, orientation):
        nonlocal component_count
        all_digest.update(
            f'{name}\0{int(x_text)}\0{int(y_text)}\0{orientation}\n'.encode())
        component_count += 1
        if name in macro_names:
            macro_records[name] = (
                int(x_text), int(y_text), orientation, status)

    with open(def_path, encoding='utf-8', errors='replace') as stream:
        for line in stream:
            if line.startswith('COMPONENTS '):
                in_components = True
                continue
            if in_components and line.startswith('END COMPONENTS'):
                break
            if not in_components:
                continue
            one_line = COMPONENT_ONE_LINE.match(line)
            if one_line:
                name, status, x_text, y_text, orientation = one_line.groups()
                record(name, status, x_text, y_text, orientation)
                current_name = None
                continue
            start = COMPONENT_START.match(line)
            if start:
                current_name = start.group(1)
                continue
            placement = COMPONENT_PLACEMENT.match(line)
            if current_name is not None and placement:
                status, x_text, y_text, orientation = placement.groups()
                record(
                    current_name, status, x_text, y_text, orientation)
                current_name = None

    if component_count == 0:
        raise ValueError(f'No placed components parsed from {def_path}')
    macro_metrics = _fidelity_placement_metrics_from_records(
        def_path, circuit_data, macro_records)
    return (all_digest.hexdigest(), component_count), macro_metrics


def load_fidelity_circuit_data(circuit):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from ppaplace.data import load_chipbench_circuit

    candidates = [circuit]
    if circuit == 'swerv':
        candidates.extend(['swerv_wrapper', 'swerv_wrapper43'])
    benchmark_root = os.path.expanduser(
        '~/opt/ChiPBench/dataset/data')
    benchmark_dir = next((
        os.path.join(benchmark_root, name)
        for name in candidates
        if os.path.isdir(os.path.join(benchmark_root, name))
    ), None)
    if benchmark_dir is None:
        raise FileNotFoundError(
            f'No ChiPBench benchmark directory for {circuit}')
    return load_chipbench_circuit(benchmark_dir, use_reference=False)


def fidelity_placement_rows_match_defs(root, placements):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from ppaplace.data import load_chipbench_circuit

    benchmark_root = os.path.expanduser(
        '~/opt/ChiPBench/dataset/data')
    circuit_data = {}
    for row in placements:
        circuit = row.get('circuit')
        if circuit not in FIDELITY_CIRCUITS:
            return False
        if circuit not in circuit_data:
            candidates = [circuit]
            if circuit == 'swerv':
                candidates.extend(['swerv_wrapper', 'swerv_wrapper43'])
            benchmark_dir = next((
                os.path.join(benchmark_root, candidate)
                for candidate in candidates
                if os.path.isdir(os.path.join(benchmark_root, candidate))
            ), None)
            if benchmark_dir is None:
                return False
            circuit_data[circuit] = load_chipbench_circuit(
                benchmark_dir, use_reference=False)
        config = row.get('config')
        if config not in FIDELITY_CONFIGS:
            return False
        def_path = os.path.join(
            root, 'label_fidelity', 'raw', circuit, config, 'final.def')
        expected = fidelity_placement_metrics(
            def_path, circuit_data[circuit])
        if (
            row.get('macro_placement_sha256')
            != expected['macro_placement_sha256']
            or row.get('macro_position_sha256')
            != expected['macro_position_sha256']
        ):
            return False
        try:
            observed_hpwl = float(row.get('macro_hpwl'))
        except (TypeError, ValueError):
            return False
        if (
            not math.isfinite(observed_hpwl)
            or not math.isclose(
                observed_hpwl, expected['macro_hpwl'],
                rel_tol=0.0, abs_tol=1e-12)
        ):
            return False
    return True


def valid_fidelity_timing(path):
    expected = ['floorplan', 'prects', 'cts', 'grt', 'drt', 'finish']
    with open(path, encoding='utf-8') as stream:
        rows = [line.rstrip('\n').split('\t') for line in stream if line.strip()]
    if not rows or rows[0] != ['stage', 'start_epoch', 'end_epoch', 'seconds']:
        return False
    if [row[0] for row in rows[1:]] != expected:
        return False
    for row in rows[1:]:
        if len(row) != 4:
            return False
        start, end, seconds = map(int, row[1:])
        if end < start or seconds != end - start:
            return False
    return True


def valid_fidelity_stage_labels(config_root):
    stage_prefixes = {
        'stages/3_5_place_dp.json': 'detailedplace',
        'stages/4_1_cts.json': 'cts',
        'stages/5_1_grt.json': 'globalroute',
        'stages/6_report.json': 'finish',
    }
    for relative_path, prefix in stage_prefixes.items():
        data = load_json(os.path.join(config_root, relative_path))
        values = {
            'WNS': data.get(f'{prefix}__timing__setup__ws'),
            'TNS': data.get(f'{prefix}__timing__setup__tns'),
            'Power': data.get(f'{prefix}__power__total'),
            'Area': data.get(f'{prefix}__design__core__area'),
        }
        flow_error_count = data.get(f'{prefix}__flow__errors__count')
        if any(value is None or not math.isfinite(float(value))
               for value in values.values()):
            return False
        if (
            isinstance(flow_error_count, bool)
            or not isinstance(flow_error_count, (int, float))
            or not math.isfinite(float(flow_error_count))
            or float(flow_error_count) != 0.0
        ):
            return False
        if float(values['Power']) < 0 or float(values['Area']) <= 0:
            return False
    detailed_route = load_json(os.path.join(
        config_root, 'stages', '5_2_route.json'))
    drc = detailed_route.get('detailedroute__route__drc_errors')
    flow_error_count = detailed_route.get(
        'detailedroute__flow__errors__count')
    return (drc is not None and math.isfinite(float(drc))
            and float(drc) >= 0
            and not isinstance(flow_error_count, bool)
            and isinstance(flow_error_count, (int, float))
            and math.isfinite(float(flow_error_count))
            and float(flow_error_count) == 0.0)


FIDELITY_FATAL_FLOW_LOG_PATTERNS = (
    re.compile(r'\[(?:ERROR|FATAL)(?:\s|\])'),
    re.compile(r'\bcommand failed:', re.IGNORECASE),
    re.compile(r'^\s*make(?:\[\d+\])?: \*\*\*', re.MULTILINE),
    re.compile(r'^\s*Traceback \(most recent call last\):', re.MULTILINE),
    re.compile(r'\bSegmentation fault\b', re.IGNORECASE),
    re.compile(r'\bOut of memory\b', re.IGNORECASE),
)


def fidelity_flow_error_markers(flow_log):
    """Return fatal tool/driver markers, excluding ordinary DRT DRC text."""
    return [
        {
            'line_number': line_number,
            'text': line,
        }
        for line_number, line in enumerate(flow_log.splitlines(), start=1)
        if any(pattern.search(line)
               for pattern in FIDELITY_FATAL_FLOW_LOG_PATTERNS)
    ]


def valid_fidelity_shared_floorplan_base(
        circuit_root, circuit, verify_hashes=True):
    """Verify the sealed invariant 2_1/2_2 floorplan used by routed flows."""
    root = os.path.join(circuit_root, '_shared_floorplan_base')
    required = {
        '2_1_floorplan.odb',
        '2_1_floorplan.sdc',
        '2_2_floorplan_io.odb',
        'floorplan_base.log',
        'stage_times.tsv',
    }
    try:
        manifest = load_json(os.path.join(root, 'base_manifest.json'))
        files = manifest.get('files', {})
        if (
            manifest.get('status') != 'success'
            or manifest.get('scope') != 'shared_floorplan_base'
            or manifest.get('circuit') != circuit
            or manifest.get('flow_variant')
                != 'fidelity_shared_floorplan_base'
            or set(files) != required
        ):
            return False
        for name, metadata in files.items():
            path = os.path.join(root, name)
            if (
                not os.path.isfile(path)
                or os.path.getsize(path) != metadata.get('bytes')
                or (
                    verify_hashes
                    and sha256(path) != metadata.get('sha256')
                )
            ):
                return False
        with open(os.path.join(root, 'floorplan_base.log'),
                  encoding='utf-8') as stream:
            base_log = stream.read()
        if (
            fidelity_flow_error_markers(base_log)
            or base_log.count(
                'Running floorplan.tcl, stage 2_1_floorplan') != 1
            or base_log.count(
                'Running io_placement_random.tcl, '
                'stage 2_2_floorplan_io') != 1
        ):
            return False
        with open(os.path.join(root, 'stage_times.tsv'),
                  encoding='utf-8') as stream:
            timing_rows = [
                line.rstrip('\n').split('\t')
                for line in stream if line.strip()
            ]
        return (
            len(timing_rows) == 2
            and timing_rows[0]
                == ['stage', 'start_epoch', 'end_epoch', 'seconds']
            and timing_rows[1][0] == 'floorplan_base'
            and len(timing_rows[1]) == 4
            and all(value.isdigit() for value in timing_rows[1][1:])
            and int(timing_rows[1][2]) >= int(timing_rows[1][1])
            and int(timing_rows[1][3])
                == int(timing_rows[1][2]) - int(timing_rows[1][1])
        )
    except Exception:
        return False


def valid_fidelity_flow_log(
        flow_log, circuit, config, shared_floorplan_base=False):
    floorplan_start = f'[{circuit}/{config}] floorplan -> floorplan'
    direct_floorplan = 'Running floorplan.tcl, stage 2_1_floorplan'
    macro_floorplan = 'Running macro_place.tcl, stage 2_3_floorplan_macro'
    stage_markers = [
        floorplan_start,
        macro_floorplan,
        f'[{circuit}/{config}] prects -> do-place',
        'Running global_place.tcl, stage 3_3_place_gp',
        'Running detail_place.tcl, stage 3_5_place_dp',
        f'[{circuit}/{config}] cts -> do-cts',
        'Running cts.tcl, stage 4_1_cts',
        f'[{circuit}/{config}] grt -> do-grt',
        'Running global_route.tcl, stage 5_1_grt',
        f'[{circuit}/{config}] drt -> route',
        'Running detail_route.tcl, stage 5_2_route',
        f'[{circuit}/{config}] finish -> do-finish',
        'Running final_report.tcl, stage 6_report',
    ]
    direct_floorplan_count = flow_log.count(direct_floorplan)
    if (
        fidelity_flow_error_markers(flow_log)
        or direct_floorplan_count not in (0, 1)
        or (
            direct_floorplan_count == 0
            and not shared_floorplan_base
        )
        or any(flow_log.count(marker) != 1 for marker in stage_markers)
    ):
        return False
    if direct_floorplan_count == 1:
        stage_markers.insert(1, direct_floorplan)
    return [flow_log.index(marker) for marker in stage_markers] == sorted(
        flow_log.index(marker) for marker in stage_markers)


def valid_rtlmp_effective_weights(path, circuit, config):
    expected = dict(RTLMP_DEFAULT_WEIGHTS)
    expected_halo = None
    for argument in fidelity_config_args(circuit, config):
        name, value = argument.split('=', 1)
        if name in RTLMP_ARG_TO_LOG_WEIGHT:
            expected[RTLMP_ARG_TO_LOG_WEIGHT[name]] = float(value)
        elif name == 'PPAPLACE_MACRO_HALO':
            expected_halo = float(value)
        elif name == 'PPAPLACE_MACRO_CHANNEL':
            # The channel affects placement blockages but is not printed by
            # rtl_macro_placer. Its recorded/effective translation is covered
            # by the workflow source and manifest argument checks.
            float(value)
        else:
            return False
    with open(path, encoding='utf-8') as stream:
        command_lines = [
            line for line in stream if 'rtl_macro_placer ' in line
        ]
    if len(command_lines) != 1:
        return False
    values = {
        name: float(value)
        for name, value in re.findall(
            r'-(area_weight|wirelength_weight|boundary_weight|'
            r'outline_weight|notch_weight|target_dead_space)\s+(\S+)',
            command_lines[0])
    }
    halo_match = re.search(
        r'-halo_width\s+(\S+).*?-halo_height\s+(\S+)',
        command_lines[0])
    return (
        set(values) == set(expected)
        and all(math.isclose(values[name], expected[name],
                             rel_tol=0.0, abs_tol=1e-12)
                for name in expected)
        and (
            expected_halo is None
            or (
                halo_match is not None
                and math.isclose(
                    float(halo_match.group(1)), expected_halo,
                    rel_tol=0.0, abs_tol=1e-12)
                and math.isclose(
                    float(halo_match.group(2)), expected_halo,
                    rel_tol=0.0, abs_tol=1e-12)
            )
        )
    )


def synthesis_log_matches_shared(manifest, shared_files):
    """Require a routed configuration to use the sealed synthesis log."""
    config_hash = manifest.get('files', {}).get(
        'logs/1_1_yosys.log', {}).get('sha256')
    shared_hash = shared_files.get(
        '1_1_yosys.log', {}).get('sha256')
    return (
        isinstance(config_hash, str)
        and len(config_hash) == 64
        and config_hash == shared_hash
    )


def stage_metric(data, prefixes, suffix):
    for prefix in prefixes:
        value = data.get(f'{prefix}__{suffix}')
        if value is not None:
            return float(value)
    return None


def _analysis_rows_match_sources(root, placements):
    """Verify every exported analysis value against its raw flow artifacts."""
    numeric_suffixes = {
        'wns': 'timing__setup__ws',
        'tns': 'timing__setup__tns',
        'power': 'power__total',
        'area': 'design__core__area',
    }
    stage_specs = {
        'prects': ('3_5_place_dp.json', ['detailedplace', 'globalplace']),
        'cts': ('4_1_cts.json', ['cts']),
        'grt': ('5_1_grt.json', ['globalroute']),
        'drt': ('6_report.json', ['finish']),
    }
    timing_stages = ['floorplan', 'prects', 'cts', 'grt', 'drt', 'finish']
    for row in placements:
        circuit, config = row.get('circuit'), row.get('config')
        if circuit not in FIDELITY_CIRCUITS or config not in FIDELITY_CONFIGS:
            return False
        config_root = os.path.join(
            root, 'label_fidelity', 'raw', circuit, config)
        expected = {}
        stage_data = {}
        for stage, (filename, prefixes) in stage_specs.items():
            data = load_json(os.path.join(config_root, 'stages', filename))
            stage_data[stage] = data
            for name, suffix in numeric_suffixes.items():
                expected[f'{stage}_{name}'] = stage_metric(
                    data, prefixes, suffix)
        expected['place_wirelength_estimated'] = stage_metric(
            stage_data['prects'], ['detailedplace'],
            'route__wirelength__estimated')
        expected['drt_setup_violations'] = stage_metric(
            stage_data['drt'], ['finish'],
            'timing__drv__setup_violation_count')
        detailed_route = load_json(os.path.join(
            config_root, 'stages', '5_2_route.json'))
        drc = detailed_route.get('detailedroute__route__drc_errors')
        expected['drt_drc_errors'] = (
            float(drc) if drc is not None else None)

        timing_path = os.path.join(config_root, 'stage_times.tsv')
        if not valid_fidelity_timing(timing_path):
            return False
        with open(timing_path, newline='', encoding='utf-8') as stream:
            times = {
                timing['stage']: float(timing['seconds'])
                for timing in csv.DictReader(stream, delimiter='\t')
            }
        cumulative = 0.0
        for stage in timing_stages:
            cumulative += times[stage]
            expected[f'{stage}_cumulative_hours'] = cumulative / 3600.0

        for key, source_value in expected.items():
            csv_value = row.get(key)
            if source_value is None:
                if csv_value not in (None, ''):
                    return False
                continue
            try:
                parsed = float(csv_value)
            except (TypeError, ValueError):
                return False
            if (not math.isfinite(parsed)
                    or not math.isclose(parsed, source_value,
                                        rel_tol=0.0, abs_tol=1e-12)):
                return False
        for key in ('macro_position_sha256', 'macro_placement_sha256'):
            value = row.get(key)
            try:
                valid_hash = len(value) == 64 and int(value, 16) >= 0
            except (TypeError, ValueError):
                valid_hash = False
            if not valid_hash:
                return False
        if row.get('final_def_sha256') != sha256(
                os.path.join(config_root, 'final.def')):
            return False
    return True


def analysis_rows_match_sources(root, placements):
    try:
        return _analysis_rows_match_sources(root, placements)
    except (OSError, ValueError, KeyError, csv.Error):
        return False


def average_ranks(values):
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(indexed):
        end = start + 1
        while end < len(indexed) and indexed[end][1] == indexed[start][1]:
            end += 1
        average = (start + 1 + end) / 2.0
        for index in range(start, end):
            ranks[indexed[index][0]] = average
        start = end
    return ranks


def spearman_from_values(first, second):
    if len(first) != len(second) or len(first) < 3:
        return None
    try:
        first = [float(value) for value in first]
        second = [float(value) for value in second]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in first + second):
        return None
    first_ranks = average_ranks(first)
    second_ranks = average_ranks(second)
    first_mean = sum(first_ranks) / len(first_ranks)
    second_mean = sum(second_ranks) / len(second_ranks)
    covariance = sum(
        (left - first_mean) * (right - second_mean)
        for left, right in zip(first_ranks, second_ranks))
    first_norm = math.sqrt(sum(
        (value - first_mean) ** 2 for value in first_ranks))
    second_norm = math.sqrt(sum(
        (value - second_mean) ** 2 for value in second_ranks))
    if first_norm == 0.0 or second_norm == 0.0:
        return None
    return covariance / (first_norm * second_norm)


def correlations_match_placement_rows(placements, correlations):
    stage_sources = {
        'HPWL': ('macro_hpwl', 'macro_hpwl'),
        'Pre-CTS STA': ('prects_wns', 'prects_tns'),
        'Post CTS': ('cts_wns', 'cts_tns'),
        'Post GRT': ('grt_wns', 'grt_tns'),
    }
    correlations_by_pair = {
        (row.get('circuit'), row.get('stage')): row
        for row in correlations
    }
    for circuit in FIDELITY_CIRCUITS:
        circuit_rows = [
            row for row in placements if row.get('circuit') == circuit
        ]
        if len(circuit_rows) != len(FIDELITY_CONFIGS):
            return False
        for stage, (wns_source, tns_source) in stage_sources.items():
            output = correlations_by_pair.get((circuit, stage))
            if output is None:
                return False
            for source, target, result_key in (
                    (wns_source, 'drt_wns', 'rho_wns'),
                    (tns_source, 'drt_tns', 'rho_tns')):
                expected = spearman_from_values(
                    [row.get(source) for row in circuit_rows],
                    [row.get(target) for row in circuit_rows])
                try:
                    observed = float(output[result_key])
                except (KeyError, TypeError, ValueError):
                    return False
                if (expected is None or not math.isfinite(observed)
                        or not math.isclose(observed, expected,
                                            rel_tol=0.0, abs_tol=1e-12)):
                    return False
    return True


def valid_analysis_manifest(root, directory, manifest, verify_hashes):
    manifest_files = manifest.get('files', {})
    valid = (
        manifest.get('status') == 'success'
        and manifest.get('artifact_root')
           == os.path.join(root, 'label_fidelity', 'raw')
        and manifest.get('bootstrap_requested') == 1000
        and manifest.get('bootstrap_seed') == 42
        and manifest.get('expected_files') == ANALYSIS_HASHED
        and set(manifest_files) == set(ANALYSIS_HASHED)
    )
    if valid:
        for name in ANALYSIS_HASHED:
            path = os.path.join(directory, name)
            metadata = manifest_files[name]
            if (not os.path.isfile(path)
                    or os.path.getsize(path) != metadata.get('bytes')
                    or (verify_hashes
                        and sha256(path) != metadata.get('sha256'))):
                valid = False
                break
    return valid


def finite_close(observed, expected, tolerance=1e-12):
    try:
        observed = float(observed)
        expected = float(expected)
    except (TypeError, ValueError):
        return False
    return (
        math.isfinite(observed)
        and math.isfinite(expected)
        and math.isclose(
            observed, expected, rel_tol=0.0, abs_tol=tolerance)
    )


def analysis_summary_matches_rows(summary, placements, correlations):
    completeness = summary.get('completeness', {})
    metadata_exact = (
        summary.get('expected_circuits') == FIDELITY_CIRCUITS
        and summary.get('expected_configs_per_circuit')
           == len(FIDELITY_CONFIGS)
        and summary.get('expected_placements')
           == len(FIDELITY_CIRCUITS) * len(FIDELITY_CONFIGS)
        and summary.get('bootstrap_requested') == 1000
        and summary.get('bootstrap_seed') == 42
        and set(completeness) == set(FIDELITY_CIRCUITS)
        and all(
            completeness[circuit].get('successful')
            == len(FIDELITY_CONFIGS)
            and completeness[circuit].get('missing') == []
            for circuit in FIDELITY_CIRCUITS
        )
    )
    if not metadata_exact:
        return False

    expected_counts = {
        'unique_final_def_counts': {
            circuit: len({
                row.get('final_def_sha256')
                for row in placements if row.get('circuit') == circuit
            })
            for circuit in FIDELITY_CIRCUITS
        },
        'unique_macro_placement_counts': {
            circuit: len({
                row.get('macro_placement_sha256')
                for row in placements if row.get('circuit') == circuit
            })
            for circuit in FIDELITY_CIRCUITS
        },
        'unique_macro_position_counts': {
            circuit: len({
                row.get('macro_position_sha256')
                for row in placements if row.get('circuit') == circuit
            })
            for circuit in FIDELITY_CIRCUITS
        },
    }
    if any(summary.get(key) != value
           for key, value in expected_counts.items()):
        return False
    expected_duplicates = {
        circuit: len(FIDELITY_CONFIGS)
        - expected_counts['unique_macro_placement_counts'][circuit]
        for circuit in FIDELITY_CIRCUITS
    }
    if summary.get('duplicate_configuration_counts') != expected_duplicates:
        return False

    averages = summary.get('average_correlations', {})
    for stage in MANUSCRIPT_WNS_REFERENCE:
        stage_rows = [
            row for row in correlations if row.get('stage') == stage
        ]
        if len(stage_rows) != len(FIDELITY_CIRCUITS):
            return False
        for metric in ('rho_wns', 'rho_tns'):
            expected = sum(float(row[metric]) for row in stage_rows) / len(
                stage_rows)
            if not finite_close(
                    averages.get(stage, {}).get(metric), expected):
                return False

    runtime_sources = {
        'HPWL': 'floorplan_cumulative_hours',
        'Pre-CTS STA': 'prects_cumulative_hours',
        'Post CTS': 'cts_cumulative_hours',
        'Post GRT': 'grt_cumulative_hours',
        'Post DRT': 'finish_cumulative_hours',
    }
    runtimes = summary.get('average_cumulative_runtime_hours', {})
    for stage, key in runtime_sources.items():
        try:
            values = [float(row[key]) for row in placements]
        except (KeyError, TypeError, ValueError):
            return False
        if (
            not values
            or not all(math.isfinite(value) for value in values)
            or not finite_close(runtimes.get(stage),
                                sum(values) / len(values))
        ):
            return False
    return True


def manuscript_outputs_match_analysis(
        manuscript_rows, manuscript_fieldnames, manuscript_values,
        summary, correlations):
    expected_fields = [
        'stage', 'circuit', 'manuscript_rho_wns',
        'reproduced_rho_wns', 'delta',
    ]
    if (
        manuscript_fieldnames != expected_fields
        or len(manuscript_rows)
           != len(MANUSCRIPT_WNS_REFERENCE) * len(FIDELITY_CIRCUITS)
        or {
            (row.get('stage'), row.get('circuit'))
            for row in manuscript_rows
        } != {
            (stage, circuit)
            for stage in MANUSCRIPT_WNS_REFERENCE
            for circuit in FIDELITY_CIRCUITS
        }
    ):
        return False
    correlations_by_pair = {
        (row.get('stage'), row.get('circuit')): row
        for row in correlations
    }
    for row in manuscript_rows:
        stage, circuit = row.get('stage'), row.get('circuit')
        if (
            stage not in MANUSCRIPT_WNS_REFERENCE
            or circuit not in FIDELITY_CIRCUITS
        ):
            return False
        reference = MANUSCRIPT_WNS_REFERENCE[stage][
            FIDELITY_CIRCUITS.index(circuit)]
        source = correlations_by_pair.get((stage, circuit))
        if source is None:
            return False
        reproduced = source.get('rho_wns')
        if (
            not finite_close(row.get('manuscript_rho_wns'), reference)
            or not finite_close(row.get('reproduced_rho_wns'), reproduced)
            or not finite_close(
                row.get('delta'), float(reproduced) - reference)
        ):
            return False

    expected_values = {
        'RHO_CI_LOW': summary['bootstrap']['Post GRT']['wns']['ci95_low'],
        'RHO_CI_HIGH': summary['bootstrap']['Post GRT']['wns']['ci95_high'],
        'POST_GRT_AVG_RHO_WNS':
            summary['average_correlations']['Post GRT']['rho_wns'],
        'POST_GRT_AVG_RHO_TNS':
            summary['average_correlations']['Post GRT']['rho_tns'],
        'POST_GRT_AVG_HOURS':
            summary['average_cumulative_runtime_hours']['Post GRT'],
        'POST_DRT_AVG_HOURS':
            summary['average_cumulative_runtime_hours']['Post DRT'],
    }
    return (
        set(manuscript_values) == set(expected_values)
        and all(finite_close(manuscript_values[key], value)
                for key, value in expected_values.items())
    )


def manuscript_numeric_values_reproduced(summary, correlations):
    """Require generated Table 1 numbers to reproduce displayed values.

    ``manuscript_outputs_match_analysis`` validates the comparison artifact
    and generated substitution values, but deliberately records deltas. It
    does not establish that those deltas are small. This separate gate uses
    the display precision of the manuscript table so a final audit cannot
    pass merely because a mismatch was calculated consistently.
    """
    correlations_by_pair = {
        (row.get('stage'), row.get('circuit')): row
        for row in correlations
    }
    expected_pairs = {
        (stage, circuit)
        for stage in MANUSCRIPT_WNS_REFERENCE
        for circuit in FIDELITY_CIRCUITS
    }
    if set(correlations_by_pair) != expected_pairs:
        return False
    for stage, references in MANUSCRIPT_WNS_REFERENCE.items():
        for circuit, reference in zip(FIDELITY_CIRCUITS, references):
            reproduced = correlations_by_pair[(stage, circuit)].get('rho_wns')
            if (
                isinstance(reproduced, bool)
                or not isinstance(reproduced, (int, float))
                or not math.isfinite(reproduced)
                or abs(float(reproduced) - reference) > 0.005
            ):
                return False

    runtimes = summary.get('average_cumulative_runtime_hours', {})
    if set(runtimes) != set(MANUSCRIPT_RUNTIME_REFERENCE):
        return False
    for stage, requirement in MANUSCRIPT_RUNTIME_REFERENCE.items():
        value = runtimes.get(stage)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            return False
        if requirement[0] == 'lt':
            if not value < requirement[1]:
                return False
        elif abs(float(value) - requirement[1]) > requirement[2]:
            return False
    return True


def placement_collision_csv_matches_rows(
        placements, collision_rows, collision_fieldnames):
    expected_fields = [
        'circuit', 'configuration_count', 'configs',
        'macro_placement_sha256', 'macro_position_hash_count',
        'final_def_hash_count', 'final_def_sha256s',
    ]
    if collision_fieldnames != expected_fields:
        return False
    expected = []
    for circuit in FIDELITY_CIRCUITS:
        grouped = {}
        for row in placements:
            if row.get('circuit') == circuit:
                grouped.setdefault(
                    row.get('macro_placement_sha256'), []).append(row)
        for macro_hash, members in sorted(grouped.items()):
            if len(members) < 2:
                continue
            expected.append({
                'circuit': circuit,
                'configuration_count': str(len(members)),
                'configs': ';'.join(sorted(
                    row.get('config') for row in members)),
                'macro_placement_sha256': macro_hash,
                'macro_position_hash_count': str(len({
                    row.get('macro_position_sha256') for row in members
                })),
                'final_def_hash_count': str(len({
                    row.get('final_def_sha256') for row in members
                })),
                'final_def_sha256s': ';'.join(sorted({
                    row.get('final_def_sha256') for row in members
                })),
            })
    return collision_rows == expected


def selected_csv_matches_manifest(fieldnames, csv_rows, samples):
    expected_fields = [
        'selection_rank', 'config_index', 'config_id',
        'WNS', 'TNS', 'Power', 'Area', 'def_file', 'label_file',
    ]
    if fieldnames != expected_fields or len(csv_rows) != len(samples):
        return False
    for csv_row, sample in zip(csv_rows, samples):
        try:
            if (
                int(csv_row['selection_rank']) != sample['selection_rank']
                or int(csv_row['config_index']) != sample['config_index']
                or csv_row['config_id'] != sample['config_id']
                or csv_row['def_file'] != sample['def_file']
                or csv_row['label_file'] != sample['label_file']
                or any(float(csv_row[key]) != float(sample[key])
                       for key in ('WNS', 'TNS', 'Power', 'Area'))
                or not finite_labels(csv_row)
            ):
                return False
        except (KeyError, TypeError, ValueError):
            return False
    return True


def training_selection_accounting(
        selected, samples, configs_by_id, config_ids,
        extra_config_ids, extra_labels_valid, macro_positions_by_id):
    selected_ids = [row.get('config_id') for row in samples]
    pruned_def_names = selected.get('pruned_unselected_defs', [])
    pruned_archive_names = selected.get('pruned_candidate_archives', [])
    pruned_ids = [
        name[:-len('_final.def')]
        for name in pruned_def_names
        if isinstance(name, str) and name.endswith('_final.def')
    ] + [
        name[:-len('_final.def.zst')]
        for name in pruned_archive_names
        if isinstance(name, str) and name.endswith('_final.def.zst')
    ]
    valid_ids = selected_ids + extra_config_ids
    ordered_valid_ids = sorted(
        valid_ids,
        key=lambda config_id: int(config_id.split('_')[1])
        if isinstance(config_id, str) and '_' in config_id else 10**9)
    expected_selected_ids = []
    seen_macro_hashes = set()
    try:
        for config_id in ordered_valid_ids:
            macro_hash = macro_positions_by_id[config_id]
            if not isinstance(macro_hash, str) or len(macro_hash) != 64:
                raise ValueError(config_id)
            if macro_hash in seen_macro_hashes:
                continue
            seen_macro_hashes.add(macro_hash)
            expected_selected_ids.append(config_id)
            if len(expected_selected_ids) == 500:
                break
        expected_extra_ids = (
            set(valid_ids) - set(expected_selected_ids))
        first_500 = (
            selected.get('valid_candidate_count') == len(valid_ids)
            and selected.get('valid_unique_macro_candidate_count')
                == len({
                    macro_positions_by_id[config_id]
                    for config_id in valid_ids
                })
            and selected.get('duplicate_macro_candidate_count')
                == len(valid_ids) - len({
                    macro_positions_by_id[config_id]
                    for config_id in valid_ids
                })
            and selected.get('extra_count') == len(extra_config_ids)
            and extra_labels_valid
            and all(config_id in configs_by_id for config_id in valid_ids)
            and len(valid_ids) == len(set(valid_ids))
            and selected_ids == expected_selected_ids
            and set(extra_config_ids) == expected_extra_ids
        )
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        first_500 = False
    return {
        'selection_rule': selected.get('selection_rule') == (
            'ascending config index; first N valid model-input '
            'macro-position-distinct DEF + post-GRT label pairs'),
        'first_500_valid_configurations': first_500,
        'all_1000_generation_ids_accounted_after_pruning': (
            selected.get('pruned_unselected_def_count')
            == len(pruned_def_names)
            and selected.get('pruned_candidate_archive_count')
            == len(pruned_archive_names)
            and len(selected_ids) + len(pruned_ids) == 1000
            and set(selected_ids + pruned_ids) == set(config_ids)
            and len(selected_ids + pruned_ids)
            == len(set(selected_ids + pruned_ids))
        ),
    }


def audit_frozen_training_certificate(root, verify_hashes, errors):
    """Verify the immutable exact-5,000 content/tensor certificate."""
    result = {'passed': False}
    try:
        repo_root = os.path.abspath(os.path.join(
            os.path.dirname(__file__), '..'))
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from scripts.certify_frozen_training_snapshot import (
            ARTIFACT_INVENTORY_NAME,
            snapshot_contract,
            validate_artifact_hash_inventory,
            validate_reports,
        )

        audit_root = os.path.join(
            root, 'training_data', 'audit_snapshots')
        snapshot_path = os.path.realpath(os.path.join(
            audit_root, FINAL_TRAINING_SNAPSHOT_NAME))
        pointer_path = os.path.realpath(os.path.join(
            audit_root, FINAL_TRAINING_POINTER_NAME))
        certificate_root = os.path.realpath(os.path.join(
            audit_root, FINAL_TRAINING_CERTIFICATE_NAME))
        certificate_path = os.path.join(
            certificate_root, 'certificate.json')
        expected_counts = {
            circuit: 500 for circuit in TRAINING_CIRCUITS
        }

        contract = snapshot_contract(pointer_path)
        certificate = load_json(certificate_path)
        expected_signatures = contract['expected_signatures']
        content_reports = {
            circuit: os.path.join(
                certificate_root, 'content', f'{circuit}.json')
            for circuit in TRAINING_CIRCUITS
        }
        tensor_report = os.path.join(certificate_root, 'tensor.json')
        validate_reports(contract, content_reports, tensor_report)
        artifact_inventory_path = os.path.join(
            certificate_root, ARTIFACT_INVENTORY_NAME)
        artifact_inventory = validate_artifact_hash_inventory(
            contract, artifact_inventory_path,
            verify_hashes=verify_hashes)

        expected_report_paths = {
            'tensor.json',
            ARTIFACT_INVENTORY_NAME,
            'logs/tensor.log',
            *(
                f'content/{circuit}.json'
                for circuit in TRAINING_CIRCUITS
            ),
            *(
                f'logs/content_{circuit}.log'
                for circuit in TRAINING_CIRCUITS
            ),
        }
        reports = certificate.get('reports', {})
        report_inventory_exact = (
            isinstance(reports, dict)
            and set(reports) == expected_report_paths
        )
        report_metadata_valid = report_inventory_exact
        report_hashes_valid = report_inventory_exact
        if report_inventory_exact:
            for relative_path, metadata in reports.items():
                path = os.path.realpath(os.path.join(
                    certificate_root, relative_path))
                if (
                    os.path.commonpath([certificate_root, path])
                        != certificate_root
                    or not os.path.isfile(path)
                    or not isinstance(metadata, dict)
                    or os.path.getsize(path) != metadata.get('bytes')
                    or re.fullmatch(
                        r'[0-9a-f]{64}',
                        str(metadata.get('sha256', ''))) is None
                ):
                    report_metadata_valid = False
                    report_hashes_valid = False
                    continue
                if (
                    verify_hashes
                    and sha256(path) != metadata.get('sha256')
                ):
                    report_hashes_valid = False

        actual_files = set()
        actual_directories = set()
        tree_has_no_symlinks = True
        certificate_files_read_only = True
        certificate_directories_read_only = True
        for directory, directory_names, file_names in os.walk(
                certificate_root, followlinks=False):
            if os.path.islink(directory):
                tree_has_no_symlinks = False
            relative_directory = os.path.relpath(
                directory, certificate_root)
            if relative_directory != '.':
                actual_directories.add(relative_directory.replace(
                    os.sep, '/'))
            if (
                stat.S_IMODE(os.stat(directory).st_mode) != 0o555
            ):
                certificate_directories_read_only = False
            for name in directory_names:
                if os.path.islink(os.path.join(directory, name)):
                    tree_has_no_symlinks = False
            for name in file_names:
                path = os.path.join(directory, name)
                if os.path.islink(path):
                    tree_has_no_symlinks = False
                actual_files.add(os.path.relpath(
                    path, certificate_root).replace(os.sep, '/'))
                if stat.S_IMODE(os.stat(path).st_mode) != 0o444:
                    certificate_files_read_only = False

        manifest = contract['manifest']
        manifest_circuits = manifest.get('circuits', {})
        pointer = contract['pointer']
        checks = {
            'fixed_final_artifact_paths': (
                str(contract['pointer_path'].resolve()) == pointer_path
                and str(contract['snapshot_root'].resolve())
                    == snapshot_path
                and os.path.isdir(certificate_root)),
            'exact_5000_pointer_contract': (
                contract['expected_counts'] == expected_counts
                and pointer.get('total_pair_count') == 5000
                and set(expected_signatures) == set(TRAINING_CIRCUITS)),
            'exact_5000_snapshot_manifest_contract': (
                manifest.get('total_pair_count') == 5000
                and set(manifest_circuits) == set(TRAINING_CIRCUITS)
                and all(
                    manifest_circuits[circuit].get('count') == 500
                    and manifest_circuits[circuit].get(
                        'filename_sha256')
                        == expected_signatures[circuit]
                    for circuit in TRAINING_CIRCUITS
                )),
            'all_10000_artifacts_remain_hard_linked': (
                contract['hardlink_count'] == 10000
                and contract['snapshot_bytes'] > 0
                and certificate.get('hard_linked_artifact_count')
                    == contract['hardlink_count']
                and certificate.get('hard_linked_artifact_bytes')
                    == contract['snapshot_bytes']),
            'certificate_identity_and_status': (
                certificate.get('schema_version') == 2
                and certificate.get('passed') is True
                and certificate.get('status')
                    == 'frozen_content_and_tensor_certified'
                and certificate.get('total_pair_count') == 5000
                and certificate.get('expected_counts')
                    == expected_counts
                and certificate.get('expected_signatures')
                    == expected_signatures),
            'certificate_points_to_fixed_snapshot': (
                os.path.realpath(certificate.get('pointer_path', ''))
                    == pointer_path
                and os.path.realpath(certificate.get('snapshot_root', ''))
                    == snapshot_path),
            'certificate_pointer_and_manifest_hashes_valid': (
                certificate.get('pointer_sha256')
                    == sha256(pointer_path)
                and certificate.get('snapshot_manifest_sha256')
                    == sha256(contract['manifest_path'])),
            'snapshot_artifact_content_hashes_valid': (
                certificate.get('artifact_inventory_sha256')
                    == sha256(artifact_inventory_path)
                and certificate.get('snapshot_artifact_content_sha256')
                    == artifact_inventory['aggregate_sha256']
                and artifact_inventory['artifact_count'] == 10000
                and artifact_inventory['artifact_bytes']
                    == contract['snapshot_bytes']
                and (
                    not verify_hashes
                    or artifact_inventory['hashes_recomputed'])),
            'all_certificate_generation_checks_passed': (
                set(certificate.get('checks', {}))
                    == EXPECTED_FROZEN_CERTIFICATE_CHECKS
                and all(certificate.get('checks', {}).values())),
            'content_and_tensor_reports_exact_and_passed': True,
            'certificate_report_inventory_exact':
                report_inventory_exact,
            'certificate_report_metadata_valid':
                report_metadata_valid,
            'certificate_report_hashes_valid':
                report_hashes_valid,
            'certificate_tree_inventory_exact': (
                actual_files
                    == expected_report_paths | {'certificate.json'}
                and actual_directories == {'content', 'logs'}),
            'certificate_tree_has_no_symlinks':
                tree_has_no_symlinks,
            'certificate_files_read_only':
                certificate_files_read_only,
            'certificate_directories_read_only':
                certificate_directories_read_only,
        }
        result.update({
            'snapshot_path': snapshot_path,
            'pointer_path': pointer_path,
            'certificate_path': certificate_path,
            'certificate_sha256': sha256(certificate_path),
            'total_pair_count': certificate.get('total_pair_count'),
            'expected_counts': expected_counts,
            'artifact_inventory': artifact_inventory,
            'checks': checks,
        })
        result['passed'] = all(checks.values())
    except Exception as exc:
        result['exception'] = f'{type(exc).__name__}: {exc}'
    if not result['passed']:
        errors.append('training_snapshot')
    return result


def audit_training(root, verify_hashes, errors):
    results = {}
    for circuit in TRAINING_CIRCUITS:
        directory = os.path.join(root, 'training_data', circuit)
        item = {'passed': False}
        results[circuit] = item
        try:
            generation = load_json(os.path.join(
                directory, 'generation_complete.json'))
            diversity = load_json(os.path.join(
                directory, 'diversity_report.json'))
            selected = load_json(os.path.join(
                directory, 'selected_manifest.json'))
            configs = load_json(os.path.join(directory, 'configs.json'))
            generation_status = load_json(os.path.join(
                directory, 'generation_status.json'))
            samples = selected['samples']
            config_ids = [f'cfg_{index:03d}' for index in range(1000)]
            configs_by_id = {
                row.get('config_id'): row for row in configs
            }
            diversity_rows = diversity.get('samples', [])
            diversity_by_id = {
                row.get('config_id'): row for row in diversity_rows
            }
            selected_coordinate_hashes = [
                diversity_by_id.get(row.get('config_id'), {}).get(
                    'all_coordinate_sha256')
                for row in samples
            ]
            selected_macro_coordinate_hashes = [
                diversity_by_id.get(row.get('config_id'), {}).get(
                    'macro_coordinate_sha256')
                for row in samples
            ]
            macro_positions_by_id = {
                config_id: row.get('macro_position_xy_sha256')
                for config_id, row in diversity_by_id.items()
            }
            selected_macro_position_hashes = [
                row.get('macro_position_xy_sha256') for row in samples
            ]
            sampling_checks = diversity.get('sampling_checks', {})
            content_integrity_checks = diversity.get(
                'content_integrity_checks', {})
            def_names = sorted(name for name in os.listdir(directory)
                               if name.startswith('cfg_')
                               and name.endswith('_final.def'))
            archive_names = sorted(
                name for name in os.listdir(directory)
                if name.startswith('cfg_') and name.endswith(
                    '_final.def.zst'))
            grt_dir = os.path.join(directory, 'grt_jsons')
            label_names = sorted(name for name in os.listdir(grt_dir)
                                 if name.endswith('_grt.json'))
            with open(os.path.join(directory, 'selected_labels.csv'),
                      newline='', encoding='utf-8') as stream:
                csv_reader = csv.DictReader(stream)
                csv_rows = list(csv_reader)
                csv_fieldnames = csv_reader.fieldnames
            extras_dir = os.path.join(directory, 'grt_extras')
            extra_label_names = sorted(
                name for name in os.listdir(extras_dir)
                if name.endswith('_grt.json')
            ) if os.path.isdir(extras_dir) else []
            extra_config_ids = [
                name[:-len('_final_grt.json')]
                for name in extra_label_names
            ]
            extra_labels_valid = True
            for name in extra_label_names:
                try:
                    source_training_labels(os.path.join(extras_dir, name))
                except Exception:
                    extra_labels_valid = False
            selection_checks = training_selection_accounting(
                selected, samples, configs_by_id, config_ids,
                extra_config_ids, extra_labels_valid,
                macro_positions_by_id)
            reported_selected_mobility = selected.get(
                'selected_individual_macro_mobility', {})
            reported_label_content = selected.get(
                'selected_label_content', {})
            checks = {
                'selection_manifest_sealed': (
                    selected.get('status') == 'sealed'
                    and selected.get('selection_sealed') is True),
                'generation_identity': (
                    generation.get('circuit') == circuit
                    and generation.get('sampled_configurations') == 1000
                    and generation.get('dreamplace_successes') == 1000
                    and generation.get('master_seed') == 42
                    and generation.get('requested_target') == 0),
                'exact_config_ids': (
                    len(configs) == 1000
                    and [row.get('config_id') for row in configs]
                    == config_ids
                    and len(configs_by_id) == 1000),
                'configs_reproduce_seed_42_sampler_exactly': (
                    configs == expected_training_configs()),
                'all_generation_statuses_success': (
                    set(generation_status) == set(config_ids)
                    and all(row.get('status') == 'success'
                            for row in generation_status.values())),
                'diversity_passed': diversity.get('passed') is True,
                'diversity_checked_all_1000': (
                    diversity.get('checked_files') == 1000),
                'diversity_sampling_checks': (
                    EXPECTED_SAMPLING_CHECKS.issubset(sampling_checks)
                    and all(sampling_checks[key]
                            for key in EXPECTED_SAMPLING_CHECKS)),
                'diversity_content_integrity_checks': (
                    EXPECTED_TRAINING_CONTENT_CHECKS.issubset(
                        content_integrity_checks)
                    and all(content_integrity_checks[key]
                            for key in EXPECTED_TRAINING_CONTENT_CHECKS)),
                'diversity_coordinate_coverage': (
                    len(diversity_rows) == 1000
                    and set(diversity_by_id) == set(config_ids)
                    and diversity.get(
                        'unique_all_component_placements') == 1000
                    and diversity.get('full_unique_fraction') == 1.0
                    and diversity.get('macro_unique_fraction', 0) >= 0.95
                    and diversity.get(
                        'macro_position_unique_fraction', 0) >= 0.95
                    and all(
                        isinstance(row.get(
                            'macro_position_xy_sha256'), str)
                        and len(row['macro_position_xy_sha256']) == 64
                        and isinstance(row.get('macro_positions_xy'), dict)
                        and len(row['macro_positions_xy'])
                            == row.get('macro_count')
                        for row in diversity_rows)
                    and diversity.get(
                        'material_macro_fraction_vs_first', 0) >= 0.90
                    and diversity.get('fixed_coordinate_macro_count') == 0
                    and diversity.get(
                        'minimum_individual_macro_unique_fraction', 0)
                        >= 0.25
                    and diversity.get(
                        'minimum_individual_macro_span_core_diagonal_fraction',
                        0) >= 0.05),
                'selected_count': selected.get('selected_count') == 500,
                'selected_target': selected.get('target') == 500,
                'selected_mobility_gate_passed': (
                    reported_selected_mobility.get('passed') is True
                    and reported_selected_mobility.get(
                        'fixed_coordinate_macro_count') == 0
                    and reported_selected_mobility.get(
                        'minimum_unique_position_fraction', 0) >= 0.25
                    and reported_selected_mobility.get(
                        'minimum_span_core_diagonal_fraction', 0) >= 0.05),
                'selected_label_content_gate_passed': (
                    reported_label_content.get('passed') is True
                    and reported_label_content.get('sample_count') == 500
                    and reported_label_content.get(
                        'core_area_fixed') is True
                    and reported_label_content.get(
                        'ppa_vectors_not_collapsed') is True
                    and reported_label_content.get(
                        'individual_ppa_fields_not_collapsed') is True),
                **selection_checks,
                'manifest_sample_count': len(samples) == 500,
                'selection_ranks': (
                    [row.get('selection_rank') for row in samples]
                    == list(range(500))),
                'sample_id_indices_match': all(
                    row.get('config_id')
                    == f"cfg_{row.get('config_index'):03d}"
                    for row in samples
                    if isinstance(row.get('config_index'), int)
                ) and all(
                    isinstance(row.get('config_index'), int)
                    for row in samples),
                'ascending_config_indices': (
                    [row.get('config_index') for row in samples]
                    == sorted(row.get('config_index') for row in samples)),
                'unique_config_ids': len({row['config_id'] for row in samples})
                                     == 500,
                'selected_hyperparameters_match_configs': all(
                    row.get('hyperparameters')
                    == configs_by_id.get(row.get('config_id'))
                    for row in samples),
                'selected_coordinate_identities_unique': (
                    len(selected_coordinate_hashes) == 500
                    and None not in selected_coordinate_hashes
                    and len(set(selected_coordinate_hashes)) == 500),
                'selected_macro_coordinate_identities_unique': (
                    len(selected_macro_coordinate_hashes) == 500
                    and None not in selected_macro_coordinate_hashes
                    and len(set(selected_macro_coordinate_hashes)) == 500
                    and all(
                        row.get('macro_coordinate_sha256')
                        == diversity_by_id.get(
                            row.get('config_id'), {}).get(
                                'macro_coordinate_sha256')
                        for row in samples)),
                'selected_model_input_macro_positions_unique': (
                    len(selected_macro_position_hashes) == 500
                    and None not in selected_macro_position_hashes
                    and len(set(selected_macro_position_hashes)) == 500
                    and all(
                        row.get('macro_position_xy_sha256')
                        == macro_positions_by_id.get(row.get('config_id'))
                        for row in samples)),
                'unique_def_hashes': len({row.get('def_sha256')
                                          for row in samples}) == 500,
                'canonical_sample_paths': all(
                    row.get('def_file')
                    == f"{row.get('config_id')}_final.def"
                    and row.get('label_file')
                    == f"grt_jsons/{row.get('config_id')}_final_grt.json"
                    for row in samples),
                'final_def_count': (
                    len(def_names) == 500
                    and all(isinstance(row.get('def_file'), str)
                            for row in samples)
                    and def_names
                    == sorted(row.get('def_file') for row in samples)),
                'candidate_archives_removed': not archive_names,
                'grt_json_count': (
                    len(label_names) == 500
                    and all(isinstance(row.get('label_file'), str)
                            for row in samples)
                    and label_names == sorted(
                        os.path.basename(row.get('label_file'))
                        for row in samples)),
                'finite_labels': all(finite_labels(row) for row in samples),
                'area_fixed_within_circuit': (
                    len({float(row['Area']) for row in samples}) == 1),
                'ppa_label_vectors_not_collapsed': (
                    len({
                        (float(row['WNS']), float(row['TNS']),
                         float(row['Power']))
                        for row in samples
                    }) > 1),
                'individual_ppa_label_fields_not_collapsed': all(
                    len({float(row[key]) for row in samples}) > 1
                    for key in ('WNS', 'TNS', 'Power')),
                'selected_csv_rows': selected_csv_matches_manifest(
                    csv_fieldnames, csv_rows, samples),
            }
            file_checks = True
            hash_checks = True
            source_label_checks = True
            coordinate_checks = True
            recomputed_coordinate_hashes = []
            recomputed_macro_coordinate_hashes = []
            recomputed_macro_position_hashes = []
            model_input_tensor_hashes = []
            model_input_shapes_valid = True
            model_input_tensors_finite = True
            model_forward_nodes = []
            model_forward_spatials = []
            repo_root = os.path.abspath(os.path.join(
                os.path.dirname(__file__), '..'))
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from ppaplace.data import (
                load_chipbench_circuit,
                parse_placement_state,
            )
            from ppaplace.features import (
                MIXED_SIZE_SPATIAL_CHANNELS,
                MIXED_SIZE_SPATIAL_REPRESENTATION,
                compute_mixed_size_spatial_grid,
                compute_node_features,
            )
            from scripts.analyze_label_fidelity import (
                POSITION_IDENTITY_TOLERANCE,
                tolerant_position_group_count,
            )
            from scripts.audit_candidate_position_tolerance import (
                tolerant_placement_groups,
            )
            import numpy as np
            circuit_data = load_chipbench_circuit(
                os.path.expanduser(
                    '~/opt/ChiPBench/dataset/data/'
                    + circuit),
                use_reference=False)
            expected_component_count = len(
                circuit_data['_component_names'])
            expected_macro_count = len(circuit_data['_macro_names'])
            expected_standard_cell_count = int(
                (~circuit_data['_component_is_macro']).sum())
            expected_full_net_count = int(
                circuit_data['_full_net_count'])
            expected_full_net_pin_count = len(
                circuit_data['_full_net_ids'])
            spatial_channel_hashes = {
                name: [] for name in MIXED_SIZE_SPATIAL_CHANNELS
            }
            spatial_tensors_bounded = True
            every_spatial_channel_nonzero = True
            mixed_size_inventory_valid = (
                expected_component_count
                    == expected_macro_count
                    + expected_standard_cell_count
                and expected_macro_count > 0
                and expected_standard_cell_count > 0
                and expected_full_net_count > 0
                and expected_full_net_pin_count
                    >= 2 * expected_full_net_count)
            macro_def_fixed_record_counts = []
            selected_macro_position_history = {
                name: [] for name in circuit_data['_macro_names']
            }
            selected_macro_normalized_position_history = {
                name: [] for name in circuit_data['_macro_names']
            }
            selected_macro_normalized_placements = []
            for row in samples:
                def_path = os.path.join(directory, row['def_file'])
                label_path = os.path.join(directory, row['label_file'])
                if not (os.path.isfile(def_path)
                        and os.path.getsize(def_path) == row.get('def_bytes')
                        and os.path.isfile(label_path)
                        and os.path.getsize(label_path)
                            == row.get('label_bytes')):
                    file_checks = False
                    continue
                try:
                    source_labels = source_training_labels(label_path)
                    if any(float(row[key]) != source_labels[key]
                           for key in source_labels):
                        source_label_checks = False
                except Exception:
                    source_label_checks = False
                try:
                    coordinate_hash, component_count = (
                        def_all_coordinate_signature(def_path))
                    macro_metrics = fidelity_placement_metrics(
                        def_path, circuit_data)
                    macro_coordinate_hash = macro_metrics[
                        'macro_placement_sha256']
                    macro_position_hash = macro_metrics[
                        'macro_position_xy_sha256']
                    placement = parse_placement_state(
                        def_path, circuit_data)
                    positions = placement['macro_positions']
                    node_features = compute_node_features(
                        positions, placement['macro_sizes'],
                        placement['macro_nets'])
                    spatial_grid = compute_mixed_size_spatial_grid(
                        placement)
                    if (
                        placement['component_positions'].shape
                            != (expected_component_count, 2)
                        or placement['component_sizes'].shape
                            != (expected_component_count, 2)
                        or len(placement['component_statuses'])
                            != expected_component_count
                        or len(placement['pin_positions'])
                            != expected_full_net_pin_count
                        or len(placement['pin_net_ids'])
                            != expected_full_net_pin_count
                        or placement['net_count']
                            != expected_full_net_count
                    ):
                        mixed_size_inventory_valid = False
                    macro_def_fixed_record_counts.append(int(
                        placement['macro_def_fixed_record_count']))
                    expected_node_shape = (
                        len(circuit_data['_macro_names']), 8)
                    if (
                        node_features.shape != expected_node_shape
                        or spatial_grid.shape != (5, 64, 64)
                    ):
                        model_input_shapes_valid = False
                    if (
                        not np.isfinite(node_features).all()
                        or not np.isfinite(spatial_grid).all()
                    ):
                        model_input_tensors_finite = False
                    if (
                        not np.all(spatial_grid >= 0.0)
                        or not np.all(spatial_grid <= 1.0)
                    ):
                        spatial_tensors_bounded = False
                    for channel, channel_name in enumerate(
                            MIXED_SIZE_SPATIAL_CHANNELS):
                        if not np.any(spatial_grid[channel] != 0.0):
                            every_spatial_channel_nonzero = False
                        spatial_channel_hashes[channel_name].append(
                            hashlib.sha256(
                                np.ascontiguousarray(
                                    spatial_grid[channel]).tobytes()
                            ).hexdigest())
                    model_input_digest = hashlib.sha256()
                    model_input_digest.update(
                        np.ascontiguousarray(node_features).tobytes())
                    model_input_digest.update(
                        np.ascontiguousarray(spatial_grid).tobytes())
                    model_input_tensor_hashes.append(
                        model_input_digest.hexdigest())
                    if len(model_forward_nodes) < 2:
                        model_forward_nodes.append(node_features)
                        model_forward_spatials.append(spatial_grid)
                    for macro_name, record in macro_metrics[
                            'macro_records'].items():
                        selected_macro_position_history[macro_name].append(
                            (record[0], record[1]))
                    normalized_positions = [
                        tuple(position) for position in macro_metrics[
                            'macro_positions_normalized']
                    ]
                    selected_macro_normalized_placements.append(
                        normalized_positions)
                    for macro_name, position in zip(
                            circuit_data['_macro_names'],
                            normalized_positions):
                        selected_macro_normalized_position_history[
                            macro_name].append(position)
                    diversity_row = diversity_by_id[row['config_id']]
                    recomputed_coordinate_hashes.append(coordinate_hash)
                    recomputed_macro_coordinate_hashes.append(
                        macro_coordinate_hash)
                    recomputed_macro_position_hashes.append(
                        macro_position_hash)
                    if (
                        coordinate_hash
                        != diversity_row.get('all_coordinate_sha256')
                        or macro_coordinate_hash
                        != diversity_row.get('macro_coordinate_sha256')
                        or macro_coordinate_hash
                        != row.get('macro_coordinate_sha256')
                        or macro_position_hash
                        != row.get('macro_position_xy_sha256')
                        or macro_position_hash
                        != macro_positions_by_id.get(row['config_id'])
                        or component_count
                        != diversity_row.get('component_count')
                    ):
                        coordinate_checks = False
                except Exception:
                    coordinate_checks = False
                if verify_hashes:
                    if (sha256(def_path) != row['def_sha256']
                            or sha256(label_path) != row['label_sha256']):
                        hash_checks = False
            checks['all_files_present'] = file_checks
            checks['manifest_hashes'] = hash_checks
            checks['manifest_labels_match_source_json'] = source_label_checks
            checks['retained_def_coordinates_match_diversity_report'] = (
                coordinate_checks
                and len(recomputed_coordinate_hashes) == 500)
            checks['retained_def_coordinate_identities_unique'] = (
                len(recomputed_coordinate_hashes) == 500
                and len(set(recomputed_coordinate_hashes)) == 500)
            checks['retained_macro_coordinate_identities_unique'] = (
                len(recomputed_macro_coordinate_hashes) == 500
                and len(set(recomputed_macro_coordinate_hashes)) == 500)
            checks['retained_model_input_macro_positions_unique'] = (
                len(recomputed_macro_position_hashes) == 500
                and len(set(recomputed_macro_position_hashes)) == 500)
            checks['model_input_tensor_shapes_valid'] = (
                model_input_shapes_valid
                and len(model_input_tensor_hashes) == 500)
            checks['model_input_tensors_finite'] = (
                model_input_tensors_finite
                and len(model_input_tensor_hashes) == 500)
            checks['model_input_tensors_unique'] = (
                len(model_input_tensor_hashes) == 500
                and len(set(model_input_tensor_hashes)) == 500)
            checks['spatial_tensors_bounded_zero_one'] = (
                spatial_tensors_bounded
                and len(model_input_tensor_hashes) == 500)
            checks['complete_mixed_size_inventory'] = (
                mixed_size_inventory_valid
                and len(model_input_tensor_hashes) == 500)
            checks['macro_def_constraint_statuses_parsed'] = (
                len(macro_def_fixed_record_counts) == 500
                and all(
                    0 <= count <= expected_macro_count
                    for count in macro_def_fixed_record_counts))
            checks['all_macros_fixed_in_label_handoff'] = (
                len(macro_def_fixed_record_counts) == 500
                and all(
                    count == expected_macro_count
                    for count in macro_def_fixed_record_counts))
            checks['every_spatial_channel_nonzero_per_sample'] = (
                every_spatial_channel_nonzero
                and all(
                    len(hashes) == 500
                    for hashes in spatial_channel_hashes.values()))
            checks['spatial_channels_not_collapsed'] = all(
                len(hashes) == 500 and len(set(hashes)) > 1
                for hashes in spatial_channel_hashes.values())
            checks['standard_cell_density_grids_unique'] = (
                len(spatial_channel_hashes[
                    'standard_cell_density']) == 500
                and len(set(spatial_channel_hashes[
                    'standard_cell_density'])) == 500)
            model_forward_valid = False
            try:
                import torch
                from ppaplace.model import PPAPredictor

                torch.manual_seed(0)
                model = PPAPredictor()
                model.eval()
                with torch.no_grad():
                    predictions = model(
                        torch.tensor(
                            np.stack(model_forward_nodes),
                            dtype=torch.float32),
                        torch.tensor(
                            circuit_data['edge_index'],
                            dtype=torch.long),
                        torch.tensor(
                            np.stack(model_forward_spatials),
                            dtype=torch.float32),
                        torch.tensor(
                            circuit_data['edge_weights'],
                            dtype=torch.float32),
                    )
                model_forward_valid = (
                    tuple(predictions.shape) == (2, 4)
                    and bool(torch.isfinite(predictions).all()))
            except Exception:
                model_forward_valid = False
            checks['production_model_forward_valid'] = model_forward_valid
            selected_mobility = {}
            x0, y0, x1, y1 = circuit_data['_norm_bbox']
            core_diagonal = math.hypot(x1 - x0, y1 - y0)
            for macro_name, positions in (
                    selected_macro_position_history.items()):
                if not positions:
                    selected_mobility[macro_name] = {
                        'unique_position_count': 0,
                        'unique_position_fraction': 0.0,
                        'span_core_diagonal_fraction': 0.0,
                    }
                    continue
                xs = [position[0] for position in positions]
                ys = [position[1] for position in positions]
                selected_mobility[macro_name] = {
                    'unique_position_count': len(set(positions)),
                    'unique_position_fraction':
                        len(set(positions)) / len(positions),
                    'span_core_diagonal_fraction': (
                        math.hypot(max(xs) - min(xs), max(ys) - min(ys))
                        / core_diagonal if core_diagonal else 0.0),
                }
            checks['every_selected_macro_moves'] = all(
                row['unique_position_count'] > 1
                for row in selected_mobility.values())
            checks['selected_individual_macro_diversity'] = all(
                row['unique_position_fraction'] >= 0.25
                and row['span_core_diagonal_fraction'] >= 0.05
                for row in selected_mobility.values())
            selected_tolerant_mobility = {}
            for macro_name, positions in (
                    selected_macro_normalized_position_history.items()):
                if not positions:
                    selected_tolerant_mobility[macro_name] = {
                        'tolerant_unique_position_count': 0,
                        'tolerant_unique_position_fraction': 0.0,
                        'normalized_position_span': 0.0,
                    }
                    continue
                tolerant_unique_count = tolerant_position_group_count(
                    positions,
                    tolerance=POSITION_IDENTITY_TOLERANCE)
                xs = [position[0] for position in positions]
                ys = [position[1] for position in positions]
                selected_tolerant_mobility[macro_name] = {
                    'tolerant_unique_position_count':
                        tolerant_unique_count,
                    'tolerant_unique_position_fraction': (
                        tolerant_unique_count / len(positions)),
                    'normalized_position_span': math.hypot(
                        max(xs) - min(xs), max(ys) - min(ys)),
                }
            tolerant_placement_group_count = 0
            tolerance_aware_duplicate_model_input_groups = []
            if (
                len(selected_macro_normalized_placements) == 500
                and len(samples) == 500
            ):
                (
                    tolerant_placement_group_count,
                    tolerance_aware_duplicate_model_input_groups,
                ) = tolerant_placement_groups(
                    [row['config_id'] for row in samples],
                    selected_macro_normalized_placements,
                    POSITION_IDENTITY_TOLERANCE)
            checks['retained_model_inputs_unique_tolerance_aware'] = (
                tolerant_placement_group_count == 500
                and not tolerance_aware_duplicate_model_input_groups)
            checks['every_selected_macro_moves_tolerance_aware'] = all(
                row['tolerant_unique_position_count'] > 1
                for row in selected_tolerant_mobility.values())
            checks['selected_individual_macro_tolerant_diversity'] = all(
                row['tolerant_unique_position_fraction'] >= 0.25
                and row['normalized_position_span'] >= 0.05
                for row in selected_tolerant_mobility.values())
            checks['selected_mobility_manifest_matches_retained_defs'] = (
                set(reported_selected_mobility.get('macros', {}))
                    == set(selected_mobility)
                and all(
                    reported_selected_mobility['macros'][name]
                    == selected_mobility[name]
                    for name in selected_mobility))
            expected_area = (
                (x1 - x0) * (y1 - y0)
                / float(circuit_data['_def_units']) ** 2)
            checks['area_matches_benchmark_core'] = all(
                math.isclose(
                    float(row['Area']), expected_area,
                    # ChiPBench reports the full row-based core footprint;
                    # the lightweight DEF loader's ROW extent omits one row
                    # height, so use a tight geometry sanity tolerance.
                    rel_tol=0.01, abs_tol=1e-6)
                for row in samples)
            label_unique_counts = {
                key: len({float(row[key]) for row in samples})
                for key in ('WNS', 'TNS', 'Power', 'Area')
            }
            checks['selected_label_content_manifest_matches_samples'] = (
                reported_label_content.get('unique_counts')
                    == label_unique_counts
                and reported_label_content.get('unique_ppa_vector_count')
                    == len({
                        (float(row['WNS']), float(row['TNS']),
                         float(row['Power']))
                        for row in samples
                    })
                and reported_label_content.get(
                    'individual_ppa_fields_not_collapsed')
                    == all(
                        label_unique_counts[key] > 1
                        for key in ('WNS', 'TNS', 'Power')))
            item.update({
                'generation': generation,
                'diversity_summary': {
                    key: diversity.get(key) for key in [
                        'checked_files', 'unique_all_component_placements',
                        'unique_macro_placements',
                        'unique_macro_position_placements',
                        'material_macro_fraction_vs_first',
                        'minimum_individual_macro_unique_fraction',
                        'minimum_individual_macro_span_core_diagonal_fraction',
                        'fixed_coordinate_macro_count', 'passed']},
                'selected_label_unique_counts': label_unique_counts,
                'selected_individual_macro_mobility': selected_mobility,
                'selected_tolerance_aware_macro_mobility':
                    selected_tolerant_mobility,
                'position_identity_tolerance':
                    POSITION_IDENTITY_TOLERANCE,
                'tolerance_aware_model_input_group_count':
                    tolerant_placement_group_count,
                'tolerance_aware_duplicate_model_input_groups':
                    tolerance_aware_duplicate_model_input_groups,
                'model_input_tensor_summary': {
                    'spatial_representation':
                        MIXED_SIZE_SPATIAL_REPRESENTATION,
                    'spatial_channels':
                        list(MIXED_SIZE_SPATIAL_CHANNELS),
                    'sample_count': len(model_input_tensor_hashes),
                    'unique_hash_count':
                        len(set(model_input_tensor_hashes)),
                    'component_count': expected_component_count,
                    'macro_count': expected_macro_count,
                    'standard_cell_count':
                        expected_standard_cell_count,
                    'full_net_count': expected_full_net_count,
                    'full_net_pin_count':
                        expected_full_net_pin_count,
                    'macro_def_fixed_record_count_range': [
                        min(macro_def_fixed_record_counts)
                            if macro_def_fixed_record_counts else None,
                        max(macro_def_fixed_record_counts)
                            if macro_def_fixed_record_counts else None,
                    ],
                    'spatial_channel_unique_counts': {
                        name: len(set(hashes))
                        for name, hashes
                        in spatial_channel_hashes.items()
                    },
                    'node_shape': [
                        500, len(circuit_data['_macro_names']), 8],
                    'spatial_shape': [500, 5, 64, 64],
                    'label_shape': [500, 4],
                    'edge_index_shape': [
                        int(value)
                        for value in circuit_data['edge_index'].shape],
                    'forward_shape': [2, 4],
                },
                'checks': checks,
                'passed': all(checks.values()),
            })
        except Exception as exc:
            item['exception'] = f'{type(exc).__name__}: {exc}'
        if not item['passed']:
            errors.append(f'training:{circuit}')
    return results


def valid_fidelity_unique_preflight(root, circuit):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from ppaplace.data import load_chipbench_circuit
    from scripts.analyze_label_fidelity import (
        POSITION_IDENTITY_TOLERANCE,
    )
    from scripts.summarize_rtlmp_screen import (
        floorplan_log_error_markers,
    )

    screen_root = os.path.join(
        root, 'label_fidelity', 'screens', f'{circuit}_production20')
    report = load_json(os.path.join(screen_root, 'screen_manifest.json'))
    candidates = report.get('candidates', [])
    by_config = {row.get('config'): row for row in candidates}
    if (
        report.get('passed') is not True
        or report.get('candidate_count') != 20
        or report.get('unique_macro_placement_count') != 20
        or report.get('unique_macro_position_count') != 20
        or report.get('fixed_coordinate_macro_count') != 0
        or report.get('tolerant_fixed_coordinate_macro_count') != 0
        or report.get('individual_macro_mobility_passed') is not True
        or report.get('all_floorplan_logs_clean') is not True
        or report.get('floorplan_error_configuration_count') != 0
        or report.get('position_identity_tolerance')
            != POSITION_IDENTITY_TOLERANCE
        or len(candidates) != 20
        or len(by_config) != 20
        or set(by_config) != set(FIDELITY_CONFIGS)
    ):
        return False

    benchmark_candidates = [circuit]
    if circuit == 'swerv':
        benchmark_candidates.extend(['swerv_wrapper', 'swerv_wrapper43'])
    benchmark_root = os.path.expanduser(
        '~/opt/ChiPBench/dataset/data')
    benchmark_dir = next((
        os.path.join(benchmark_root, name)
        for name in benchmark_candidates
        if os.path.isdir(os.path.join(benchmark_root, name))
    ), None)
    if benchmark_dir is None:
        return False
    circuit_data = load_chipbench_circuit(
        benchmark_dir, use_reference=False)

    observed_macro_hashes = []
    observed_macro_position_hashes = []
    for config in FIDELITY_CONFIGS:
        row = by_config[config]
        def_path = os.path.join(screen_root, f'{config}.def')
        args_path = os.path.join(screen_root, f'{config}.args')
        log_path = os.path.join(screen_root, f'{config}.floorplan.log')
        if not (
            os.path.isfile(def_path)
            and os.path.getsize(def_path) > 0
            and os.path.isfile(args_path)
            and os.path.isfile(log_path)
            and os.path.getsize(log_path) > 0
        ):
            return False
        with open(args_path, encoding='utf-8') as stream:
            recorded_args = stream.read().split()
        with open(log_path, encoding='utf-8', errors='replace') as stream:
            floorplan_log = stream.read()
        if (
            row.get('make_args') != fidelity_config_args(circuit, config)
            or recorded_args != fidelity_config_args(circuit, config)
            or row.get('def_bytes') != os.path.getsize(def_path)
            or row.get('def_sha256') != sha256(def_path)
            or row.get('floorplan_log_bytes') != os.path.getsize(log_path)
            or row.get('floorplan_log_sha256') != sha256(log_path)
            or row.get('floorplan_clean') is not True
            or row.get('floorplan_error_markers') != []
            or floorplan_log_error_markers(floorplan_log)
        ):
            return False
        metrics = fidelity_placement_metrics(def_path, circuit_data)
        if (
            row.get('macro_placement_sha256')
            != metrics['macro_placement_sha256']
            or row.get('macro_position_sha256')
            != metrics['macro_position_sha256']
        ):
            return False
        observed_macro_hashes.append(metrics['macro_placement_sha256'])
        observed_macro_position_hashes.append(
            metrics['macro_position_sha256'])
    return (
        len(set(observed_macro_hashes)) == 20
        and len(set(observed_macro_position_hashes)) == 20
        and report.get('minimum_individual_macro_unique_fraction', 0)
            >= 0.25
        and report.get(
            'minimum_individual_macro_tolerant_unique_fraction', 0)
            >= 0.25
        and report.get('minimum_individual_macro_normalized_span', 0)
            >= 0.05)


def audit_fidelity(root, verify_hashes, errors):
    raw = os.path.join(root, 'label_fidelity', 'raw')
    results = {}
    for circuit in FIDELITY_CIRCUITS:
        circuit_root = os.path.join(raw, circuit)
        item = {'passed': False, 'configs': {}}
        results[circuit] = item
        preflight_failure_marker = os.path.join(
            root, 'label_fidelity', '.state',
            f'{circuit}.preflight_failed')
        shared_root = os.path.join(circuit_root, '_shared_synthesis')
        shared_ok = False
        shared_hashes_ok = False
        shared_files = {}
        shared_synthesis_log_sha256 = None
        config_synthesis_log_hashes = []
        shared_floorplan_base_valid = (
            valid_fidelity_shared_floorplan_base(
                circuit_root, circuit, verify_hashes=verify_hashes))
        shared_floorplan_reused_count = 0
        try:
            unique_preflight = valid_fidelity_unique_preflight(root, circuit)
        except Exception:
            unique_preflight = False
        try:
            screen_report = load_json(os.path.join(
                root, 'label_fidelity', 'screens',
                f'{circuit}_production20', 'screen_manifest.json'))
            screen_by_config = {
                row.get('config'): row
                for row in screen_report.get('candidates', [])
            }
        except Exception:
            screen_by_config = {}
        try:
            fidelity_circuit_data = load_fidelity_circuit_data(circuit)
        except Exception:
            fidelity_circuit_data = None
        try:
            shared = load_json(os.path.join(shared_root, 'manifest.json'))
            shared_required = ('1_synth.v', '1_synth.sdc',
                               'clock_period.txt', '1_1_yosys.log')
            shared_files = shared.get('files', {})
            shared_synthesis_log_sha256 = shared_files.get(
                '1_1_yosys.log', {}).get('sha256')
            shared_hashes_ok = all(name in shared_files
                                   for name in shared_required)
            for name, metadata in shared_files.items():
                path = os.path.join(shared_root, name)
                if (not os.path.isfile(path)
                        or os.path.getsize(path) != metadata.get('bytes')):
                    shared_hashes_ok = False
                    break
                if (verify_hashes
                        and sha256(path) != metadata.get('sha256')):
                    shared_hashes_ok = False
                    break
            shared_ok = (shared.get('status') == 'success'
                         and shared.get('circuit') == circuit
                         and all(os.path.isfile(os.path.join(shared_root, name))
                                 for name in shared_required)
                         and shared_hashes_ok)
        except Exception:
            shared_ok = False

        for config in FIDELITY_CONFIGS:
            config_root = os.path.join(circuit_root, config)
            config_result = {'passed': False}
            item['configs'][config] = config_result
            try:
                required_files = fidelity_required_files(circuit, config)
                expected_flow_args = fidelity_flow_args(circuit, config)
                manifest = load_json(os.path.join(config_root,
                                                  'manifest.json'))
                required_ok = all(
                    os.path.isfile(os.path.join(config_root, name))
                    and os.path.getsize(os.path.join(config_root, name)) > 0
                    for name in required_files)
                timing_ok = valid_fidelity_timing(os.path.join(
                    config_root, 'stage_times.tsv'))
                labels_ok = valid_fidelity_stage_labels(config_root)
                with open(os.path.join(config_root, 'flow.log'),
                          encoding='utf-8') as stream:
                    flow_log = stream.read()
                with open(os.path.join(config_root, 'make_args.txt'),
                          encoding='utf-8') as stream:
                    recorded_args = stream.read().split()
                flow_args_path = os.path.join(
                    config_root, 'flow_args.txt')
                if os.path.isfile(flow_args_path):
                    with open(flow_args_path, encoding='utf-8') as stream:
                        recorded_flow_args = stream.read().split()
                else:
                    recorded_flow_args = []
                # `do-route` is a force target that reruns GRT. The fidelity
                # protocol must run GRT once and then use the dependency-aware
                # `route` target for DRT-only incremental timing.
                single_grt = flow_log.count('Running global_route.tcl') == 1
                dependency_route = '] drt -> route' in flow_log
                shared_floorplan_base_used = (
                    'Running floorplan.tcl, stage 2_1_floorplan'
                    not in flow_log)
                if shared_floorplan_base_used:
                    shared_floorplan_reused_count += 1
                complete_stage_sequence = valid_fidelity_flow_log(
                    flow_log, circuit, config,
                    shared_floorplan_base=shared_floorplan_base_valid)
                effective_weights = valid_rtlmp_effective_weights(
                    os.path.join(
                        config_root, 'logs', '2_3_floorplan_macro.log'),
                    circuit, config)
                final_macro_metrics = fidelity_placement_metrics(
                    os.path.join(config_root, 'final.def'),
                    fidelity_circuit_data)
                screen_row = screen_by_config.get(config, {})
                final_matches_screen = (
                    final_macro_metrics['macro_placement_sha256']
                    == screen_row.get('macro_placement_sha256')
                    and final_macro_metrics['macro_position_sha256']
                    == screen_row.get('macro_position_sha256'))
                manifest_files = manifest.get('files', {})
                manifest_covers_required = all(
                    name in manifest_files for name in required_files)
                synthesis_log_sha256 = manifest_files.get(
                    'logs/1_1_yosys.log', {}).get('sha256')
                hashes_ok = manifest_covers_required
                for name, metadata in manifest_files.items():
                    path = os.path.join(config_root, name)
                    if (not os.path.isfile(path)
                            or os.path.getsize(path) != metadata.get('bytes')):
                        hashes_ok = False
                        break
                    if (verify_hashes
                            and sha256(path) != metadata.get('sha256')):
                        hashes_ok = False
                        break
                checks = {
                    'manifest_success': manifest.get('status') == 'success',
                    'stale_failure_marker_absent': not os.path.exists(
                        os.path.join(config_root, 'failed_stage.txt')),
                    'manifest_identity': (
                        manifest.get('circuit') == circuit
                        and manifest.get('config') == config),
                    'exact_make_args': (
                        manifest.get('make_args')
                        == fidelity_config_args(circuit, config)
                        and recorded_args
                        == fidelity_config_args(circuit, config)),
                    'exact_downstream_flow_args': (
                        manifest.get('flow_args', [])
                        == expected_flow_args
                        and recorded_flow_args == expected_flow_args),
                    'effective_downstream_flow_args': (
                        valid_fidelity_flow_args(
                            flow_log, circuit, config)),
                    'manifest_covers_required': manifest_covers_required,
                    'synthesis_log_sha256_recorded': (
                        isinstance(synthesis_log_sha256, str)
                        and len(synthesis_log_sha256) == 64),
                    'synthesis_log_matches_shared': (
                        synthesis_log_matches_shared(
                            manifest, shared_files)),
                    'required_files': required_ok,
                    'stage_timing': timing_ok,
                    'finite_stage_labels': labels_ok,
                    'single_grt_invocation': single_grt,
                    'dependency_aware_route': dependency_route,
                    'shared_floorplan_base_valid_if_used': (
                        not shared_floorplan_base_used
                        or shared_floorplan_base_valid),
                    'complete_stage_sequence': complete_stage_sequence,
                    'effective_rtlmp_weights': effective_weights,
                    'final_macro_placement_matches_screen':
                        final_matches_screen,
                    'manifest_hashes': hashes_ok,
                }
                config_result.update(checks)
                config_result['shared_floorplan_base_used'] = (
                    shared_floorplan_base_used)
                config_result['passed'] = all(checks.values())
                if config_result['passed']:
                    config_synthesis_log_hashes.append(synthesis_log_sha256)
            except Exception as exc:
                config_result['exception'] = f'{type(exc).__name__}: {exc}'
        item['shared_synthesis'] = shared_ok
        item['shared_synthesis_hashes'] = shared_hashes_ok
        item['shared_synthesis_log_sha256'] = (
            shared_synthesis_log_sha256)
        item['shared_floorplan_base_valid'] = (
            shared_floorplan_base_valid)
        item['shared_floorplan_reused_count'] = (
            shared_floorplan_reused_count)
        item['unique_placement_preflight'] = unique_preflight
        item['preflight_failure_marker_absent'] = not os.path.exists(
            preflight_failure_marker)
        item['successful_configs'] = sum(
            config['passed'] for config in item['configs'].values())
        item['synthesis_log_hashes'] = sorted(set(
            config_synthesis_log_hashes))
        item['all_configs_share_synthesis_log'] = (
            len(config_synthesis_log_hashes) == len(FIDELITY_CONFIGS)
            and item['synthesis_log_hashes']
            == [shared_synthesis_log_sha256])
        item['passed'] = (
            shared_ok
            and (
                shared_floorplan_reused_count == 0
                or shared_floorplan_base_valid)
            and unique_preflight
            and item['preflight_failure_marker_absent']
            and item['successful_configs'] == len(FIDELITY_CONFIGS)
            and item['all_configs_share_synthesis_log'])
        if not item['passed']:
            errors.append(f'fidelity:{circuit}')
    return results


def audit_congestion_analysis(root, verify_hashes):
    """Audit the descriptive final-200 congestion characterization."""
    directory = os.path.join(
        root, 'label_fidelity', 'analysis', 'congestion_final200')
    result = {'passed': False, 'directory': directory}
    try:
        required = {
            name: (os.path.isfile(os.path.join(directory, name))
                   and os.path.getsize(os.path.join(directory, name)) > 0)
            for name in CONGESTION_ANALYSIS_FILES
        }
        summary = load_json(os.path.join(directory, 'summary.json'))
        manifest = load_json(os.path.join(
            directory, 'analysis_manifest.json'))
        with open(os.path.join(
                directory, 'per_placement_congestion.csv'),
                newline='', encoding='utf-8') as stream:
            placement_reader = csv.DictReader(stream)
            placements = list(placement_reader)
            placement_fields = set(placement_reader.fieldnames or [])
        with open(os.path.join(
                directory, 'per_circuit_congestion_summary.csv'),
                newline='', encoding='utf-8') as stream:
            circuit_reader = csv.DictReader(stream)
            circuits = list(circuit_reader)

        expected_pairs = {
            (circuit, config)
            for circuit in FIDELITY_CIRCUITS
            for config in FIDELITY_CONFIGS
        }
        observed_pairs = {
            (row.get('circuit'), row.get('config')) for row in placements
        }
        expected_metrics = {
            'grt_total_usage_pct', 'grt_peak_layer_usage_pct',
            'grt_total_overflow', 'grt_overflow_per_million_demand',
            'drt_initial_drc', 'drt_final_drc',
            'drt_final_drc_per_1000_nets',
        }
        metrics_finite = (
            expected_metrics <= placement_fields
            and all(
                math.isfinite(float(row[metric]))
                and float(row[metric]) >= 0
                for row in placements
                for metric in expected_metrics
            )
        )
        per_circuit_complete = (
            len(circuits) == len(FIDELITY_CIRCUITS)
            and {row.get('circuit') for row in circuits}
                == set(FIDELITY_CIRCUITS)
            and all(int(row.get('placement_count', 0)) == 20
                    for row in circuits)
        )
        source_hashes_match = True
        if verify_hashes:
            for row in placements:
                base = os.path.join(
                    root, 'label_fidelity', 'raw',
                    row['circuit'], row['config'])
                sources = {
                    'manifest_sha256': os.path.join(base, 'manifest.json'),
                    'grt_log_sha256': os.path.join(
                        base, 'logs', '5_1_grt.log'),
                    'drt_json_sha256': os.path.join(
                        base, 'stages', '5_2_route.json'),
                }
                if any(
                    not os.path.isfile(path)
                    or row.get(field) != sha256(path)
                    for field, path in sources.items()
                ):
                    source_hashes_match = False
                    break

        outputs = manifest.get('outputs', {})
        expected_outputs = set(CONGESTION_ANALYSIS_FILES) - {
            'analysis_manifest.json'}
        output_hashes_match = set(outputs) == expected_outputs
        if output_hashes_match and verify_hashes:
            output_hashes_match = all(
                item.get('sha256') == sha256(os.path.join(directory, name))
                and item.get('bytes') == os.path.getsize(
                    os.path.join(directory, name))
                for name, item in outputs.items()
            )

        workflow_hashes = {}
        with open(os.path.join(root, 'provenance', 'workflow_sha256.txt'),
                  encoding='utf-8') as stream:
            for line in stream:
                digest, name = line.rstrip('\n').split('  ', 1)
                workflow_hashes[name] = digest
        script_hash_bound = (
            manifest.get('analysis_script_sha256')
            == workflow_hashes.get(
                'scripts/analyze_fidelity_congestion.py')
        )
        immutable = (
            stat.S_IMODE(os.stat(directory).st_mode) == 0o555
            and all(
                stat.S_IMODE(os.stat(os.path.join(directory, name)).st_mode)
                    == 0o444
                for name in CONGESTION_ANALYSIS_FILES
            )
        )
        result.update({
            'required_files': required,
            'observed_placements': len(placements),
            'all_200_placements': (
                len(placements) == 200
                and observed_pairs == expected_pairs
                and summary.get('expected_placements') == 200
                and summary.get('parsed_placements') == 200
                and summary.get('complete') is True
                and summary.get('missing') == []
                and summary.get('parse_errors') == []),
            'metrics_finite_and_nonnegative': metrics_finite,
            'per_circuit_complete': per_circuit_complete,
            'source_hashes_match': source_hashes_match,
            'output_hashes_match': output_hashes_match,
            'analysis_script_hash_bound_to_workflow': script_hash_bound,
            'immutable': immutable,
        })
        result['passed'] = (
            all(required.values())
            and result['all_200_placements']
            and metrics_finite
            and per_circuit_complete
            and source_hashes_match
            and output_hashes_match
            and script_hash_bound
            and immutable
        )
    except Exception as exc:
        result['exception'] = f'{type(exc).__name__}: {exc}'
    return result


def audit_analysis(root, verify_hashes, errors):
    directory = os.path.join(root, 'label_fidelity', 'analysis')
    result = {'passed': False}
    try:
        summary = load_json(os.path.join(directory, 'summary.json'))
        required = {
            name: (os.path.isfile(os.path.join(directory, name))
                   and os.path.getsize(os.path.join(directory, name)) > 0)
            for name in ANALYSIS_REQUIRED
        }
        analysis_manifest = load_json(os.path.join(
            directory, 'analysis_manifest.json'))
        analysis_hashes = valid_analysis_manifest(
            root, directory, analysis_manifest, verify_hashes)
        unique_macro = summary.get('unique_macro_placement_counts', {})
        unique_final = summary.get('unique_final_def_counts', {})
        duplicate_counts = summary.get('duplicate_configuration_counts', {})
        identity_groups = summary.get('placement_identity_groups', {})
        with open(os.path.join(directory, 'per_placement_metrics.csv'),
                  newline='', encoding='utf-8') as stream:
            placements = list(csv.DictReader(stream))
        expected_pairs = {
            (circuit, config)
            for circuit in FIDELITY_CIRCUITS
            for config in FIDELITY_CONFIGS
        }
        observed_pairs = {
            (row.get('circuit'), row.get('config')) for row in placements
        }
        with open(os.path.join(directory, 'per_circuit_correlations.csv'),
                  newline='', encoding='utf-8') as stream:
            correlations = list(csv.DictReader(stream))
        with open(os.path.join(directory, 'manuscript_wns_comparison.csv'),
                  newline='', encoding='utf-8') as stream:
            manuscript_reader = csv.DictReader(stream)
            manuscript_rows = list(manuscript_reader)
            manuscript_fieldnames = manuscript_reader.fieldnames
        manuscript_values = load_json(os.path.join(
            directory, 'manuscript_values.json'))
        with open(os.path.join(directory, 'placement_collisions.csv'),
                  newline='', encoding='utf-8') as stream:
            collision_reader = csv.DictReader(stream)
            collision_rows = list(collision_reader)
            collision_fieldnames = collision_reader.fieldnames
        expected_stages = {'HPWL', 'Pre-CTS STA', 'Post CTS', 'Post GRT'}
        expected_correlations = {
            (circuit, stage)
            for circuit in FIDELITY_CIRCUITS
            for stage in expected_stages
        }
        observed_correlations = {
            (row.get('circuit'), row.get('stage')) for row in correlations
        }
        correlations_finite = (
            len(correlations) == 40
            and observed_correlations == expected_correlations
            and all(int(row['n']) == 20
                    and math.isfinite(float(row['rho_wns']))
                    and math.isfinite(float(row['rho_tns']))
                    and -1.0 <= float(row['rho_wns']) <= 1.0
                    and -1.0 <= float(row['rho_tns']) <= 1.0
                    for row in correlations)
        )
        bootstrap = summary.get('bootstrap', {})
        bootstrap_complete = (
            summary.get('bootstrap_requested') == 1000
            and set(bootstrap) == expected_stages
        )
        if bootstrap_complete:
            for stage in expected_stages:
                if set(bootstrap[stage]) != {'wns', 'tns'}:
                    bootstrap_complete = False
                    break
                for metric_name in ('wns', 'tns'):
                    interval = bootstrap[stage][metric_name]
                    values = [interval.get('mean'), interval.get('ci95_low'),
                              interval.get('ci95_high')]
                    if (interval.get('replicates') != 1000
                            or any(value is None
                                   or not math.isfinite(float(value))
                                   for value in values)
                            or not (float(values[1]) <= float(values[0])
                                    <= float(values[2]))):
                        bootstrap_complete = False
                        break
                if not bootstrap_complete:
                    break
        placement_identity_accounted = (
            set(identity_groups) == set(FIDELITY_CIRCUITS)
            and set(duplicate_counts) == set(FIDELITY_CIRCUITS)
            and set(unique_macro) == set(FIDELITY_CIRCUITS)
        )
        if placement_identity_accounted:
            for circuit in FIDELITY_CIRCUITS:
                groups = identity_groups[circuit]
                circuit_rows = [
                    row for row in placements
                    if row.get('circuit') == circuit
                ]
                configs = [
                    config
                    for group in groups
                    for config in group.get('configs', [])
                ]
                csv_groups = {}
                for row in circuit_rows:
                    macro_hash = row.get('macro_placement_sha256')
                    if (not isinstance(macro_hash, str)
                            or len(macro_hash) != 64):
                        placement_identity_accounted = False
                        break
                    csv_groups.setdefault(macro_hash, []).append(row)
                reported_groups = {
                    group.get('macro_placement_sha256'): group
                    for group in groups
                }
                if (len(groups) != unique_macro[circuit]
                        or any(group.get('configuration_count')
                               != len(group.get('configs', []))
                               for group in groups)
                        or sorted(configs) != sorted(FIDELITY_CONFIGS)
                        or len(configs) != len(set(configs))
                        or duplicate_counts[circuit]
                           != len(FIDELITY_CONFIGS) - len(groups)
                        or set(reported_groups) != set(csv_groups)):
                    placement_identity_accounted = False
                    break
                for macro_hash, members in csv_groups.items():
                    group = reported_groups[macro_hash]
                    if (
                        sorted(row['config'] for row in members)
                        != group.get('configs')
                        or sorted({
                            row.get('macro_position_sha256')
                            for row in members
                        }) != group.get('macro_position_sha256s')
                        or sorted({
                            row.get('final_def_sha256') for row in members
                        }) != group.get('final_def_sha256s')
                        or group.get('identical_final_def')
                           != (len({
                               row.get('final_def_sha256')
                               for row in members
                           }) == 1)
                    ):
                        placement_identity_accounted = False
                        break
                if not placement_identity_accounted:
                    break
        uniqueness_claim = summary.get(
            'manuscript_200_unique_placements_reproduced')
        uniqueness_claim_disclosed = (
            isinstance(uniqueness_claim, bool)
            and uniqueness_claim == all(
                unique_macro.get(circuit) == 20
                for circuit in FIDELITY_CIRCUITS)
        )
        individual_macro_mobility = summary.get(
            'individual_macro_mobility', {})
        individual_macro_mobility_valid = (
            summary.get('all_individual_macros_mobile') is True
            and set(individual_macro_mobility) == set(FIDELITY_CIRCUITS)
            and all(
                item.get('sample_count') == 20
                and item.get('macro_count', 0) > 0
                and item.get('fixed_coordinate_macro_count') == 0
                and item.get(
                    'tolerant_fixed_coordinate_macro_count') == 0
                and item.get('position_identity_tolerance') == 1e-3
                and item.get('minimum_unique_position_fraction', 0)
                    >= 0.25
                and item.get(
                    'minimum_tolerant_unique_position_fraction', 0)
                    >= 0.25
                and item.get('minimum_normalized_position_span', 0)
                    >= 0.05
                and item.get('passed') is True
                and len(item.get('macros', {}))
                    == item.get('macro_count')
                for item in individual_macro_mobility.values())
        )
        stage_label_content = summary.get('stage_label_content', {})
        stage_label_content_valid = (
            summary.get('all_stage_label_content_valid') is True
            and set(stage_label_content) == set(FIDELITY_CIRCUITS)
            and all(
                set(circuit_rows) == {'prects', 'cts', 'grt', 'drt'}
                and all(
                    stage.get('sample_count') == 20
                    and stage.get('unique_ppa_vector_count', 0) > 1
                    and stage.get('ppa_vectors_not_collapsed') is True
                    and stage.get(
                        'individual_ppa_fields_not_collapsed') is True
                    and stage.get('core_area_fixed') is True
                    and set(stage.get('unique_counts', {}))
                        == {'wns', 'tns', 'power', 'area'}
                    and stage['unique_counts']['area'] == 1
                    and all(
                        stage['unique_counts'][metric_name] > 1
                        for metric_name in ('wns', 'tns', 'power'))
                    for stage in circuit_rows.values())
                for circuit_rows in stage_label_content.values())
        )
        congestion = audit_congestion_analysis(root, verify_hashes)
        result.update({
            'required_files': required,
            'analysis_manifest_hashes': analysis_hashes,
            'observed_placements': summary.get('observed_placements'),
            'all_200_placements': (
                summary.get('observed_placements') == 200
                and len(placements) == 200
                and observed_pairs == expected_pairs),
            'analysis_rows_match_source_artifacts':
                analysis_rows_match_sources(root, placements),
            'placement_metrics_match_source_defs':
                fidelity_placement_rows_match_defs(root, placements),
            'summary_matches_rows_and_correlations':
                analysis_summary_matches_rows(
                    summary, placements, correlations),
            'manuscript_outputs_match_analysis':
                manuscript_outputs_match_analysis(
                    manuscript_rows, manuscript_fieldnames,
                    manuscript_values, summary, correlations),
            'manuscript_numeric_values_reproduced':
                manuscript_numeric_values_reproduced(summary, correlations),
            'collision_csv_matches_placement_rows':
                placement_collision_csv_matches_rows(
                    placements, collision_rows, collision_fieldnames),
            'all_final_defs_unique': (
                set(unique_final) == set(FIDELITY_CIRCUITS)
                and all(value == 20 for value in unique_final.values())),
            'all_macro_placements_unique': (
                set(unique_macro) == set(FIDELITY_CIRCUITS)
                and all(value == 20 for value in unique_macro.values())),
            'all_macro_positions_unique': (
                set(summary.get(
                    'unique_macro_position_counts', {}))
                == set(FIDELITY_CIRCUITS)
                and all(
                    value == 20
                    for value in summary.get(
                        'unique_macro_position_counts', {}).values())),
            'placement_identity_accounted': placement_identity_accounted,
            'manuscript_uniqueness_claim_disclosed':
                uniqueness_claim_disclosed,
            'manuscript_200_unique_placements_reproduced': uniqueness_claim,
            'all_individual_macros_mobile':
                individual_macro_mobility_valid,
            'all_stage_label_content_valid': stage_label_content_valid,
            'all_correlations_finite': correlations_finite,
            'correlations_match_placement_rows':
                correlations_match_placement_rows(placements, correlations),
            'bootstrap_complete': bootstrap_complete,
            'bootstrap_post_grt_wns': summary.get('bootstrap', {})
                .get('Post GRT', {}).get('wns'),
            'congestion_characterization': congestion,
        })
        result['passed'] = (all(required.values())
                            and result['analysis_manifest_hashes']
                            and result['all_200_placements']
                            and result[
                                'analysis_rows_match_source_artifacts']
                            and result[
                                'placement_metrics_match_source_defs']
                            and result[
                                'summary_matches_rows_and_correlations']
                             and result[
                                 'manuscript_outputs_match_analysis']
                             and result[
                                 'manuscript_numeric_values_reproduced']
                            and result[
                                'collision_csv_matches_placement_rows']
                            and result['all_final_defs_unique']
                            and result['all_macro_placements_unique']
                            and result['all_macro_positions_unique']
                            and result['placement_identity_accounted']
                            and result[
                                'manuscript_uniqueness_claim_disclosed']
                            and result[
                                'manuscript_200_unique_placements_reproduced']
                            and result['all_individual_macros_mobile']
                            and result['all_stage_label_content_valid']
                            and result['all_correlations_finite']
                            and result['correlations_match_placement_rows']
                            and result['bootstrap_complete']
                            and congestion['passed'])
    except Exception as exc:
        result['exception'] = f'{type(exc).__name__}: {exc}'
    if not result['passed']:
        errors.append('analysis')
    return result


def audit_provenance(root, errors):
    directory = os.path.join(root, 'provenance')
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    result = {'passed': False}
    try:
        required = {
            name: (os.path.isfile(os.path.join(directory, name))
                   and os.path.getsize(os.path.join(directory, name)) > 0)
            for name in PROVENANCE_REQUIRED
        }
        commits = {}
        for name, expected in PINNED_COMMITS.items():
            with open(os.path.join(directory, name), encoding='utf-8') as stream:
                commits[name] = stream.read().strip() == expected
        list_specs = {
            'workflow': ('workflow_sha256.txt', repo_root),
            'chipbench_flow': ('chipbench_flow_sha256.txt', directory),
            'environment': ('environment_sha256.txt', directory),
            'source': ('source_sha256.txt', directory),
            'index': ('provenance_index_sha256.txt', directory),
            'tool_binaries': ('tool_binary_sha256.txt', directory),
            'dreamplace_install': (
                'dreamplace_install_sha256.txt', directory),
        }
        hash_lists = {}
        hash_counts = {}
        hash_paths = {}
        for key, (name, base_dir) in list_specs.items():
            ok, count, paths = verify_sha256_list(
                os.path.join(directory, name), base_dir)
            hash_lists[key] = ok
            hash_counts[key] = count
            hash_paths[key] = paths
        chipbench_root = os.path.expanduser(
            '~/opt/ChiPBench/flow')
        openroad_binary = os.path.expanduser(
            '~/opt/openroad-chipbench/extract/'
            'openroad_2.0-17198-g8396d0866_amd64-ubuntu-22.04.deb/'
            'usr/bin/openroad')
        tool_binary_paths = {
            openroad_binary,
            os.path.expanduser(
                '~/tools/oss-cad-suite-2024-11-22/bin/yosys'),
            os.path.expanduser(
                '~/tools/klayout-0.28.8/usr/bin/klayout'),
        }
        dreamplace_install_root = os.path.expanduser(
            '~/tools/dreamplace/dreamplace')
        dreamplace_install_paths = {
            path for path in glob.glob(
                os.path.join(dreamplace_install_root, '**'), recursive=True)
            if os.path.isfile(path)
            and (path.endswith('.py') or path.endswith('.so'))
        }
        expected_hash_paths = {
            'workflow': set(PROVENANCE_WORKFLOW_PATHS),
            'chipbench_flow': {
                os.path.join(chipbench_root, name)
                for name in PROVENANCE_CHIPBENCH_PATHS
            },
            'environment': {
                os.path.join(directory, name) for name in [
                    'dreamplace_conda_explicit.txt',
                    'dreamplace_pip_freeze.txt',
                    'analysis_python_environment.txt',
                    'toolchain_and_hardware.txt',
                    'tool_binary_sha256.txt',
                    'dreamplace_install_sha256.txt',
                ]
            },
            'source': {
                'manuscript_ICCAD2026_Ruogu.tex',
                'attachment_3_label_fidelity_and_chipbench.md',
            },
            'index': {
                'workflow_sha256.txt',
                'chipbench_flow_sha256.txt',
                'environment_sha256.txt',
                'workflow_sources.tar.gz',
            },
            'tool_binaries': tool_binary_paths,
            'dreamplace_install': dreamplace_install_paths,
        }
        exact_hash_path_sets = {
            key: (len(hash_paths[key]) == len(expected)
                  and set(hash_paths[key]) == expected)
            for key, expected in expected_hash_paths.items()
        }
        installed_wrapper_hashes = {
            name: (
                os.path.isfile(os.path.expanduser(f'~/bin/{name}'))
                and sha256(os.path.expanduser(f'~/bin/{name}'))
                == sha256(os.path.join(
                    repo_root, 'scripts', 'server', name))
            )
            for name in PROVENANCE_INSTALLED_WRAPPERS
        }
        user_unit_root = os.path.expanduser(
            '~/.config/systemd/user')
        expected_user_units = {
            name: os.path.join(
                repo_root, 'scripts', 'server', name)
            for name in PROVENANCE_INSTALLED_USER_UNITS
        }
        installed_user_unit_hashes = {
            name: (
                os.path.isfile(os.path.join(user_unit_root, name))
                and sha256(os.path.join(user_unit_root, name))
                == sha256(source)
            )
            for name, source in expected_user_units.items()
        }
        reboot_services = [
            'ppaplace-label-fidelity-corpus.service',
            'ppaplace-reproduction-finalizer.service',
            'ppaplace-reproduction-watchdog.service',
        ]
        enabled_reboot_services = {
            name: (
                os.path.islink(os.path.join(
                    user_unit_root, 'default.target.wants', name))
                and os.path.realpath(os.path.join(
                    user_unit_root, 'default.target.wants', name))
                == os.path.realpath(os.path.join(user_unit_root, name))
            )
            for name in reboot_services
        }
        lane_unit = os.path.join(
            user_unit_root,
            'ppaplace-training-label-lane@.service')
        expected_lane_instances = [
            'bp_fe',
            'bp_multi',
            'bp_be12',
            'or1200',
            'ethernet',
            'dft68',
            'mor1kx',
            'swerv_wrapper43',
            'vga_lcd',
            'large',
        ]
        lane_instance_links = {
            lane: os.path.join(
                user_unit_root,
                'default.target.wants',
                f'ppaplace-training-label-lane@{lane}.service')
            for lane in expected_lane_instances
        }
        enabled_lane_instances = {
            lane: (
                os.path.islink(link)
                and os.path.realpath(link) == os.path.realpath(lane_unit)
            )
            for lane, link in lane_instance_links.items()
        }
        recovery_unit = os.path.join(
            user_unit_root,
            'ppaplace-mor1kx-halo15-b200-recovery.service')
        recovery_unit_link = os.path.join(
            user_unit_root,
            'default.target.wants',
            'ppaplace-mor1kx-halo15-b200-recovery.service')
        enabled_mor1kx_recovery_unit = (
            os.path.islink(recovery_unit_link)
            and os.path.realpath(recovery_unit_link)
            == os.path.realpath(recovery_unit)
        )
        installed_user_unit_hash = (
            all(installed_user_unit_hashes.values())
            and all(enabled_reboot_services.values())
            and all(enabled_lane_instances.values())
            and enabled_mor1kx_recovery_unit
        )
        result.update({
            'required_files': required,
            'pinned_commits': commits,
            'hash_lists': hash_lists,
            'hash_counts': hash_counts,
            'exact_hash_path_sets': exact_hash_path_sets,
            'workflow_source_archive':
                verify_workflow_source_archive(directory),
            'installed_wrapper_hashes': installed_wrapper_hashes,
            'installed_user_unit_hashes':
                installed_user_unit_hashes,
            'enabled_reboot_services': enabled_reboot_services,
            'enabled_training_label_lane_instances':
                enabled_lane_instances,
            'enabled_mor1kx_recovery_unit':
                enabled_mor1kx_recovery_unit,
            'installed_user_unit_hash': installed_user_unit_hash,
        })
        result['passed'] = (all(required.values()) and all(commits.values())
                            and all(hash_lists.values())
                            and all(exact_hash_path_sets.values())
                            and result['workflow_source_archive']
                            and all(installed_wrapper_hashes.values())
                            and installed_user_unit_hash)
    except Exception as exc:
        result['exception'] = f'{type(exc).__name__}: {exc}'
    if not result['passed']:
        errors.append('provenance')
    return result


def atomic_write_json(path, payload):
    """Publish JSON atomically, creating an explicitly requested parent."""
    output = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(output), exist_ok=True)
    temporary = output + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
    os.replace(temporary, output)
    return output


def audit_route_stage_diagnostics(root, errors):
    """Require route-log integrity in addition to finite stage metrics."""
    try:
        try:
            from scripts.audit_route_diagnostics import build_report
        except ModuleNotFoundError:
            from audit_route_diagnostics import build_report
        report = build_report(
            os.path.join(root, 'training_data'),
            os.path.join(root, 'label_fidelity', 'raw'))
    except Exception as exc:
        report = {
            'passed': False,
            'artifact_integrity_passed': False,
            'status': 'failed',
            'exception': f'{type(exc).__name__}: {exc}',
        }
    if report.get('passed') is not True:
        errors.append('route_diagnostics')
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--verify_hashes', action='store_true')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    root = os.path.abspath(os.path.expanduser(args.root))
    output = args.output or os.path.join(root, 'completion_audit.json')
    errors = []
    report = {
        'root': root,
        'verify_hashes': args.verify_hashes,
        'expected_training_pairs': 5000,
        'expected_fidelity_placements': 200,
        'training': audit_training(root, args.verify_hashes, errors),
        'training_snapshot': audit_frozen_training_certificate(
            root, args.verify_hashes, errors),
        'fidelity': audit_fidelity(root, args.verify_hashes, errors),
        'analysis': audit_analysis(root, args.verify_hashes, errors),
        'route_diagnostics': audit_route_stage_diagnostics(root, errors),
        'provenance': audit_provenance(root, errors),
    }
    report['errors'] = errors
    report['passed'] = not errors
    atomic_write_json(output, report)
    print(json.dumps({
        'passed': report['passed'], 'errors': errors,
        'training_circuits_passed': sum(
            item['passed'] for item in report['training'].values()),
        'training_snapshot_passed':
            report['training_snapshot']['passed'],
        'fidelity_circuits_passed': sum(
            item['passed'] for item in report['fidelity'].values()),
        'analysis_passed': report['analysis']['passed'],
        'route_diagnostics_passed': report['route_diagnostics']['passed'],
        'provenance_passed': report['provenance']['passed'],
    }, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
