#!/usr/bin/env python3
"""Audit route-stage diagnostics without confusing warnings with flow failure.

The training flow deliberately retries detailed placement with progressively
larger displacement bounds.  OpenROAD therefore can emit DPL-0036 errors in a
successful archived log.  The audit accepts those messages only when the final
retry succeeds and the placement-violation report is empty.

GRT-0026 is retained as a diagnostic.  In the pinned OpenROAD revision it means
that the global-route RC estimator did not find a route node for a pin.  It is
part of the approximation whose fidelity is measured against detailed routing;
it is not treated as a process failure, but its prevalence is recorded.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import glob
import hashlib
import json
import math
import os
import re
import tempfile
from typing import Any, Iterable


TRAINING_CIRCUITS = [
    'bp_fe', 'bp_be12', 'isa_npu', 'bp_multi', 'or1200',
    'swerv_wrapper43', 'vga_lcd', 'ethernet', 'dft68', 'mor1kx',
]
FIDELITY_CIRCUITS = [
    'bp_be', 'bp_fe', 'bp_be12', 'isa_npu', 'swerv',
    'vga_lcd', 'ethernet', 'dft68', 'mor1kx', 'ariane133',
]
FIDELITY_CONFIGS = [
    'wt_default', 'wt_wl_1', 'wt_wl_3', 'wt_wl_lo', 'wt_wl_30',
    'wt_wl_300', 'wt_wl_hi', 'wt_bound_hi', 'wt_bound_lo',
    'wt_outline_hi', 'wt_outline_lo', 'wt_dead_hi', 'wt_dead_lo',
    'wt_area_wl', 'wt_wl_bound', 'wt_compact', 'wt_spread',
    'wt_wl_notch', 'wt_bound_outline', 'wt_all_lo',
]

TRAINING_REQUIRED_METRICS = (
    'globalroute__timing__setup__ws',
    'globalroute__timing__setup__tns',
    'globalroute__power__total',
    'globalroute__design__instance__area',
)
FIDELITY_GRT_REQUIRED_METRICS = TRAINING_REQUIRED_METRICS
FIDELITY_FINISH_REQUIRED_METRICS = (
    'finish__timing__setup__ws',
    'finish__timing__setup__tns',
    'finish__power__total',
    'finish__design__instance__area',
)

LABEL_RE = re.compile(r'^cfg_(\d+)_final_grt\.json$')
TAGGED_ERROR_RE = re.compile(r'^\[ERROR ([A-Z]+-\d+)\]')
EMPTY_PLACEMENT_VIOLATIONS_RE = re.compile(
    r'^\[INFO FLW-0012\] Placement violations\s*\.$')
ANTENNA_REPORT_RE = re.compile(
    r'^ERROR: net .* has via on .* conect with multiple wires on layer ')


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(
    ).replace('+00:00', 'Z')


def is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def json_metrics_valid(data: dict[str, Any], required: Iterable[str]) -> bool:
    return all(is_finite_number(data.get(key)) for key in required)


def load_json(path: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        with open(path, encoding='utf-8') as stream:
            value = json.load(stream)
    except (OSError, ValueError) as error:
        return None, str(error)
    if not isinstance(value, dict):
        return None, 'top-level JSON value is not an object'
    return value, None


def filename_signature(paths: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(os.path.basename(path).encode('utf-8'))
        digest.update(b'\n')
    return digest.hexdigest()


def summarize_log_lines(lines: Iterable[str]) -> dict[str, Any]:
    counts: collections.Counter[str] = collections.Counter()
    tagged_codes: collections.Counter[str] = collections.Counter()
    placement_events: list[str] = []
    nonempty_placement_violations: list[str] = []
    unknown_literal_errors: list[str] = []

    for raw_line in lines:
        line = raw_line.rstrip('\r\n')
        if '[WARNING GRT-0026] Missing route to pin' in line:
            counts['grt_0026_emitted_count'] += 1
        if '[WARNING GRT-0026] message limit' in line:
            counts['grt_0026_message_limit_count'] += 1
        if line.startswith('ERROR:'):
            if ANTENNA_REPORT_RE.match(line):
                counts['antenna_report_literal_error_count'] += 1
            else:
                unknown_literal_errors.append(line)
        tagged = TAGGED_ERROR_RE.match(line)
        if tagged:
            tagged_codes[tagged.group(1)] += 1
        if 'Command failed: detailed_placement' in line:
            placement_events.append('failed')
        elif 'Command succeeded: detailed_placement' in line:
            placement_events.append('succeeded')
        if line == 'All attempts failed.':
            counts['detailed_placement_all_attempts_failed_count'] += 1
        if '[INFO FLW-0012] Placement violations ' in line:
            counts['placement_violation_report_count'] += 1
            if not EMPTY_PLACEMENT_VIOLATIONS_RE.fullmatch(line):
                nonempty_placement_violations.append(line)

    dpl_errors = tagged_codes.get('DPL-0036', 0)
    other_tagged = {
        code: count for code, count in sorted(tagged_codes.items())
        if code != 'DPL-0036'
    }
    recovered = (
        dpl_errors > 0
        and bool(placement_events)
        and placement_events[-1] == 'succeeded'
        and counts['detailed_placement_all_attempts_failed_count'] == 0
        and not nonempty_placement_violations
    )
    return {
        'grt_0026_emitted_count': counts['grt_0026_emitted_count'],
        'grt_0026_message_limit_count': (
            counts['grt_0026_message_limit_count']),
        'antenna_report_literal_error_count': (
            counts['antenna_report_literal_error_count']),
        'tagged_error_codes': dict(sorted(tagged_codes.items())),
        'detailed_placement_error_count': dpl_errors,
        'detailed_placement_retry_recovered': recovered,
        'detailed_placement_all_attempts_failed_count': (
            counts['detailed_placement_all_attempts_failed_count']),
        'placement_violation_report_count': (
            counts['placement_violation_report_count']),
        'nonempty_placement_violation_reports': (
            nonempty_placement_violations[:10]),
        'other_tagged_error_codes': other_tagged,
        'unknown_literal_errors': unknown_literal_errors[:10],
    }


def summarize_log(path: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        with open(path, encoding='utf-8', errors='replace') as stream:
            return summarize_log_lines(stream), None
    except OSError as error:
        return None, str(error)


def add_log_observations(
        counters: collections.Counter[str], summary: dict[str, Any]) -> None:
    grt = summary['grt_0026_emitted_count']
    literal = summary['antenna_report_literal_error_count']
    dpl = summary['detailed_placement_error_count']
    if grt:
        counters['grt_0026_sample_count'] += 1
        counters['grt_0026_emitted_lower_bound'] += grt
    if summary['grt_0026_message_limit_count']:
        counters['grt_0026_censored_sample_count'] += 1
    if literal:
        counters['antenna_report_sample_count'] += 1
        counters['antenna_report_literal_error_count'] += literal
    if dpl:
        counters['detailed_placement_retry_sample_count'] += 1
        counters['detailed_placement_error_count'] += dpl
        if summary['detailed_placement_retry_recovered']:
            counters['detailed_placement_retry_recovered_sample_count'] += 1
    if summary['other_tagged_error_codes']:
        counters['unexpected_tagged_error_sample_count'] += 1
    if summary['unknown_literal_errors']:
        counters['unknown_literal_error_sample_count'] += 1
    if summary['detailed_placement_all_attempts_failed_count']:
        counters['exhausted_detailed_placement_retry_sample_count'] += 1
    if summary['nonempty_placement_violation_reports']:
        counters['nonempty_placement_violation_sample_count'] += 1


def training_label_paths(root: str, circuit: str) -> list[str]:
    return sorted(glob.glob(os.path.join(
        root, circuit, 'grt_jsons', 'cfg_*_final_grt.json')))


def training_frontier(root: str) -> dict[str, dict[str, Any]]:
    result = {}
    for circuit in TRAINING_CIRCUITS:
        paths = training_label_paths(root, circuit)
        result[circuit] = {
            'count': len(paths),
            'filename_sha256': filename_signature(paths),
        }
    return result


def audit_training(root: str) -> dict[str, Any]:
    start = training_frontier(root)
    circuits: dict[str, Any] = {}
    totals: collections.Counter[str] = collections.Counter()

    for circuit in TRAINING_CIRCUITS:
        paths = training_label_paths(root, circuit)
        counters: collections.Counter[str] = collections.Counter()
        counters['label_count'] = len(paths)
        invalid_names: list[str] = []
        json_failures: list[dict[str, str]] = []
        log_failures: list[dict[str, str]] = []

        for label_path in paths:
            name = os.path.basename(label_path)
            match = LABEL_RE.fullmatch(name)
            if not match:
                invalid_names.append(name)
                continue
            config_id = match.group(1)
            data, error = load_json(label_path)
            if error is not None or data is None:
                json_failures.append({'path': label_path, 'error': error or ''})
            else:
                if data.get('globalroute__flow__errors__count') != 0:
                    counters['nonzero_flow_error_sample_count'] += 1
                if not json_metrics_valid(data, TRAINING_REQUIRED_METRICS):
                    counters['invalid_required_metric_sample_count'] += 1

            log_path = os.path.join(
                root, circuit, 'grt_jsons', 'logs',
                f'cfg_{config_id}_final.log')
            summary, error = summarize_log(log_path)
            if error is not None or summary is None:
                log_failures.append({'path': log_path, 'error': error or ''})
            else:
                counters['log_count'] += 1
                add_log_observations(counters, summary)

        row = dict(counters)
        row.update({
            'expected_label_count': 500,
            'filename_sha256': start[circuit]['filename_sha256'],
            'invalid_label_names': invalid_names,
            'json_failures': json_failures[:10],
            'log_failures': log_failures[:10],
        })
        circuits[circuit] = row
        totals.update(counters)

    end = training_frontier(root)
    frontier_stable = start == end
    exact_5000 = (
        totals['label_count'] == 5000
        and all(start[circuit]['count'] == 500
                for circuit in TRAINING_CIRCUITS)
    )
    checks = {
        'frontier_stable_during_audit': frontier_stable,
        'all_label_json_parsed': all(
            not row['json_failures'] for row in circuits.values()),
        'all_archived_logs_present': (
            totals['log_count'] == totals['label_count']
            and all(not row['log_failures'] for row in circuits.values())),
        'all_flow_error_metrics_zero': (
            totals['nonzero_flow_error_sample_count'] == 0),
        'all_required_metrics_finite': (
            totals['invalid_required_metric_sample_count'] == 0),
        'all_detailed_placement_retries_recovered': (
            totals['detailed_placement_retry_sample_count']
            == totals['detailed_placement_retry_recovered_sample_count']
            and totals['exhausted_detailed_placement_retry_sample_count'] == 0
            and totals['nonempty_placement_violation_sample_count'] == 0),
        'no_unclassified_error_messages': (
            totals['unexpected_tagged_error_sample_count'] == 0
            and totals['unknown_literal_error_sample_count'] == 0),
        'exact_500_per_circuit_and_5000_total': exact_5000,
    }
    artifact_integrity_checks = {
        key: value for key, value in checks.items()
        if key != 'exact_500_per_circuit_and_5000_total'
    }
    return {
        'root': os.path.realpath(root),
        'start_frontier': start,
        'end_frontier': end,
        'circuits': circuits,
        'totals': dict(totals),
        'checks': checks,
        'artifact_integrity_passed': all(artifact_integrity_checks.values()),
        'complete': all(checks.values()),
    }


def audit_fidelity(root: str) -> dict[str, Any]:
    circuits: dict[str, Any] = {}
    totals: collections.Counter[str] = collections.Counter()

    for circuit in FIDELITY_CIRCUITS:
        counters: collections.Counter[str] = collections.Counter()
        missing_configs: list[str] = []
        failures: list[dict[str, str]] = []
        for config in FIDELITY_CONFIGS:
            directory = os.path.join(root, circuit, config)
            if not os.path.isdir(directory):
                missing_configs.append(config)
                continue
            counters['flow_count'] += 1
            manifest, error = load_json(os.path.join(directory, 'manifest.json'))
            if error is not None or manifest is None:
                failures.append({'config': config, 'error': error or ''})
            elif (
                manifest.get('status') != 'success'
                or manifest.get('circuit') != circuit
                or manifest.get('config') != config
            ):
                counters['invalid_manifest_sample_count'] += 1

            stages = {}
            for stage in ('5_1_grt', '5_2_route', '6_report'):
                stage_path = os.path.join(directory, 'stages', stage + '.json')
                stages[stage], error = load_json(stage_path)
                if error is not None:
                    failures.append({
                        'config': config,
                        'stage': stage,
                        'error': error,
                    })
            grt = stages['5_1_grt']
            drt = stages['5_2_route']
            finish = stages['6_report']
            if grt is not None:
                if grt.get('globalroute__flow__errors__count') != 0:
                    counters['nonzero_grt_flow_error_sample_count'] += 1
                if not json_metrics_valid(grt, FIDELITY_GRT_REQUIRED_METRICS):
                    counters['invalid_grt_required_metric_sample_count'] += 1
            if drt is not None:
                if drt.get('detailedroute__flow__errors__count') != 0:
                    counters['nonzero_drt_flow_error_sample_count'] += 1
                value = drt.get('detailedroute__route__drc_errors')
                if not is_finite_number(value):
                    counters['invalid_final_drc_metric_sample_count'] += 1
                elif value != 0:
                    counters['nonzero_final_drc_sample_count'] += 1
            if finish is not None:
                if finish.get('finish__flow__errors__count') != 0:
                    counters['nonzero_finish_flow_error_sample_count'] += 1
                if not json_metrics_valid(
                        finish, FIDELITY_FINISH_REQUIRED_METRICS):
                    counters['invalid_finish_required_metric_sample_count'] += 1

            grt_summary, error = summarize_log(os.path.join(
                directory, 'logs', '5_1_grt.log'))
            if error is not None or grt_summary is None:
                failures.append({
                    'config': config,
                    'stage': '5_1_grt.log',
                    'error': error or '',
                })
            else:
                counters['grt_log_count'] += 1
                add_log_observations(counters, grt_summary)
            drt_summary, error = summarize_log(os.path.join(
                directory, 'logs', '5_2_route.log'))
            if error is not None or drt_summary is None:
                failures.append({
                    'config': config,
                    'stage': '5_2_route.log',
                    'error': error or '',
                })
            else:
                counters['drt_log_count'] += 1
                if drt_summary['tagged_error_codes']:
                    counters['drt_tagged_error_sample_count'] += 1
                if (
                    drt_summary['antenna_report_literal_error_count']
                    or drt_summary['unknown_literal_errors']
                ):
                    counters['drt_literal_error_sample_count'] += 1

        row = dict(counters)
        row.update({
            'expected_flow_count': 20,
            'missing_configs': missing_configs,
            'failures': failures[:10],
        })
        circuits[circuit] = row
        totals.update(counters)

    exact_200 = (
        totals['flow_count'] == 200
        and all(row.get('flow_count', 0) == 20
                for row in circuits.values())
    )
    checks = {
        'exact_20_per_circuit_and_200_total': exact_200,
        'all_expected_configs_present': all(
            not row['missing_configs'] for row in circuits.values()),
        'all_manifests_and_stage_json_parsed': all(
            not row['failures'] for row in circuits.values()),
        'all_manifests_success': totals['invalid_manifest_sample_count'] == 0,
        'all_stage_flow_error_metrics_zero': all(
            totals[key] == 0 for key in (
                'nonzero_grt_flow_error_sample_count',
                'nonzero_drt_flow_error_sample_count',
                'nonzero_finish_flow_error_sample_count')),
        'all_required_metrics_finite': all(
            totals[key] == 0 for key in (
                'invalid_grt_required_metric_sample_count',
                'invalid_final_drc_metric_sample_count',
                'invalid_finish_required_metric_sample_count')),
        'all_grt_and_drt_logs_present': (
            totals['grt_log_count'] == 200
            and totals['drt_log_count'] == 200),
        'no_unclassified_grt_error_messages': (
            totals['unexpected_tagged_error_sample_count'] == 0
            and totals['unknown_literal_error_sample_count'] == 0
            and totals['exhausted_detailed_placement_retry_sample_count'] == 0
            and totals['nonempty_placement_violation_sample_count'] == 0
            and totals['detailed_placement_retry_sample_count']
                == totals['detailed_placement_retry_recovered_sample_count']),
        'no_drt_error_messages': (
            totals['drt_tagged_error_sample_count'] == 0
            and totals['drt_literal_error_sample_count'] == 0),
    }
    return {
        'root': os.path.realpath(root),
        'circuits': circuits,
        'totals': dict(totals),
        'checks': checks,
        'complete': all(checks.values()),
    }


def build_report(training_root: str, fidelity_root: str) -> dict[str, Any]:
    training = audit_training(training_root)
    fidelity = audit_fidelity(fidelity_root)
    complete = training['complete'] and fidelity['complete']
    integrity = training['artifact_integrity_passed'] and fidelity['complete']
    return {
        'schema_version': 1,
        'created_at_utc': utc_now(),
        'status': 'complete' if complete else (
            'training_in_progress' if integrity else 'failed'),
        'passed': complete,
        'artifact_integrity_passed': integrity,
        'training': training,
        'fidelity': fidelity,
        'diagnostic_classification': {
            'openroad_revision': '8396d0866',
            'grt_0026_source': {
                'path': 'src/grt/src/MakeWireParasitics.cpp',
                'lines': [284, 352],
                'meaning': (
                    'The post-GRT RC estimator found no route node at the '
                    'pin grid position/layer and therefore omitted that '
                    'pin-to-grid parasitic connection.'),
                'acceptance_policy': (
                    'Recorded as label-approximation evidence. It is not a '
                    'process-failure gate when flow errors are zero and all '
                    'required metrics are finite.'),
            },
            'antenna_literal_error_source': {
                'path': 'src/ant/src/AntennaChecker.cc',
                'lines': [956, 984],
                'meaning': (
                    'AntennaChecker prints a topology diagnostic containing '
                    'the literal prefix ERROR through logger.report rather '
                    'than registering an OpenROAD flow error.'),
                'acceptance_policy': (
                    'Recorded separately and accepted only when the message '
                    'matches the pinned source text and flow errors are zero.'),
            },
            'dpl_0036_policy': (
                'Accepted only as a caught retry when the final detailed-'
                'placement attempt succeeds, no retry sequence is exhausted, '
                'and the placement-violation report is empty.'),
            'fidelity_interpretation': (
                'Post-GRT is an approximate label stage. The exact-200 '
                'experiment measures its rank fidelity against completed '
                'detailed-route timing; nonzero final DRC counts are retained '
                'as congestion/routability characterization, not hidden.'),
        },
    }


def write_json_atomic(path: str, report: dict[str, Any]) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix='.route_diagnostics.', suffix='.json', dir=directory)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--training-root', required=True)
    parser.add_argument('--fidelity-root', required=True)
    parser.add_argument('--output')
    parser.add_argument(
        '--require-complete', action='store_true',
        help='Return nonzero unless the exact 5,000 and exact 200 both pass.')
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(args.training_root, args.fidelity_root)
    if args.output:
        write_json_atomic(args.output, report)
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    if args.require_complete and not report['passed']:
        return 1
    if not report['artifact_integrity_passed']:
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
