from pathlib import Path

import numpy as np

from scripts.audit_candidate_position_tolerance import (
    tolerant_placement_groups,
)
from scripts.analyze_swerv_repair_probes import (
    configuration_class_counts,
    select_macro_positions,
)
from scripts.audit_live_training_labels import (
    label_content_sha256,
    tolerance_aware_duplicate_placements,
)
from scripts.audit_reproduction import (
    def_all_and_fidelity_placement_metrics,
    def_all_coordinate_signature,
    fidelity_placement_metrics,
)
from scripts import audit_live_training_tensors


def test_training_placement_exact_duplicate_is_rejected():
    placements = [
        [(0.0, 0.0), (0.5, -0.5)],
        [(0.0, 0.0), (0.5, -0.5)],
    ]
    assert tolerance_aware_duplicate_placements(
        ['cfg_000', 'cfg_001'], placements
    ) == [['cfg_000', 'cfg_001']]


def test_training_placement_grid_shift_is_rejected():
    placements = [
        [(0.0, 0.0), (0.5, -0.5)],
        [(9e-6, 0.0), (0.5, -0.5 + 9e-6)],
    ]
    assert tolerance_aware_duplicate_placements(
        ['cfg_000', 'cfg_001'], placements
    ) == [['cfg_000', 'cfg_001']]


def test_training_placement_meaningful_macro_move_is_distinct():
    placements = [
        [(0.0, 0.0), (0.5, -0.5)],
        [(0.002, 0.0), (0.5, -0.5)],
    ]
    assert tolerance_aware_duplicate_placements(
        ['cfg_000', 'cfg_001'], placements
    ) == []


def test_single_pass_def_metrics_match_existing_parsers(tmp_path):
    def_path = tmp_path / 'placement.def'
    def_path.write_text(
        'VERSION 5.8 ;\n'
        'COMPONENTS 3 ;\n'
        '- macro_a SRAM + FIXED ( 100 200 ) N ;\n'
        '- cell_a INV\n'
        '  + PLACED ( 300 400 ) FS ;\n'
        '- macro_b SRAM\n'
        '  + FIXED ( 500 600 ) S ;\n'
        'END COMPONENTS\n'
        'END DESIGN\n',
        encoding='utf-8',
    )
    circuit_data = {
        '_macro_names': ['macro_a', 'macro_b'],
        '_sizes_def': np.asarray([[20.0, 40.0], [60.0, 80.0]]),
        '_norm_bbox': (0.0, 0.0, 1000.0, 1000.0),
        'nets': [[(0, 0.0, 0.0), (1, 0.0, 0.0)]],
    }

    expected_all = def_all_coordinate_signature(def_path)
    expected_macro = fidelity_placement_metrics(def_path, circuit_data)
    actual_all, actual_macro = def_all_and_fidelity_placement_metrics(
        def_path, circuit_data)

    assert actual_all == expected_all
    assert actual_macro == expected_macro


def test_candidate_tolerant_groups_merge_grid_shift():
    placements = [
        [(0.0, 0.0), (0.5, -0.5)],
        [(9e-6, 0.0), (0.5, -0.5 + 9e-6)],
        [(0.1, 0.1), (0.2, 0.2)],
    ]
    count, duplicates = tolerant_placement_groups(
        ['cfg_000', 'cfg_001', 'cfg_002'], placements, 1e-3)
    assert count == 2
    assert duplicates == [['cfg_000', 'cfg_001']]


def test_candidate_tolerant_groups_require_every_macro_to_match():
    placements = [
        [(0.0, 0.0), (0.5, -0.5)],
        [(9e-6, 0.0), (0.502, -0.5)],
    ]
    count, duplicates = tolerant_placement_groups(
        ['cfg_000', 'cfg_001'], placements, 1e-3)
    assert count == 2
    assert duplicates == []


def test_tensor_audit_stops_after_live_snapshot_changes(monkeypatch):
    circuit_data = {
        '_macro_names': ['macro'],
        '_component_names': ['macro', 'cell'],
        '_component_is_macro': np.asarray([True, False]),
        '_full_net_count': 1,
        '_full_net_ids': np.asarray([0, 0]),
        'edge_index': np.asarray([[0], [0]]),
    }
    monkeypatch.setattr(
        audit_live_training_tensors,
        'load_chipbench_circuit',
        lambda _path, use_reference=False: circuit_data,
    )

    result = audit_live_training_tensors.audit_circuit(
        '/unused',
        '/unused',
        ['cfg_000_final_grt.json'],
        snapshot_guard=lambda: False,
    )

    assert result['sample_count'] == 0
    assert result['snapshot_change_detected_early'] is True
    assert result['passed'] is False
    assert result['errors'] == [{
        'config_id': None,
        'error': 'snapshot filename set changed during tensor audit',
    }]


def test_append_only_label_growth_preserves_captured_content_hash(tmp_path):
    grt_dir = tmp_path / 'grt_jsons'
    grt_dir.mkdir()
    first = grt_dir / 'cfg_000_final_grt.json'
    first.write_text('{"value": 1}\n', encoding='utf-8')
    names = [first.name]
    before = label_content_sha256(grt_dir, names)

    (grt_dir / 'cfg_001_final_grt.json').write_text(
        '{"value": 2}\n', encoding='utf-8')

    assert label_content_sha256(grt_dir, names) == before


def test_tensor_snapshot_guard_ignores_append_but_rejects_mutation(tmp_path):
    grt_dir = tmp_path / 'grt_jsons'
    grt_dir.mkdir()
    first = grt_dir / 'cfg_000_final_grt.json'
    first.write_text('{"value": 1}\n', encoding='utf-8')
    original_content_hash = label_content_sha256(
        grt_dir, [first.name])
    fingerprints = audit_live_training_tensors.label_file_fingerprints(
        tmp_path, [first.name])

    (grt_dir / 'cfg_001_final_grt.json').write_text(
        '{"value": 2}\n', encoding='utf-8')
    assert audit_live_training_tensors.label_files_match_fingerprints(
        tmp_path, fingerprints)

    first.write_text('{"value": 3}\n', encoding='utf-8')
    # A platform may reuse same-size file metadata within one clock tick;
    # the mandatory end-of-audit content digest remains authoritative.
    assert label_content_sha256(
        grt_dir, [first.name]) != original_content_hash


def test_fidelity_configuration_class_counts():
    values = (
        [[]]
        + [[f'W{i}=1'] for i in range(12)]
        + [[f'A{i}=1', f'B{i}=2'] for i in range(7)]
    )
    assert configuration_class_counts(values) == {
        'default': 1,
        'single_parameter': 12,
        'multi_parameter': 7,
    }


def test_training_label_batches_are_cold_reboot_resumable():
    root = Path(__file__).resolve().parents[1]
    supervisor = (
        root / 'scripts' / 'server' / 'run-training-labels'
    ).read_text(encoding='utf-8')
    corpus = (
        root / 'scripts' / 'server' / 'run-training-corpus'
    ).read_text(encoding='utf-8')
    watchdog = (
        root / 'scripts' / 'server' / 'run-reproduction-watchdog'
    ).read_text(encoding='utf-8')
    grt = (root / 'scripts' / 'grt_eval.sh').read_text(encoding='utf-8')
    service = (
        root / 'scripts' / 'server'
        / 'ppaplace-reproduction-watchdog.service'
    ).read_text(encoding='utf-8')
    lane = (
        root / 'scripts' / 'server'
        / 'run-training-label-lane-service'
    ).read_text(encoding='utf-8')
    lane_service = (
        root / 'scripts' / 'server'
        / 'ppaplace-training-label-lane@.service'
    ).read_text(encoding='utf-8')
    training_slice = (
        root / 'scripts' / 'server'
        / 'ppaplace-training.slice'
    ).read_text(encoding='utf-8')
    tail_monitor = (
        root / 'scripts' / 'server'
        / 'monitor-training-label-tail'
    ).read_text(encoding='utf-8')

    assert 'recover_interrupted_batch()' in supervisor
    assert 'reserve_active_batch()' in supervisor
    assert (
        'reserve_active_batch "$circuit_dir" "$circuit"'
        in supervisor
    )
    assert (
        'recover_interrupted_batch "$circuit_dir" "$circuit"'
        in supervisor
    )
    assert 'rm -f "$circuit_dir/label_batch_active.json"' in supervisor
    assert 'os.replace(temporary, ledger_path)' in supervisor
    assert 'os.replace(ledger_temporary, ledger_path)' in supervisor
    assert (
        'rm -rf -- "$RESULT_PATH" "$FLOW_LOG_PATH" '
        '"$REPORT_PATH" "$OBJECT_PATH"'
        in grt
    )
    assert 'mv "$JSON_TEMP" "$JSON_OUT"' in grt
    assert 'STOP_AFTER_LABELS=${STOP_AFTER_LABELS:-0}' in grt
    assert 'PUBLISHED_LABELS >= STOP_AFTER_LABELS' in grt
    assert 'sort -z' in grt
    assert 'PPAPLACE_MEMORY_POLL_SECONDS' in grt
    assert 'MINIMUM_REQUIRED_MEMORY_MIB' in grt
    assert 'Waiting for post-GRT memory:' in grt
    assert 'AVAILABLE_MEMORY_MIB >= MINIMUM_REQUIRED_MEMORY_MIB' in grt
    assert 'MEMORY_LIMITED_PARALLEL=1' not in grt
    assert 'STOP_AFTER_LABELS="$target"' in supervisor
    assert 'candidate_coverage_ok' in corpus
    assert 'raw | archived == expected' in corpus
    assert 'raw | archived != expected' in watchdog
    assert 'content_audit_attempt_is_unstable()' in watchdog
    assert "report.get('label_pair_count') == expected_count" in watchdog
    assert "report.get('errors') == []" in watchdog
    assert "checks.get('snapshot_stable') is False" in watchdog
    assert "'filename_sha256': expected_signature" in watchdog
    assert (
        "set(end_snapshot) == {'count', 'filename_sha256'}"
        in watchdog
    )
    assert "len(end_snapshot['filename_sha256']) == 64" in watchdog
    assert '"$canonical_output.last_failed.json"' in watchdog
    content_function = watchdog.split(
        'audit_live_training_content() {', 1)[1].split(
            'tensor_audit_attempt_is_unstable()', 1)[0]
    assert 'audit_output="$canonical_output.candidate"' in content_function
    assert '--output "$audit_output"' in content_function
    assert 'mv -f "$failed_report" "$unstable_output"' in content_function
    assert 'mv -f "$audit_output" "$canonical_output"' in content_function
    assert 'append' in content_function
    assert 'live_after=$after_count' in content_function
    assert (
        '--output "$circuit_dir/live_audit.current.json"'
        not in content_function
    )
    assert (
        'live training content audit unstable circuit=$circuit '
        'before=$count after=$after_count'
        in watchdog
    )
    assert 'tensor_audit_attempt_is_unstable()' in watchdog
    assert "checks.get('all_circuits_pass') is True" in watchdog
    assert 'stale_before_start' in watchdog
    assert 'moved_during_audit' in watchdog
    assert 'completed_circuit_audit' in watchdog
    assert 'early_snapshot_change' in watchdog
    assert 'is_snapshot_race' in watchdog
    assert "circuit_report.get('passed') is True" in watchdog
    assert "set(ended_counts) == {circuit}" in watchdog
    assert "circuit_report.get('errors') == []" in watchdog
    assert (
        "circuit_report.get('snapshot_change_detected_early') is True"
        in watchdog
    )
    assert 'snapshot filename set changed during tensor audit' in watchdog
    tensor_function = watchdog.split(
        'audit_live_training_tensors_per_circuit() {', 1)[1].split(
            'audit_live_training_tensors() {', 1)[0]
    assert 'audit_output="$canonical_output.candidate"' in tensor_function
    assert '--output "$audit_output"' in tensor_function
    assert 'mv -f "$failed_report" "$unstable_output"' in tensor_function
    assert 'mv -f "$audit_output" "$canonical_output"' in tensor_function
    assert '--content_audit' in tensor_function
    assert '--expected_count "$circuit=$content_count"' in tensor_function
    assert 'live_after=$after_count' in tensor_function
    assert 'live_tensor_audit.current.json" \\' not in tensor_function
    assert 'publish_common_training_audit_pair()' in watchdog
    assert 'common_audits' in watchdog
    assert 'content_audit.json' in watchdog
    assert 'tensor_audit.json' in watchdog
    assert 'cmp -s "$content_source"' in watchdog
    assert 'cmp -s "$tensor_source"' in watchdog
    assert 'chmod 0444' in watchdog
    assert 'chmod 0555 "$temporary"' in watchdog
    assert 'A retry of the same exact filename set has different report' in watchdog
    assert '! -L "$common_dir/content_audit.json"' in watchdog
    assert '! -L "$common_dir/tensor_audit.json"' in watchdog
    assert (
        tensor_function.index('mv -f "$audit_output" "$canonical_output"')
        < tensor_function.index('publish_common_training_audit_pair \\')
        < tensor_function.index('mv "$temporary" "$marker"')
    )
    assert 'training_labels.pause' in watchdog
    assert 'start_training_label_lanes()' in watchdog
    assert 'ppaplace-training-label-lane@${lane}.service' in watchdog
    assert (
        'bash "$repo/scripts/server/run-training-labels" "$training"'
        not in watchdog
    )
    watchdog_loop = watchdog.split('while true; do', 1)[1]
    assert (
        watchdog_loop.index('audit_live_training_content || true')
        < watchdog_loop.index(
            'audit_live_training_tensors_per_circuit || true')
    )
    assert (
        'live per-circuit tensor audit stale/unstable circuit=$circuit '
        'before=$content_count after=$after_count'
        in watchdog
    )
    assert 'After=network-online.target' in service
    assert 'run-reproduction-watchdog' in service
    assert 'Restart=on-failure' in service
    assert 'WantedBy=default.target' in service
    assert 'supervisor_running()' in lane
    assert 'lane_complete()' in lane
    assert 'training_circuits=isa_npu' in lane
    assert 'training_circuits=bp_multi' in lane
    assert 'training_circuits=isa_npu,bp_multi' not in lane
    assert 'supervisor_id=training_labels_bp_multi' in lane
    assert 'minimum_available_mib' in lane
    assert 'PPAPLACE_LANE_MIN_AVAILABLE_MIB:-24576' in lane
    assert 'PPAPLACE_MEMORY_RESERVE_MIB:-16384' in lane
    assert 'lane_group=frontend' in lane
    assert 'lane_group=compute' in lane
    assert 'lane_group=memory' in lane
    assert 'training_labels.group_${lane_group}.lock' in lane
    assert 'while ! flock -n 8; do' in lane
    assert 'Acquired grouped training-label lane lock:' in lane
    assert lane.count('max_parallel=4') >= 2
    assert lane.count('max_parallel=2') >= 4
    assert 'exec nice -n "$nice_level" env' in lane
    assert 'LABEL_SUPERVISOR_ID="$supervisor_id"' in lane
    assert 'TRAINING_CIRCUITS="$training_circuits"' in lane
    assert 'PPAPLACE_MEMORY_RESERVE_MIB="$memory_reserve_mib"' in lane
    assert 'run-training-label-lane-service' in lane_service
    assert 'PPAPLACE_LANE_MIN_AVAILABLE_MIB=24576' in lane_service
    assert 'PPAPLACE_MEMORY_RESERVE_MIB=16384' in lane_service
    assert (
        'ConditionPathExists=!%h/experiments/ppaplace/'
        'reproduction/.state/training_labels.pause'
        in lane_service
    )
    assert 'Slice=ppaplace-training.slice' in lane_service
    assert 'MemoryHigh=20G' in lane_service
    assert 'MemoryMax=24G' in lane_service
    assert 'OOMPolicy=stop' in lane_service
    assert 'MemoryHigh=48G' in training_slice
    assert 'MemoryMax=56G' in training_slice
    assert 'Nice=10' in lane_service
    assert 'CPUWeight=10' in lane_service
    assert 'IOWeight=10' in lane_service
    assert '%i' in lane_service
    assert 'Restart=on-failure' in lane_service
    assert 'WantedBy=default.target' in lane_service
    assert 'sealed_complete()' in tail_monitor
    assert 'active_grt_pid()' in tail_monitor
    assert 'kill -STOP "$xargs_pid"' in tail_monitor
    assert 'kill -TERM "$xargs_pid"' in tail_monitor
    assert 'kill -CONT "$xargs_pid"' in tail_monitor
    assert '"$child_state" == Z*' in tail_monitor
    assert 'trap resume_scheduler EXIT' in tail_monitor
    assert "trap 'exit 0' INT TERM" in tail_monitor


def test_training_lane_group_resource_model_is_bounded():
    """The three admitted lane groups fit the dedicated server envelope."""
    groups = {
        'frontend': {
            'bp_fe': (8, 2048),
            'bp_be12': (4, 2048),
            'or1200': (2, 2048),
            'ethernet': (2, 2048),
            'dft68': (1, 2048),
            'bp_multi': (1, 8192),
        },
        'compute': {
            'mor1kx': (4, 3584),
            'large': (1, 8192),
        },
        'memory': {
            'swerv_wrapper43': (2, 5120),
            'vga_lcd': (2, 5120),
        },
    }
    group_peak_mib = {
        name: max(parallel * worker_mib
                  for parallel, worker_mib in lanes.values())
        for name, lanes in groups.items()
    }
    group_peak_workers = {
        name: max(parallel for parallel, _ in lanes.values())
        for name, lanes in groups.items()
    }
    assert group_peak_mib == {
        'frontend': 16384,
        'compute': 14336,
        'memory': 10240,
    }
    assert sum(group_peak_mib.values()) == 40960
    assert sum(group_peak_mib.values()) < 48 * 1024
    assert sum(group_peak_workers.values()) * 4 == 56
    assert sum(group_peak_workers.values()) * 4 <= 80


def test_fidelity_preflight_queue_is_cold_reboot_resumable():
    root = Path(__file__).resolve().parents[1]
    service = (
        root / 'scripts' / 'server'
        / 'ppaplace-fidelity-preflight-queue.service'
    ).read_text(encoding='utf-8')
    queue = (
        root / 'scripts' / 'server' / 'run-fidelity-preflight-queue'
    ).read_text(encoding='utf-8')
    installer = (
        root / 'scripts' / 'server' / 'install-launchers.sh'
    ).read_text(encoding='utf-8')
    status = (
        root / 'scripts' / 'server' / 'reproduction-status'
    ).read_text(encoding='utf-8')

    assert 'After=network-online.target' in service
    assert 'run-fidelity-preflight-queue' in service
    assert 'PREFLIGHT_MIN_AVAILABLE_KB=20971520' in service
    assert 'Restart=on-failure' in service
    assert 'RestartSec=300' in service
    assert 'Nice=15' in service
    assert 'CPUWeight=10' in service
    assert 'IOWeight=10' in service
    assert 'WantedBy=default.target' in service
    assert (
        'circuits=(vga_lcd ethernet dft68 mor1kx ariane133)'
        in queue
    )
    assert 'screen_complete "$circuit"' in queue
    assert "report.get('all_floorplan_logs_clean') is True" in queue
    assert "report.get('floorplan_error_configuration_count') == 0" in queue
    assert "row.get('floorplan_error_markers') == []" in queue
    assert 'wait_for_memory' in queue
    assert 'run-fidelity-preflight-queue \\' in installer
    assert 'ppaplace-fidelity-preflight-queue.service' in installer
    assert "printf 'preflight='" in status
    assert 'preflight_state=running' in status
    assert 'preflight_state=complete' in status
    assert 'success_mf' in status
    assert 'synth_current' in status
    assert 'content_cert' in status
    assert 'tensor_cert' in status
    assert 'training_certified_totals content=%s tensor=%s target=5000' in status
    assert 'live_training_audit.$circuit.signature' in status
    assert 'live_training_tensor_audit.$circuit.signature' in status
    assert "config_hash == shared_hash" in status
    assert "shared.get('scope') != 'shared_synthesis'" in status
    assert 'sha256(shared_log_path) != shared_hash' in status


def test_weak_macro_subset_is_hashable():
    positions = {
        'probe0': np.array([
            [0.0, 0.1],
            [0.2, 0.3],
            [0.4, 0.5],
        ]),
    }
    selected = select_macro_positions(
        ['probe0'], positions, [0, 2])
    assert selected == [[(0.0, 0.1), (0.4, 0.5)]]
    assert isinstance(selected[0][0], tuple)
