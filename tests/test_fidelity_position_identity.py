import importlib.util
import json
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts.analyze_label_fidelity import (
    POSITION_IDENTITY_TOLERANCE,
    analysis_is_complete,
    placement_uniqueness_reproduced,
    tolerant_position_group_count,
)
from scripts.audit_reproduction import (
    FIDELITY_CONFIGS,
    PROVENANCE_INSTALLED_USER_UNITS,
    PROVENANCE_INSTALLED_WRAPPERS,
    PROVENANCE_WORKFLOW_PATHS,
    audit_frozen_training_certificate,
    atomic_write_json,
    fidelity_config_args,
    fidelity_flow_args,
    fidelity_flow_error_markers,
    manuscript_numeric_values_reproduced,
    synthesis_log_matches_shared,
    valid_fidelity_flow_args,
    valid_fidelity_flow_log,
    valid_fidelity_shared_floorplan_base,
    valid_rtlmp_effective_weights,
)
from scripts.summarize_rtlmp_screen import (
    canonical_float,
    floorplan_log_error_markers,
)
from scripts.prepare_chipbench_flow_overlay import prepare_overlay


class FidelityPositionIdentityTest(unittest.TestCase):
    @staticmethod
    def load_timeout_guardian_module():
        path = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'server'
            / 'guard-swerv-wl300-timeout-extension.py'
        )
        spec = importlib.util.spec_from_file_location(
            'swerv_timeout_guardian_for_test', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_timeout_guardian_accepts_openroad_completion_after_stop(self):
        guardian_module = self.load_timeout_guardian_module()
        guardian = object.__new__(guardian_module.Guardian)
        guardian.args = SimpleNamespace(
            timeout_pid=101,
            openroad_pid=202,
            health_sample_seconds=15,
        )
        guardian.validate_process_tree = mock.Mock()
        guardian.record_event = mock.Mock()

        stats = [
            {'ticks': 100},
            {'ticks': 200},
            {'ticks': 200},
            FileNotFoundError(),
        ]
        with (
            mock.patch.object(
                guardian_module, 'proc_stat', side_effect=stats),
            mock.patch.object(
                guardian_module, 'wait_state', return_value=True),
            mock.patch.object(guardian_module.time, 'sleep'),
            mock.patch.object(
                guardian_module.signal, 'SIGSTOP', 19, create=True),
            mock.patch.object(
                guardian_module.signal, 'SIGCONT', 18, create=True),
            mock.patch.object(guardian_module.os, 'kill') as kill,
        ):
            guardian.stop_timeout_safely()

        guardian.validate_process_tree.assert_called_once_with()
        kill.assert_called_once_with(101, 19)
        guardian.record_event.assert_called_once_with(
            'openroad_exited_during_post_stop_sample',
            timeout_pid=101,
            openroad_pid=202,
        )

    def test_timeout_guardian_resumes_timeout_on_no_post_stop_progress(self):
        guardian_module = self.load_timeout_guardian_module()
        guardian = object.__new__(guardian_module.Guardian)
        guardian.args = SimpleNamespace(
            timeout_pid=101,
            openroad_pid=202,
            health_sample_seconds=15,
        )
        guardian.validate_process_tree = mock.Mock()
        guardian.record_event = mock.Mock()

        stats = [
            {'ticks': 100},
            {'ticks': 200},
            {'ticks': 200},
            {'ticks': 200},
        ]
        with (
            mock.patch.object(
                guardian_module, 'proc_stat', side_effect=stats),
            mock.patch.object(
                guardian_module, 'wait_state', return_value=True),
            mock.patch.object(guardian_module.time, 'sleep'),
            mock.patch.object(
                guardian_module.signal, 'SIGSTOP', 19, create=True),
            mock.patch.object(
                guardian_module.signal, 'SIGCONT', 18, create=True),
            mock.patch.object(guardian_module.os, 'kill') as kill,
            self.assertRaisesRegex(
                RuntimeError, 'timeout resumed'),
        ):
            guardian.stop_timeout_safely()

        self.assertEqual(kill.call_args_list, [
            mock.call(101, 19),
            mock.call(101, 18),
        ])

    def test_swerv_timeout_guardian_preserves_single_route_and_seal_order(self):
        guardian_path = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'server'
            / 'guard-swerv-wl300-timeout-extension.py'
        )
        guardian = guardian_path.read_text(encoding='utf-8')

        self.assertIn(
            'scripts/server/guard-swerv-wl300-timeout-extension.py',
            PROVENANCE_WORKFLOW_PATHS)
        self.assertIn('CASE = "wt_wl_300"', guardian)
        self.assertIn('MAKE_ARGS = ["RTLMP_WIRELENGTH_WT=300"]', guardian)
        self.assertIn('FLOW_ARGS = ["SKIP_REPAIR_DESIGN=1"]', guardian)
        self.assertIn(
            '"openroad_exited_during_post_stop_sample"', guardian)
        self.assertIn(
            'and text.count("[INFO DRT-0180] Post processing.") == 1',
            guardian)
        self.assertIn(
            'and math.isfinite(errors) and errors == 0', guardian)
        self.assertIn(
            'if not self.manifest_valid():\n'
            '            raise RuntimeError('
            '"refusing process cleanup without valid manifest")',
            guardian)
        self.assertNotIn('do-route', guardian)

        execute = guardian[guardian.index('    def execute(self, preflight):'):]
        ordered_calls = [
            'self.stop_timeout_safely()',
            'self.wait_for_existing_route()',
            'self.stop_worker()',
            'self.run_finish(drt_end_epoch)',
            'self.collect()',
            'self.validate_unsealed()',
            'self.write_extension_record(preflight, drt_end_epoch)',
            'self.seal_manifest()',
            'self.retire_original_shells()',
        ]
        offsets = [execute.index(call) for call in ordered_calls]
        self.assertEqual(offsets, sorted(offsets))

    def test_watchdog_recognizes_direct_swerv_wl300_recovery(self):
        watchdog = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'server'
            / 'run-reproduction-watchdog'
        ).read_text(encoding='utf-8')
        self.assertIn(
            'canonical_swerv_wl300_recovery_active()', watchdog)
        self.assertIn(
            'canonical_fidelity_work_active()', watchdog)
        self.assertIn(
            'label_fidelity.sh swerv $fidelity 1 4', watchdog)
        self.assertIn(
            '! canonical_fidelity_work_active &&', watchdog)
        self.assertIn(
            'audits deferred while canonical SweRV wt_wl_300 recovery '
            'is active', watchdog)

    def test_fidelity_recovery_sources_are_provenance_tracked(self):
        self.assertIn(
            'scripts/server/ppaplace-label-fidelity-corpus.service',
            PROVENANCE_WORKFLOW_PATHS)
        self.assertIn(
            'ppaplace-label-fidelity-corpus.service',
            PROVENANCE_INSTALLED_USER_UNITS)
        self.assertIn(
            'scripts/server/ppaplace-reproduction-finalizer.service',
            PROVENANCE_WORKFLOW_PATHS)
        self.assertIn(
            'ppaplace-reproduction-finalizer.service',
            PROVENANCE_INSTALLED_USER_UNITS)
        self.assertIn(
            'scripts/seal_fidelity_artifact.py',
            PROVENANCE_WORKFLOW_PATHS)
        self.assertIn(
            'scripts/extend_shared_synthesis_log.py',
            PROVENANCE_WORKFLOW_PATHS)
        self.assertIn(
            'scripts/prepare_chipbench_flow_overlay.py',
            PROVENANCE_WORKFLOW_PATHS)
        self.assertIn(
            'scripts/server/run-mor1kx-halo15-b200-recovery',
            PROVENANCE_WORKFLOW_PATHS)
        self.assertIn(
            'scripts/server/ppaplace-mor1kx-halo15-b200-recovery.service',
            PROVENANCE_WORKFLOW_PATHS)
        self.assertIn(
            'run-mor1kx-halo15-b200-recovery',
            PROVENANCE_INSTALLED_WRAPPERS)
        self.assertIn(
            'ppaplace-mor1kx-halo15-b200-recovery.service',
            PROVENANCE_INSTALLED_USER_UNITS)
        self.assertIn(
            'scripts/server/run-mor1kx-certified-routing-handoff',
            PROVENANCE_WORKFLOW_PATHS)
        self.assertIn(
            'scripts/server/ppaplace-mor1kx-certified-routing-handoff.service',
            PROVENANCE_WORKFLOW_PATHS)
        self.assertIn(
            'scripts/promote_fidelity_screen_base.py',
            PROVENANCE_WORKFLOW_PATHS)
        self.assertIn(
            'scripts/audit_promoted_fidelity_base.py',
            PROVENANCE_WORKFLOW_PATHS)
        self.assertIn(
            'run-mor1kx-certified-routing-handoff',
            PROVENANCE_INSTALLED_WRAPPERS)
        self.assertIn(
            'ppaplace-mor1kx-certified-routing-handoff.service',
            PROVENANCE_INSTALLED_USER_UNITS)

    def test_reboot_units_resume_locked_supervisors(self):
        root = Path(__file__).resolve().parents[1]
        expectations = {
            'ppaplace-label-fidelity-corpus.service':
                'run-label-fidelity-corpus',
            'ppaplace-reproduction-finalizer.service':
                'run-reproduction-finalizer',
        }
        for unit_name, runner in expectations.items():
            with self.subTest(unit=unit_name):
                unit = (root / 'scripts' / 'server' / unit_name).read_text(
                    encoding='utf-8')
                self.assertIn(f'ExecStart=/usr/bin/bash %h/Code/PPAPlace/scripts/server/{runner}', unit)
                self.assertIn('Restart=on-failure', unit)
                self.assertIn('WantedBy=default.target', unit)
                if unit_name == 'ppaplace-label-fidelity-corpus.service':
                    self.assertIn('Nice=8', unit)
                    self.assertIn('CPUWeight=50', unit)
                    self.assertIn('MemoryHigh=14G', unit)
                    self.assertIn('MemoryMax=18G', unit)
                    self.assertIn('OOMPolicy=stop', unit)

                script = (root / 'scripts' / 'server' / runner).read_text(
                    encoding='utf-8')
                self.assertIn('flock -n 9', script)
                self.assertIn('runner_pid_file=', script)
                if runner == 'run-label-fidelity-corpus':
                    self.assertIn('canonical_exact200_complete()', script)
                    self.assertIn(
                        'operator_fidelity_exact200_comprehensive_audit_'
                        '20260804T0922Z.json', script)
                    self.assertIn(
                        '9cb4cea81e522740a50b80fcd7dc31bbe62821858b8b698500ed3a73af3d1ec7',
                        script)
                    self.assertIn('completed_flow_count', script)
                    self.assertIn('expected_flow_count', script)

    def test_atomic_audit_publication_creates_requested_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'nested' / 'audit.json'
            atomic_write_json(output, {'passed': True})
            self.assertEqual(
                output.read_text(encoding='utf-8'),
                '{\n  "passed": true\n}')
            self.assertFalse(Path(str(output) + '.tmp').exists())

    def test_missing_final_training_certificate_fails_completion_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            errors = []
            report = audit_frozen_training_certificate(
                directory, verify_hashes=True, errors=errors)
            self.assertFalse(report['passed'])
            self.assertEqual(errors, ['training_snapshot'])
            self.assertIn('exception', report)

    def test_screen_float_metrics_ignore_last_bit_platform_noise(self):
        self.assertEqual(
            canonical_float(2.4077798379486497),
            canonical_float(2.4077798379486492))

    def test_routed_synthesis_log_must_match_sealed_shared_log(self):
        shared = {'1_1_yosys.log': {'sha256': 'a' * 64}}
        manifest = {
            'files': {
                'logs/1_1_yosys.log': {'sha256': 'a' * 64},
            },
        }
        self.assertTrue(synthesis_log_matches_shared(manifest, shared))
        manifest['files']['logs/1_1_yosys.log']['sha256'] = 'b' * 64
        self.assertFalse(synthesis_log_matches_shared(manifest, shared))
        self.assertFalse(synthesis_log_matches_shared({}, shared))

    @staticmethod
    def _valid_flow_log(circuit='isa_npu', config='wt_outline_hi'):
        return '\n'.join([
            f'[{circuit}/{config}] floorplan -> floorplan',
            'Running floorplan.tcl, stage 2_1_floorplan',
            'Running macro_place.tcl, stage 2_3_floorplan_macro',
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
        ])

    def test_fidelity_flow_log_rejects_hidden_tool_errors(self):
        clean = self._valid_flow_log()
        self.assertTrue(valid_fidelity_flow_log(
            clean, 'isa_npu', 'wt_outline_hi'))
        dirty = (
            clean
            + '\n[ERROR PDN-0179] Unable to repair all channels.'
            + '\npdngen command failed: PDN-0179\n'
        )
        self.assertFalse(valid_fidelity_flow_log(
            dirty, 'isa_npu', 'wt_outline_hi'))
        self.assertEqual(
            [item['line_number']
             for item in fidelity_flow_error_markers(dirty)],
            [15, 16])

    def test_fidelity_flow_log_requires_verified_shared_floorplan_base(self):
        direct = self._valid_flow_log()
        shared = direct.replace(
            'Running floorplan.tcl, stage 2_1_floorplan\n', '')

        self.assertFalse(valid_fidelity_flow_log(
            shared, 'isa_npu', 'wt_outline_hi'))
        self.assertTrue(valid_fidelity_flow_log(
            shared, 'isa_npu', 'wt_outline_hi',
            shared_floorplan_base=True))
        self.assertFalse(valid_fidelity_flow_log(
            shared.replace(
                'Running macro_place.tcl, stage 2_3_floorplan_macro\n', ''),
            'isa_npu', 'wt_outline_hi',
            shared_floorplan_base=True))

    def test_fidelity_flow_log_keeps_drt_drc_diagnostics_distinct(self):
        diagnostic = (
            'ERROR: net net56 has via on via3 conect with multiple wires '
            'on layer metal3\n'
        )
        self.assertEqual(fidelity_flow_error_markers(diagnostic), [])
        self.assertTrue(valid_fidelity_flow_log(
            self._valid_flow_log() + '\n' + diagnostic,
            'isa_npu', 'wt_outline_hi'))

    def test_floorplan_error_markers_fail_closed(self):
        self.assertEqual(
            floorplan_log_error_markers(
                '[WARNING PDN-0178] Remaining channel\n'
                'Elapsed time: 1:23\n'),
            [])
        markers = floorplan_log_error_markers(
            '[ERROR PDN-0179] Unable to repair all channels.\n'
            'pdngen command failed: PDN-0179\n')
        self.assertEqual([item['line_number'] for item in markers], [1, 2])

    def test_screen_rejects_dirty_floorplan_logs_before_reuse(self):
        helper = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'server'
            / 'screen-rtlmp-floorplans'
        ).read_text(encoding='utf-8')
        self.assertIn(
            'floorplan_log_clean "$OUTPUT_DIR/$name.floorplan.log"',
            helper)
        self.assertEqual(
            helper.count(
                'reject_dirty_floorplan_log "$name"'),
            2)
        self.assertIn(
            "manifest.get('all_floorplan_logs_clean') is not True",
            helper)
        self.assertIn(
            'base_variant=${SCREEN_BASE_VARIANT:-screen_shared_floorplan_base}',
            helper)

    def test_screen_records_and_translates_symmetric_macro_baselines(self):
        helper = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'server'
            / 'screen-rtlmp-floorplans'
        ).read_text(encoding='utf-8')
        self.assertIn('PPAPLACE_MACRO_HALO=*', helper)
        self.assertIn(
            '"MACRO_PLACE_HALO=$value $value"', helper)
        self.assertIn('PPAPLACE_MACRO_CHANNEL=*', helper)
        self.assertIn(
            '"MACRO_PLACE_CHANNEL=$value $value"', helper)
        self.assertIn(
            'FLOW_VARIANT="$variant" '
            '"${effective_make_args[@]}" floorplan',
            helper)

    def test_dft68_halo15_baseline_matches_workflow_and_audit(self):
        expected = [
            'RTLMP_WIRELENGTH_WT=1000',
            'RTLMP_NOTCH_WT=100',
            'RTLMP_OUTLINE_WT=30',
            'PPAPLACE_MACRO_HALO=15',
        ]
        self.assertEqual(
            fidelity_config_args('dft68', 'wt_wl_notch'), expected)
        workflow = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'label_fidelity.sh'
        ).read_text(encoding='utf-8')
        self.assertIn(
            'CONFIGS[$index]+=" PPAPLACE_MACRO_HALO=15"',
            workflow)
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'macro.log'
            log.write_text(
                'rtl_macro_placer -halo_width 15 -halo_height 15 '
                '-area_weight 0.1 -wirelength_weight 1000 '
                '-outline_weight 30 -boundary_weight 50 '
                '-notch_weight 100 -target_dead_space 0.05\n',
                encoding='utf-8')
            self.assertTrue(valid_rtlmp_effective_weights(
                str(log), 'dft68', 'wt_wl_notch'))
            log.write_text(
                log.read_text(encoding='utf-8').replace(
                    '-halo_height 15', '-halo_height 10'),
                encoding='utf-8')
            self.assertFalse(valid_rtlmp_effective_weights(
                str(log), 'dft68', 'wt_wl_notch'))

    def test_ethernet_fixed_macro_halo_baseline_matches_workflow_and_audit(
            self):
        expected = [
            'RTLMP_BOUNDARY_WT=500',
            'PPAPLACE_MACRO_HALO=15',
        ]
        self.assertEqual(
            fidelity_config_args('ethernet', 'wt_bound_hi'), expected)
        self.assertEqual(
            fidelity_config_args('ethernet', 'wt_wl_notch'), [
                'RTLMP_WIRELENGTH_WT=1000',
                'RTLMP_NOTCH_WT=100',
                'RTLMP_OUTLINE_WT=30',
                'PPAPLACE_MACRO_HALO=15',
            ])
        workflow = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'label_fidelity.sh'
        ).read_text(encoding='utf-8')
        ethernet_block = workflow.split(
            'if [[ $CIRCUIT == ethernet ]]; then', 1)[1].split(
                '\nfi', 1)[0]
        self.assertIn(
            'wt_wl_notch RTLMP_WIRELENGTH_WT=1000 '
            'RTLMP_NOTCH_WT=100 RTLMP_OUTLINE_WT=30',
            ethernet_block)
        self.assertIn(
            'CONFIGS[$index]+=" PPAPLACE_MACRO_HALO=15"',
            ethernet_block)
        self.assertEqual(
            fidelity_flow_args('ethernet'), ['PLACE_DENSITY=0.80'])
        self.assertEqual(
            fidelity_flow_args('mor1kx'), ['PLACE_DENSITY=0.80'])
        self.assertEqual(fidelity_flow_args('dft68'), [])
        self.assertIn(
            'FLOW_ARGS=("PLACE_DENSITY=0.80")', workflow)
        self.assertIn(
            '"${downstream_args[@]}" "$target"', workflow)
        self.assertIn(
            'if [[ $stage != floorplan ]]; then', workflow)
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'macro.log'
            log.write_text(
                'rtl_macro_placer -halo_width 15 -halo_height 15 '
                '-area_weight 0.1 -wirelength_weight 100 '
                '-outline_weight 100 -boundary_weight 500 '
                '-notch_weight 10 -target_dead_space 0.05\n',
                encoding='utf-8')
            self.assertTrue(valid_rtlmp_effective_weights(
                str(log), 'ethernet', 'wt_bound_hi'))
            log.write_text(
                log.read_text(encoding='utf-8').replace(
                    '-halo_height 15', '-halo_height 10'),
                encoding='utf-8')
            self.assertFalse(valid_rtlmp_effective_weights(
                str(log), 'ethernet', 'wt_bound_hi'))
            log.write_text(
                'rtl_macro_placer -halo_width 15 -halo_height 15 '
                '-area_weight 0.1 -wirelength_weight 1000 '
                '-outline_weight 30 -boundary_weight 50 '
                '-notch_weight 100 -target_dead_space 0.05\n',
                encoding='utf-8')
            self.assertTrue(valid_rtlmp_effective_weights(
                str(log), 'ethernet', 'wt_wl_notch'))

    def test_ethernet_runtime_density_is_verified_without_changing_screen(
            self):
        clean = (
            self._valid_flow_log('ethernet', 'wt_default')
            + '\nglobal_placement -density 0.8 -routability_driven\n'
        )
        self.assertTrue(valid_fidelity_flow_args(clean, 'ethernet'))
        self.assertFalse(valid_fidelity_flow_args(
            clean.replace('-density 0.8', '-density 0.6'),
            'ethernet'))
        self.assertFalse(valid_fidelity_flow_args(
            clean + 'global_placement -density 0.8\n',
            'ethernet'))
        self.assertTrue(valid_fidelity_flow_args(
            self._valid_flow_log('dft68', 'wt_default'), 'dft68'))

        mor_clean = (
            self._valid_flow_log('mor1kx', 'wt_default')
            + '\nglobal_placement -density 0.8 -routability_driven\n'
        )
        self.assertTrue(valid_fidelity_flow_args(mor_clean, 'mor1kx'))
        self.assertFalse(valid_fidelity_flow_args(
            mor_clean.replace('-density 0.8', '-density 0.6'),
            'mor1kx'))
        self.assertFalse(valid_fidelity_flow_args(
            mor_clean + 'global_placement -density 0.8\n', 'mor1kx'))

    def test_swerv_wl300_repair_skip_is_config_local_and_audited(self):
        self.assertEqual(
            fidelity_flow_args('swerv', 'wt_wl_300'),
            [
                'SKIP_REPAIR_DESIGN=1',
                'PLACE_DENSITY_LB_ADDON=0.67',
            ])
        self.assertEqual(fidelity_flow_args('swerv', 'wt_default'), [])
        clean = (
            self._valid_flow_log('swerv', 'wt_wl_300')
            + '\nSkipping pre-CTS repair_design by explicit request.\n'
            + 'Placement density is 0.6570938205718995, computed from '
            'PLACE_DENSITY_LB_ADDON 0.10 and lower bound '
            '0.607882022857666\n'
            + 'Placement density is 0.8071369460225106, computed from '
            'PLACE_DENSITY_LB_ADDON 0.67 and lower bound '
            '0.38526347279548645\n'
            + 'global_placement -density 0.8071369460225106 '
            '-routability_driven -timing_driven\n'
        )
        self.assertTrue(valid_fidelity_flow_args(
            clean, 'swerv', 'wt_wl_300'))
        self.assertFalse(valid_fidelity_flow_args(
            clean.replace(
                'Skipping pre-CTS repair_design by explicit request.', ''),
            'swerv', 'wt_wl_300'))
        self.assertFalse(valid_fidelity_flow_args(
            clean + 'Skipping pre-CTS repair_design by explicit request.\n',
            'swerv', 'wt_wl_300'))
        self.assertFalse(valid_fidelity_flow_args(
            clean.replace(
                'PLACE_DENSITY_LB_ADDON 0.67',
                'PLACE_DENSITY_LB_ADDON 0.10'),
            'swerv', 'wt_wl_300'))
        self.assertFalse(valid_fidelity_flow_args(
            clean.replace(
                'global_placement -density 0.8071369460225106',
                'global_placement -density 0.4567371255159378'),
            'swerv', 'wt_wl_300'))
        self.assertFalse(valid_fidelity_flow_args(
            clean, 'swerv', 'wt_default'))

        workflow = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'label_fidelity.sh'
        ).read_text(encoding='utf-8')
        self.assertIn('SKIP_REPAIR_DESIGN=1', workflow)
        self.assertIn('PLACE_DENSITY_LB_ADDON=0.67', workflow)
        self.assertIn('SCRIPTS_DIR="$FLOW_SCRIPTS_DIR"', workflow)
        self.assertIn('select_flow_args "$name"', workflow)
        self.assertIn('"${flow_args[@]}"', workflow)

    def test_chipbench_flow_overlay_is_immutable_and_source_preserving(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            output = root / 'output'
            source.mkdir()
            original = (
                'proc repair_design_helper {} {\n'
                '  puts "Perform buffer insertion and gate resizing..."\n\n'
                '  set additional_args ""\n'
                '  append_env_var additional_args MATCH_CELL_FOOTPRINT '
                '-match_cell_footprint 0\n'
                '  log_cmd repair_design {*}$additional_args\n'
                '}\n'
            )
            (source / 'util.tcl').write_text(original, encoding='utf-8')
            (source / 'load.tcl').write_text(
                'source $::env(SCRIPTS_DIR)/util.tcl\n',
                encoding='utf-8')

            overlay = Path(prepare_overlay(source, output))
            self.assertEqual(
                (source / 'util.tcl').read_text(encoding='utf-8'),
                original)
            patched = (overlay / 'util.tcl').read_text(encoding='utf-8')
            self.assertIn(
                'append_env_var additional_args '
                'REPAIR_DESIGN_MAX_WIRE_LENGTH -max_wire_length 1',
                patched)
            self.assertIn(
                'append_env_var additional_args '
                'REPAIR_DESIGN_MAX_UTILIZATION -max_utilization 1',
                patched)
            self.assertIn(
                'if {[env_var_exists_and_non_empty SKIP_REPAIR_DESIGN] '
                '&& $::env(SKIP_REPAIR_DESIGN) == 1}',
                patched)
            self.assertIn(
                'Skipping pre-CTS repair_design by explicit request.',
                patched)
            self.assertEqual(
                Path(prepare_overlay(source, output)), overlay)
            manifest = json.loads(
                (overlay / 'overlay_manifest.json').read_text(
                    encoding='utf-8'))
            self.assertTrue(manifest['passed'])
            self.assertEqual(
                manifest['patch_version'],
                'repair_design_controls_v3')
            self.assertIn('util.tcl', manifest['members'])

    def test_isa_outline_hi_clean_pdn_replacement_matches_workflow_and_audit(
            self):
        expected = [
            'RTLMP_OUTLINE_WT=1000',
            'RTLMP_WIRELENGTH_WT=300',
        ]
        self.assertEqual(
            fidelity_config_args('isa_npu', 'wt_outline_hi'), expected)
        workflow = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'label_fidelity.sh'
        ).read_text(encoding='utf-8')
        self.assertIn(
            'CONFIGS[$index]="wt_outline_hi '
            'RTLMP_OUTLINE_WT=1000 RTLMP_WIRELENGTH_WT=300"',
            workflow)
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'macro.log'
            log.write_text(
                'rtl_macro_placer -halo_width 2 -halo_height 2 '
                '-area_weight 0.1 -wirelength_weight 300 '
                '-outline_weight 1000 -boundary_weight 50 '
                '-notch_weight 10 -target_dead_space 0.05\n',
                encoding='utf-8')
            self.assertTrue(valid_rtlmp_effective_weights(
                str(log), 'isa_npu', 'wt_outline_hi'))
            log.write_text(
                log.read_text(encoding='utf-8').replace(
                    '-wirelength_weight 300', '-wirelength_weight 100'),
                encoding='utf-8')
            self.assertFalse(valid_rtlmp_effective_weights(
                str(log), 'isa_npu', 'wt_outline_hi'))

    def test_ariane_wl300_pdn_repair_matches_audit(self):
        expected = [
            'RTLMP_WIRELENGTH_WT=300',
            'RTLMP_OUTLINE_WT=30',
        ]
        self.assertEqual(
            fidelity_config_args('ariane133', 'wt_wl_300'),
            expected)
        runner = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'label_fidelity.sh'
        ).read_text(encoding='utf-8')
        self.assertIn(
            'CONFIGS[$index]="wt_wl_300 '
            'RTLMP_WIRELENGTH_WT=300 RTLMP_OUTLINE_WT=30"',
            runner)

    def test_ariane_dead_space_repair_matches_workflow_and_audit(self):
        expected = [
            'RTLMP_DEAD_SPACE=0.30',
            'RTLMP_OUTLINE_WT=300',
        ]
        self.assertEqual(
            fidelity_config_args('ariane133', 'wt_dead_hi'), expected)
        workflow = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'label_fidelity.sh'
        ).read_text(encoding='utf-8')
        self.assertIn(
            'CONFIGS[$index]="wt_dead_hi '
            'RTLMP_DEAD_SPACE=0.30 RTLMP_OUTLINE_WT=300"',
            workflow)
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'macro.log'
            log.write_text(
                'rtl_macro_placer -halo_width 2 -halo_height 2 '
                '-area_weight 0.1 -wirelength_weight 100 '
                '-outline_weight 300 -boundary_weight 50 '
                '-notch_weight 10 -target_dead_space 0.30\n',
                encoding='utf-8')
            self.assertTrue(valid_rtlmp_effective_weights(
                str(log), 'ariane133', 'wt_dead_hi'))
            log.write_text(
                log.read_text(encoding='utf-8').replace(
                    '-outline_weight 300', '-outline_weight 100'),
                encoding='utf-8')
            self.assertFalse(valid_rtlmp_effective_weights(
                str(log), 'ariane133', 'wt_dead_hi'))

    def test_ariane_wlbound_boundary300_repair_matches_workflow_and_audit(
            self):
        expected = [
            'RTLMP_WIRELENGTH_WT=1000',
            'RTLMP_BOUNDARY_WT=300',
            'RTLMP_OUTLINE_WT=300',
        ]
        self.assertEqual(
            fidelity_config_args('ariane133', 'wt_wl_bound'), expected)
        workflow = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'label_fidelity.sh'
        ).read_text(encoding='utf-8')
        self.assertIn(
            'CONFIGS[$index]="wt_wl_bound '
            'RTLMP_WIRELENGTH_WT=1000 RTLMP_BOUNDARY_WT=300 '
            'RTLMP_OUTLINE_WT=300"',
            workflow)
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'macro.log'
            log.write_text(
                'rtl_macro_placer -halo_width 2 -halo_height 2 '
                '-area_weight 0.1 -wirelength_weight 1000 '
                '-outline_weight 300 -boundary_weight 300 '
                '-notch_weight 10 -target_dead_space 0.05\n',
                encoding='utf-8')
            self.assertTrue(valid_rtlmp_effective_weights(
                str(log), 'ariane133', 'wt_wl_bound'))
            log.write_text(
                log.read_text(encoding='utf-8').replace(
                    '-boundary_weight 300', '-boundary_weight 500'),
                encoding='utf-8')
            self.assertFalse(valid_rtlmp_effective_weights(
                str(log), 'ariane133', 'wt_wl_bound'))

    def test_ariane_compact_boundary300_repair_matches_workflow_and_audit(
            self):
        expected = [
            'RTLMP_AREA_WT=1.0',
            'RTLMP_DEAD_SPACE=0.01',
            'RTLMP_BOUNDARY_WT=300',
        ]
        self.assertEqual(
            fidelity_config_args('ariane133', 'wt_compact'), expected)
        workflow = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'label_fidelity.sh'
        ).read_text(encoding='utf-8')
        self.assertIn(
            'CONFIGS[$index]="wt_compact '
            'RTLMP_AREA_WT=1.0 RTLMP_DEAD_SPACE=0.01 '
            'RTLMP_BOUNDARY_WT=300"',
            workflow)
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'macro.log'
            log.write_text(
                'rtl_macro_placer -halo_width 2 -halo_height 2 '
                '-area_weight 1.0 -wirelength_weight 100 '
                '-outline_weight 100 -boundary_weight 300 '
                '-notch_weight 10 -target_dead_space 0.01\n',
                encoding='utf-8')
            self.assertTrue(valid_rtlmp_effective_weights(
                str(log), 'ariane133', 'wt_compact'))
            log.write_text(
                log.read_text(encoding='utf-8').replace(
                    '-boundary_weight 300', '-boundary_weight 500'),
                encoding='utf-8')
            self.assertFalse(valid_rtlmp_effective_weights(
                str(log), 'ariane133', 'wt_compact'))

    def test_ariane_bound_outline_boundary300_repair_matches_workflow_and_audit(
            self):
        expected = [
            'RTLMP_BOUNDARY_WT=300',
            'RTLMP_OUTLINE_WT=1000',
        ]
        self.assertEqual(
            fidelity_config_args(
                'ariane133', 'wt_bound_outline'), expected)
        workflow = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'label_fidelity.sh'
        ).read_text(encoding='utf-8')
        self.assertIn(
            'CONFIGS[$index]="wt_bound_outline '
            'RTLMP_BOUNDARY_WT=300 RTLMP_OUTLINE_WT=1000"',
            workflow)
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'macro.log'
            log.write_text(
                'rtl_macro_placer -halo_width 2 -halo_height 2 '
                '-area_weight 0.1 -wirelength_weight 100 '
                '-outline_weight 1000 -boundary_weight 300 '
                '-notch_weight 10 -target_dead_space 0.05\n',
                encoding='utf-8')
            self.assertTrue(valid_rtlmp_effective_weights(
                str(log), 'ariane133', 'wt_bound_outline'))
            log.write_text(
                log.read_text(encoding='utf-8').replace(
                    '-boundary_weight 300', '-boundary_weight 500'),
                encoding='utf-8')
            self.assertFalse(valid_rtlmp_effective_weights(
                str(log), 'ariane133', 'wt_bound_outline'))

    def test_exact_duplicates_share_a_group(self):
        self.assertEqual(
            tolerant_position_group_count(
                [(0.0, 0.0), (0.0, 0.0), (0.5, 0.5)]),
            2)

    def test_manufacturing_grid_shift_is_near_duplicate(self):
        self.assertEqual(
            tolerant_position_group_count([
                (0.0, 0.0),
                (POSITION_IDENTITY_TOLERANCE / 100.0, 0.0),
                (0.5, 0.5),
            ]),
            2)

    def test_meaningful_shift_is_distinct(self):
        self.assertEqual(
            tolerant_position_group_count([
                (0.0, 0.0),
                (2.0 * POSITION_IDENTITY_TOLERANCE, 0.0),
                (0.5, 0.5),
            ]),
            3)

    def test_transitive_near_duplicates_share_a_group(self):
        step = 0.75 * POSITION_IDENTITY_TOLERANCE
        self.assertEqual(
            tolerant_position_group_count([
                (0.0, 0.0),
                (step, 0.0),
                (2.0 * step, 0.0),
            ]),
            1)

    def test_swerv_probe_supervisor_passes_one_candidate_entry(self):
        supervisor = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'server'
            / 'run-swerv-repair-probes'
        ).read_text(encoding='utf-8')

        self.assertIn(
            'candidate_entry="$name ${make_args[*]}"', supervisor)
        self.assertIn(
            'swerv "$raw_root" "$probe_dir" "$candidate_entry"', supervisor)
        self.assertNotIn(
            'swerv "$raw_root" "$probe_dir" "$name" "${make_args[@]}"',
            supervisor)

        screen_wrapper = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'server'
            / 'screen-rtlmp-floorplans'
        ).read_text(encoding='utf-8')
        self.assertIn(
            "manifest.get('candidate_count') != 1", screen_wrapper)
        self.assertNotIn(
            "manifest.get('configuration_count') != 1", screen_wrapper)

    def test_screen_timeout_defaults_match_production_workflow(self):
        root = Path(__file__).resolve().parents[1]
        screen_wrapper = (
            root / 'scripts' / 'server' / 'screen-rtlmp-floorplans'
        ).read_text(encoding='utf-8')
        fidelity_workflow = (
            root / 'scripts' / 'label_fidelity.sh'
        ).read_text(encoding='utf-8')

        self.assertIn(
            'FLOORPLAN_TIMEOUT=${FLOORPLAN_TIMEOUT:-21600}',
            fidelity_workflow)
        self.assertIn(
            'if [[ $CIRCUIT == swerv ]]; then',
            fidelity_workflow)
        self.assertIn(
            'PLACE_TIMEOUT=${PLACE_TIMEOUT:-86400}',
            fidelity_workflow)
        self.assertIn(
            'PLACE_TIMEOUT=${PLACE_TIMEOUT:-21600}',
            fidelity_workflow)
        self.assertIn(
            '"${FLOORPLAN_TIMEOUT:-21600}"', screen_wrapper)
        self.assertIn(
            'SYNTH_TIMEOUT=${SYNTH_TIMEOUT:-21600}',
            fidelity_workflow)
        self.assertIn(
            '"${SYNTH_TIMEOUT:-21600}"', screen_wrapper)

    def test_mor1kx_dead_space_collision_override_matches_audit(self):
        expected = [
            'RTLMP_DEAD_SPACE=0.80',
            'RTLMP_BOUNDARY_WT=30',
            'PPAPLACE_MACRO_HALO=15',
        ]
        self.assertEqual(
            fidelity_config_args('mor1kx', 'wt_dead_hi'), expected)

        workflow = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'label_fidelity.sh'
        ).read_text(encoding='utf-8')
        self.assertIn(
            'wt_dead_hi RTLMP_DEAD_SPACE=0.80 '
            'RTLMP_BOUNDARY_WT=30',
            workflow)

    def test_mor1kx_collision_repaired_tail_and_halo_match_audit(self):
        expected = {
            'wt_bound_hi': ['RTLMP_BOUNDARY_WT=200'],
            'wt_area_wl': [
                'RTLMP_AREA_WT=1',
                'RTLMP_WIRELENGTH_WT=1000',
            ],
            'wt_wl_bound': ['RTLMP_BOUNDARY_WT=20'],
            'wt_compact': [
                'RTLMP_BOUNDARY_WT=50',
                'RTLMP_WIRELENGTH_WT=200',
            ],
            'wt_spread': ['RTLMP_BOUNDARY_WT=100'],
            'wt_wl_notch': [
                'RTLMP_WIRELENGTH_WT=1000',
                'RTLMP_NOTCH_WT=100',
                'RTLMP_OUTLINE_WT=300',
            ],
            'wt_bound_outline': ['RTLMP_OUTLINE_WT=300'],
            'wt_all_lo': [
                'RTLMP_DEAD_SPACE=0.50',
                'RTLMP_OUTLINE_WT=30',
            ],
        }
        for config, args in expected.items():
            self.assertEqual(
                fidelity_config_args('mor1kx', config),
                args + ['PPAPLACE_MACRO_HALO=15'])

        root = Path(__file__).resolve().parents[1]
        workflow = (
            root / 'scripts' / 'label_fidelity.sh'
        ).read_text(encoding='utf-8')
        handoff = (
            root / 'scripts' / 'server'
            / 'run-mor1kx-certified-routing-handoff'
        ).read_text(encoding='utf-8')
        for config, args in expected.items():
            argument_text = ' '.join([config, *args])
            self.assertIn(argument_text, workflow)
            for argument in [*args, 'PPAPLACE_MACRO_HALO=15']:
                self.assertIn(repr(argument), handoff)
        self.assertEqual(handoff.count("('wt_"), 20)
        self.assertIn(
            "('wt_dead_hi', ['RTLMP_DEAD_SPACE=0.80', "
            "'RTLMP_BOUNDARY_WT=30'",
            handoff)
        self.assertIn(
            "('wt_compact', ['RTLMP_BOUNDARY_WT=50', "
            "'RTLMP_WIRELENGTH_WT=200'",
            handoff)
        self.assertIn(
            "('wt_wl_notch', ['RTLMP_WIRELENGTH_WT=1000', "
            "'RTLMP_NOTCH_WT=100'",
            handoff)

    def test_mor1kx_outline_low_repair_matches_audit(self):
        expected = [
            'RTLMP_OUTLINE_WT=30',
            'PPAPLACE_MACRO_HALO=15',
        ]
        self.assertEqual(
            fidelity_config_args('mor1kx', 'wt_outline_lo'), expected)

        workflow = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'label_fidelity.sh'
        ).read_text(encoding='utf-8')
        self.assertIn(
            'wt_outline_lo RTLMP_OUTLINE_WT=30',
            workflow)

    def test_mor1kx_halo15_boundary200_recovery_is_boot_resumable(self):
        root = Path(__file__).resolve().parents[1]
        recovery = (
            root / 'scripts' / 'server'
            / 'run-mor1kx-halo15-b200-recovery'
        ).read_text(encoding='utf-8')
        unit = (
            root / 'scripts' / 'server'
            / 'ppaplace-mor1kx-halo15-b200-recovery.service'
        ).read_text(encoding='utf-8')
        installer = (
            root / 'scripts' / 'server' / 'install-launchers.sh'
        ).read_text(encoding='utf-8')

        self.assertEqual(recovery.count("PPAPLACE_MACRO_HALO=15'"), 20)
        self.assertIn(
            "'wt_bound_hi RTLMP_BOUNDARY_WT=200 "
            "PPAPLACE_MACRO_HALO=15'",
            recovery)
        self.assertIn(
            "'wt_outline_lo RTLMP_OUTLINE_WT=30 "
            "PPAPLACE_MACRO_HALO=15'",
            recovery)
        self.assertIn('validate_prefix_certificate', recovery)
        self.assertIn('validate_outline30_certificate', recovery)
        self.assertIn(
            '0f1090c76184670940005d12a201ec8add1a3d86fbf0c6d8892fd3ebac8250c0',
            recovery)
        self.assertIn('certificate_passes', recovery)
        self.assertIn('--stability_seconds 15', recovery)
        self.assertIn(
            'OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}',
            recovery)
        self.assertIn('flock -n 9', recovery)
        self.assertNotIn('screens/mor1kx_production20', recovery)
        self.assertNotIn('scripts/label_fidelity.sh', recovery)

        self.assertIn('Type=oneshot', unit)
        self.assertIn('Restart=on-abnormal', unit)
        self.assertIn('MemoryHigh=3G', unit)
        self.assertIn('MemoryMax=5G', unit)
        self.assertIn(
            'ppaplace-mor1kx-halo15-b200-recovery.service',
            installer)
        self.assertIn(
            'run-mor1kx-halo15-b200-recovery',
            installer)

    def test_mor1kx_certified_handoff_is_fail_closed_and_boot_resumable(self):
        root = Path(__file__).resolve().parents[1]
        handoff = (
            root / 'scripts' / 'server'
            / 'run-mor1kx-certified-routing-handoff'
        ).read_text(encoding='utf-8')
        unit = (
            root / 'scripts' / 'server'
            / 'ppaplace-mor1kx-certified-routing-handoff.service'
        ).read_text(encoding='utf-8')
        installer = (
            root / 'scripts' / 'server' / 'install-launchers.sh'
        ).read_text(encoding='utf-8')

        self.assertIn("report.get('configs') == expected_names", handoff)
        self.assertIn("stat.S_IMODE(snapshot_dir.stat().st_mode) != 0o555", handoff)
        self.assertIn("observed == expected_args", handoff)
        self.assertIn("all(hardlinks.values())", handoff)
        self.assertIn("os.link(snapshot_dir / name, temporary / name)", handoff)
        self.assertIn("all_members_hardlinked_to_certificate_snapshot", handoff)
        self.assertIn('MOR1KX_ROUTE_MIN_AVAILABLE_KB:-25165824', handoff)
        self.assertLess(
            handoff.index('promotion_output=$(promote_certified_screen)'),
            handoff.index('scripts/label_fidelity.sh'))
        self.assertIn('Type=simple', unit)
        self.assertIn('Restart=on-failure', unit)
        self.assertIn('KillMode=control-group', unit)
        self.assertIn('run-mor1kx-certified-routing-handoff', installer)

    def test_screen_reuses_invariant_base_and_resumes_complete_candidates(self):
        screen_wrapper = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'server'
            / 'screen-rtlmp-floorplans'
        ).read_text(encoding='utf-8')

        self.assertIn('candidate_complete()', screen_wrapper)
        self.assertIn(
            'reusing complete screened floorplan', screen_wrapper)
        self.assertNotIn(
            'rm -f -- "$OUTPUT_DIR"/*.def', screen_wrapper)
        self.assertIn(
            'FLOW_VARIANT="$base_variant" \\\n'
            '        2_2_floorplan_io',
            screen_wrapper)
        self.assertIn(
            'for file in 2_1_floorplan.odb 2_1_floorplan.sdc \\\n'
            '                2_2_floorplan_io.odb',
            screen_wrapper)
        self.assertIn(
            'cp -a "$base_result/$file" "$current_result/$file"',
            screen_wrapper)

    def test_routed_fidelity_reuses_sealed_invariant_base(self):
        fidelity_workflow = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'label_fidelity.sh'
        ).read_text(encoding='utf-8')

        self.assertIn(
            'FLOORPLAN_BASE_VARIANT="fidelity_shared_floorplan_base"',
            fidelity_workflow)
        self.assertIn(
            'FLOW_VARIANT="$FLOORPLAN_BASE_VARIANT" '
            '2_2_floorplan_io',
            fidelity_workflow)
        self.assertIn(
            "'scope': 'shared_floorplan_base'",
            fidelity_workflow)
        self.assertIn(
            'sealed_floorplan_base_reusable()', fidelity_workflow)
        self.assertIn(
            'valid_fidelity_shared_floorplan_base(', fidelity_workflow)
        self.assertIn(
            "manifest.get('shared_synthesis_input_files')",
            fidelity_workflow)
        self.assertIn(
            "'shared_synthesis_input_files':",
            fidelity_workflow)
        self.assertIn(
            'reusing sealed synthesis-linked shared floorplan base',
            fidelity_workflow)
        self.assertIn(
            "'2_1_floorplan.odb'", fidelity_workflow)
        self.assertIn(
            "'2_1_floorplan.sdc'", fidelity_workflow)
        self.assertIn(
            "'2_2_floorplan_io.odb'", fidelity_workflow)
        self.assertIn(
            'cp -a "$FLOORPLAN_BASE_ARTIFACT_DIR/$synth_file" \\\n'
            '            "$result_dir/$synth_file"',
            fidelity_workflow)
        self.assertIn(
            'run_stage floorplan "$FLOORPLAN_TIMEOUT" floorplan',
            fidelity_workflow)
        self.assertIn(
            'local effective_drt_timeout=$DRT_TIMEOUT',
            fidelity_workflow)
        self.assertIn(
            'effective_drt_timeout=$SWERV_WL300_DRT_TIMEOUT',
            fidelity_workflow)
        self.assertIn(
            'run_stage drt "$effective_drt_timeout" route',
            fidelity_workflow)
        self.assertIn(
            "'1_1_yosys.log', 'synthesis.log'", fidelity_workflow)
        self.assertIn(
            'artifact_uses_current_shared_synthesis', fidelity_workflow)
        self.assertIn(
            'if [[ $PURGE_SHARED_FLOW_ARTIFACTS == 1 ]]',
            fidelity_workflow)

    def test_live_fidelity_audit_enforces_shared_synthesis_log(self):
        live_audit = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'audit_live_fidelity.py'
        ).read_text(encoding='utf-8')

        self.assertIn(
            'synthesis_log_matches_shared(', live_audit)
        self.assertIn(
            "'shared_synthesis_log_valid_for_completed_flows'",
            live_audit)
        self.assertIn(
            "'completed_flows_match_shared_synthesis'", live_audit)
        self.assertIn(
            "'synthesis_log_sha256':", live_audit)
        self.assertIn(
            'valid_fidelity_shared_floorplan_base(', live_audit)
        self.assertIn(
            'shared_floorplan_base=shared_floorplan_base_valid',
            live_audit)
        self.assertIn(
            "'shared_floorplan_base_valid_for_reused_flows'",
            live_audit)

    def test_watchdog_publishes_only_stable_fidelity_audits(self):
        watchdog = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'server'
            / 'run-reproduction-watchdog'
        ).read_text(encoding='utf-8')

        self.assertIn('fidelity_audit_signature()', watchdog)
        self.assertIn(
            "*/_shared_synthesis/manifest.json", watchdog)
        self.assertIn(
            "*/_shared_floorplan_base/base_manifest.json", watchdog)
        self.assertIn(
            '"$repo/scripts/audit_reproduction.py"', watchdog)
        self.assertIn(
            '"$repo/ppaplace/data.py"', watchdog)
        self.assertIn(
            'live_audit.current.json.tmp.$$', watchdog)
        self.assertIn(
            'end_signature=$(fidelity_audit_signature)', watchdog)
        self.assertIn(
            'live fidelity content audit unstable before=', watchdog)
        self.assertIn(
            'mv "$audit_output" '
            '"$root/label_fidelity/live_audit.current.json"',
            watchdog)

    def test_comprehensive_audit_verifies_reused_shared_floorplan_base(self):
        reproduction_audit = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'audit_reproduction.py'
        ).read_text(encoding='utf-8')

        self.assertIn(
            'shared_floorplan_base=shared_floorplan_base_valid',
            reproduction_audit)
        self.assertIn(
            "'shared_floorplan_base_valid_if_used'",
            reproduction_audit)
        self.assertIn(
            "item['shared_floorplan_reused_count']",
            reproduction_audit)

    def test_analysis_success_requires_all_routed_placements_unique(self):
        requirements = {
            'observed_placements': 200,
            'expected_placements': 200,
            'plot_ok': True,
            'all_individual_macros_mobile': True,
            'all_stage_label_content_valid': True,
            'uniqueness_claim_reproduced': True,
            'bootstrap_requested': 1000,
            'bootstrap_seed': 42,
        }
        self.assertTrue(analysis_is_complete(**requirements))

        for key in (
                'plot_ok',
                'all_individual_macros_mobile',
                'all_stage_label_content_valid',
                'uniqueness_claim_reproduced'):
            with self.subTest(missing_requirement=key):
                rejected = dict(requirements)
                rejected[key] = False
                self.assertFalse(analysis_is_complete(**rejected))

        incomplete = dict(requirements)
        incomplete['observed_placements'] = 199
        self.assertFalse(analysis_is_complete(**incomplete))

        wrong_bootstrap = dict(requirements)
        wrong_bootstrap['bootstrap_requested'] = 999
        self.assertFalse(analysis_is_complete(**wrong_bootstrap))

        wrong_seed = dict(requirements)
        wrong_seed['bootstrap_seed'] = 41
        self.assertFalse(analysis_is_complete(**wrong_seed))

    def test_all_three_routed_placement_identities_must_be_unique(self):
        counts = {
            circuit: 20
            for circuit in (
                'bp_be', 'bp_fe', 'bp_be12', 'isa_npu', 'swerv',
                'vga_lcd', 'ethernet', 'dft68', 'mor1kx', 'ariane133')
        }
        self.assertTrue(placement_uniqueness_reproduced(
            200, counts, counts, counts))

        duplicate_model_input = dict(counts)
        duplicate_model_input['isa_npu'] = 19
        self.assertFalse(placement_uniqueness_reproduced(
            200, counts, counts, duplicate_model_input))

        duplicate_oriented_placement = dict(counts)
        duplicate_oriented_placement['swerv'] = 19
        self.assertFalse(placement_uniqueness_reproduced(
            200, counts, duplicate_oriented_placement, counts))

        duplicate_final_def = dict(counts)
        duplicate_final_def['bp_fe'] = 19
        self.assertFalse(placement_uniqueness_reproduced(
            200, duplicate_final_def, counts, counts))

        missing_circuit = dict(counts)
        del missing_circuit['ariane133']
        self.assertFalse(placement_uniqueness_reproduced(
            200, counts, counts, missing_circuit))

    def test_manuscript_numeric_gate_rejects_consistent_mismatch(self):
        circuits = (
            'bp_be', 'bp_fe', 'bp_be12', 'isa_npu', 'swerv',
            'vga_lcd', 'ethernet', 'dft68', 'mor1kx', 'ariane133')
        references = {
            'HPWL': [0.12, -0.15, 0.08, -0.21, 0.05,
                     -0.18, -0.09, 0.14, -0.11, 0.03],
            'Pre-CTS STA': [0.15, 0.09, -0.07, 0.18, -0.11,
                            0.06, -0.14, 0.22, 0.03, 0.12],
            'Post CTS': [0.83, 0.64, 0.71, 0.38, -0.12,
                         0.25, -0.31, 0.47, 0.19, 0.77],
            'Post GRT': [0.80, 0.91, 0.87, 0.85, 0.89,
                         0.82, 0.78, 0.84, 0.86, 0.94],
        }
        correlations = [
            {'stage': stage, 'circuit': circuit, 'rho_wns': value}
            for stage, values in references.items()
            for circuit, value in zip(circuits, values)
        ]
        summary = {
            'average_cumulative_runtime_hours': {
                'HPWL': 0.009,
                'Pre-CTS STA': 0.08,
                'Post CTS': 0.14,
                'Post GRT': 0.20,
                'Post DRT': 3.7,
            },
        }
        self.assertTrue(manuscript_numeric_values_reproduced(
            summary, correlations))

        mismatched_correlations = [dict(row) for row in correlations]
        mismatched_correlations[0]['rho_wns'] += 0.02
        self.assertFalse(manuscript_numeric_values_reproduced(
            summary, mismatched_correlations))

        mismatched_runtime = json.loads(json.dumps(summary))
        mismatched_runtime['average_cumulative_runtime_hours'][
            'Post GRT'] = 0.98
        self.assertFalse(manuscript_numeric_values_reproduced(
            mismatched_runtime, correlations))

        self.assertFalse(manuscript_numeric_values_reproduced(
            summary, correlations[:-1]))

    def test_finalizer_runs_exact_analysis_and_audit_before_done(self):
        finalizer = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'server'
            / 'run-reproduction-finalizer'
        ).read_text(encoding='utf-8')

        analysis = finalizer.index(
            '"$repo/scripts/analyze_label_fidelity.py"')
        fidelity_preflight = finalizer.index(
            '\nrun_final_fidelity_preflight\n')
        frozen_certificate = finalizer.index(
            '\nfreeze_and_certify_training_snapshot\n')
        audit = finalizer.index(
            '"$repo/scripts/audit_reproduction.py"', analysis)
        provenance_refresh = finalizer.index(
            '"$repo/scripts/refresh_provenance.py"', analysis)
        done = finalizer.index(
            'date -u +%FT%TZ >"$done_file"', audit)
        self.assertLess(fidelity_preflight, frozen_certificate)
        self.assertLess(frozen_certificate, analysis)
        self.assertLess(analysis, audit)
        self.assertLess(analysis, provenance_refresh)
        self.assertLess(provenance_refresh, audit)
        self.assertLess(audit, done)
        self.assertIn(
            'operator_training_frozen_exact5000_final', finalizer)
        self.assertIn(
            'operator_training_exact5000_final_certified', finalizer)
        self.assertIn(
            '"$repo/scripts/freeze_training_snapshot.py"', finalizer)
        self.assertIn(
            '"$repo/scripts/certify_frozen_training_snapshot.py"', finalizer)
        self.assertIn(
            "report.get('status') != 'frozen_content_and_tensor_certified'",
            finalizer)
        self.assertIn(
            "report.get('status') != 'complete'", finalizer)
        self.assertIn(
            "report.get('completed_flow_count') != 200", finalizer)
        self.assertIn(
            '"$repo/scripts/audit_live_fidelity.py"', finalizer)
        self.assertIn(
            'sum(counts.values()) != 5000', finalizer)
        self.assertIn('--bootstrap 1000 --seed 42', finalizer)
        self.assertIn('--root "$root" --verify_hashes', finalizer)
        self.assertIn(
            '--reason "exact-5000 and exact-200 final completion audit"',
            finalizer)
        self.assertIn(
            'Waiting for exact 5,000 training pairs and 200 fidelity flows.',
            finalizer)

        reproduction_audit = (
            Path(__file__).resolve().parents[1]
            / 'scripts'
            / 'audit_reproduction.py'
        ).read_text(encoding='utf-8')
        self.assertIn(
            "'training_snapshot': audit_frozen_training_certificate(",
            reproduction_audit)
        self.assertIn(
            "'route_diagnostics': audit_route_stage_diagnostics(",
            reproduction_audit)
        self.assertIn(
            'scripts/audit_route_diagnostics.py',
            PROVENANCE_WORKFLOW_PATHS)
        self.assertIn(
            "'all_10000_artifacts_remain_hard_linked'",
            reproduction_audit)


if __name__ == '__main__':
    unittest.main()
