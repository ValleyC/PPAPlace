import importlib.util
import pathlib
import unittest


SCRIPT = pathlib.Path(__file__).parents[1] / 'scripts' / 'audit_route_diagnostics.py'
SPEC = importlib.util.spec_from_file_location('audit_route_diagnostics', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class RouteDiagnosticLogTests(unittest.TestCase):
    def test_recovered_detailed_placement_retry_is_accepted(self):
        report = MODULE.summarize_log_lines([
            '[ERROR DPL-0036] Detailed placement failed.\n',
            'Command failed: detailed_placement\n',
            '[ERROR DPL-0036] Detailed placement failed.\n',
            'Command failed: detailed_placement -max_displacement 50\n',
            'Command succeeded: detailed_placement -max_displacement 100\n',
            'Placement succeeded.\n',
            '[INFO FLW-0012] Placement violations .\n',
        ])
        self.assertEqual(report['detailed_placement_error_count'], 2)
        self.assertTrue(report['detailed_placement_retry_recovered'])
        self.assertEqual(report['other_tagged_error_codes'], {})

    def test_exhausted_retry_is_rejected(self):
        report = MODULE.summarize_log_lines([
            '[ERROR DPL-0036] Detailed placement failed.\n',
            'Command failed: detailed_placement\n',
            'All attempts failed.\n',
        ])
        self.assertFalse(report['detailed_placement_retry_recovered'])
        self.assertEqual(
            report['detailed_placement_all_attempts_failed_count'], 1)

    def test_route_and_antenna_diagnostics_are_counted_separately(self):
        report = MODULE.summarize_log_lines([
            '[WARNING GRT-0026] Missing route to pin a/A in net n.\n',
            '[WARNING GRT-0026] message limit (1000) reached.\n',
            'ERROR: net n has via on via3 conect with multiple wires on layer metal3 \n',
        ])
        self.assertEqual(report['grt_0026_emitted_count'], 1)
        self.assertEqual(report['grt_0026_message_limit_count'], 1)
        self.assertEqual(report['antenna_report_literal_error_count'], 1)
        self.assertEqual(report['unknown_literal_errors'], [])

    def test_unknown_errors_are_not_silently_accepted(self):
        report = MODULE.summarize_log_lines([
            '[ERROR GRT-9999] Unexpected tagged error.\n',
            'ERROR: unexpected untagged error\n',
        ])
        self.assertEqual(report['other_tagged_error_codes'], {'GRT-9999': 1})
        self.assertEqual(
            report['unknown_literal_errors'], ['ERROR: unexpected untagged error'])


class MetricTests(unittest.TestCase):
    def test_required_metrics_must_be_finite_numbers(self):
        data = {key: 1.0 for key in MODULE.TRAINING_REQUIRED_METRICS}
        self.assertTrue(MODULE.json_metrics_valid(
            data, MODULE.TRAINING_REQUIRED_METRICS))
        data[MODULE.TRAINING_REQUIRED_METRICS[0]] = float('nan')
        self.assertFalse(MODULE.json_metrics_valid(
            data, MODULE.TRAINING_REQUIRED_METRICS))


if __name__ == '__main__':
    unittest.main()
