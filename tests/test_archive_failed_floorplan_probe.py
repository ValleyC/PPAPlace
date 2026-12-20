import json
import os
import tempfile
import unittest
from pathlib import Path

from scripts.archive_failed_floorplan_probe import archive_failed_probe


class ArchiveFailedFloorplanProbeTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.probe = self.root / 'probe'
        self.probe.mkdir()
        self.archive = self.root / 'archive' / 'rejected'
        self.candidate = 'probe_wlb_o300'
        self.expected_args = [
            'RTLMP_WIRELENGTH_WT=1000',
            'RTLMP_BOUNDARY_WT=500',
            'RTLMP_OUTLINE_WT=300',
        ]
        (self.probe / f'{self.candidate}.args').write_text(
            ' '.join(self.expected_args) + '\n', encoding='utf-8')
        (self.probe / f'{self.candidate}.floorplan.log').write_text(
            '[ERROR MPL-0040] Failed on cluster glue_logic\n'
            'make: *** target Error 1\n',
            encoding='utf-8')

    def tearDown(self):
        self.temporary.cleanup()

    def archive_probe(self):
        return archive_failed_probe(
            self.probe,
            self.archive,
            'ariane133',
            'wt_wl_bound_outline300_probe',
            self.candidate,
            self.expected_args,
            ['[ERROR MPL-0040]', 'Failed on cluster', 'make: ***'],
            'MPL-0040 cluster infeasibility',
        )

    def test_atomic_archive_uses_verified_hard_links(self):
        result = self.archive_probe()
        manifest_path = self.archive / 'rejection_manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.assertTrue(manifest['passed'])
        self.assertTrue(all(manifest['checks'].values()))
        self.assertEqual(result['manifest_path'], str(manifest_path))
        for suffix in ('args', 'floorplan.log'):
            source = self.probe / f'{self.candidate}.{suffix}'
            archived = self.archive / source.name
            self.assertEqual(source.stat().st_ino, archived.stat().st_ino)
            self.assertEqual(source.read_bytes(), archived.read_bytes())
        if os.name != 'nt':
            self.assertEqual(self.archive.stat().st_mode & 0o777, 0o555)
            self.assertEqual(manifest_path.stat().st_mode & 0o777, 0o444)

    def test_missing_failure_marker_fails_without_archive(self):
        with self.assertRaisesRegex(ValueError, 'lacks failure markers'):
            archive_failed_probe(
                self.probe,
                self.archive,
                'ariane133',
                'wt_wl_bound_outline300_probe',
                self.candidate,
                self.expected_args,
                ['marker not present'],
                'failure',
            )
        self.assertFalse(self.archive.exists())

    def test_published_def_fails_without_archive(self):
        (self.probe / f'{self.candidate}.def').write_text(
            'VERSION 5.8 ;\n', encoding='utf-8')
        with self.assertRaisesRegex(RuntimeError, 'published a DEF'):
            self.archive_probe()
        self.assertFalse(self.archive.exists())

    def test_argument_mismatch_fails_without_archive(self):
        with self.assertRaisesRegex(ValueError, 'argument mismatch'):
            archive_failed_probe(
                self.probe,
                self.archive,
                'ariane133',
                'wt_wl_bound_outline300_probe',
                self.candidate,
                ['RTLMP_WIRELENGTH_WT=999'],
                ['[ERROR MPL-0040]'],
                'failure',
            )
        self.assertFalse(self.archive.exists())


if __name__ == '__main__':
    unittest.main()
