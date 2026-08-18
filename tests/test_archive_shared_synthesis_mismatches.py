import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from scripts.archive_shared_synthesis_mismatches import (
    archive_shared_synthesis_mismatches,
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ArchiveSharedSynthesisMismatchesTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.artifact_root = self.root / 'raw'
        self.circuit_root = self.artifact_root / 'bp_fe'
        shared = self.circuit_root / '_shared_synthesis'
        shared.mkdir(parents=True)
        shared_log = shared / '1_1_yosys.log'
        shared_log.write_text('current synthesis\n', encoding='utf-8')
        (shared / 'manifest.json').write_text(json.dumps({
            'status': 'success',
            'circuit': 'bp_fe',
            'files': {
                '1_1_yosys.log': {
                    'sha256': sha256(shared_log),
                },
            },
        }), encoding='utf-8')
        self.configs = ['wt_area_wl', 'wt_compact']
        for config in self.configs:
            source = self.circuit_root / config
            (source / 'logs').mkdir(parents=True)
            old_log = source / 'logs' / '1_1_yosys.log'
            old_log.write_text(
                f'legacy synthesis {config}\n', encoding='utf-8')
            (source / 'final.def').write_text(
                f'VERSION 5.8 ; # {config}\n', encoding='utf-8')
            (source / 'manifest.json').write_text(json.dumps({
                'status': 'success',
                'circuit': 'bp_fe',
                'config': config,
                'files': {
                    'logs/1_1_yosys.log': {
                        'sha256': sha256(old_log),
                    },
                },
            }), encoding='utf-8')
        self.output = self.root / 'rejected' / 'bp_fe_mismatches'

    def tearDown(self):
        self.temporary.cleanup()

    def archive(self):
        return archive_shared_synthesis_mismatches(
            self.artifact_root,
            'bp_fe',
            self.configs,
            self.output,
        )

    def test_atomic_archive_preserves_every_file_as_hard_link(self):
        result = self.archive()
        manifest_path = self.output / 'rejection_manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.assertTrue(manifest['passed'])
        self.assertTrue(all(manifest['checks'].values()))
        self.assertEqual(result['config_count'], 2)
        self.assertEqual(result['file_count'], 6)
        for config in self.configs:
            source = self.circuit_root / config
            archived = self.output / config
            for source_path in source.rglob('*'):
                if source_path.is_file():
                    archived_path = archived / source_path.relative_to(source)
                    self.assertEqual(
                        source_path.stat().st_ino,
                        archived_path.stat().st_ino,
                    )
                    self.assertEqual(
                        source_path.read_bytes(),
                        archived_path.read_bytes(),
                    )
        if os.name != 'nt':
            self.assertEqual(self.output.stat().st_mode & 0o777, 0o555)
            self.assertEqual(manifest_path.stat().st_mode & 0o777, 0o444)

    def test_matching_synthesis_is_rejected_without_archive(self):
        source = self.circuit_root / self.configs[0]
        shared_log = (
            self.circuit_root / '_shared_synthesis' / '1_1_yosys.log')
        manifest_path = source / 'manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['files']['logs/1_1_yosys.log']['sha256'] = sha256(shared_log)
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
        with self.assertRaisesRegex(
                ValueError, 'does not have a synthesis mismatch'):
            self.archive()
        self.assertFalse(self.output.exists())

    def test_existing_archive_is_never_overwritten(self):
        self.output.mkdir(parents=True)
        marker = self.output / 'keep'
        marker.write_text('preserve\n', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            self.archive()
        self.assertEqual(marker.read_text(encoding='utf-8'), 'preserve\n')

    def test_invalid_shared_manifest_is_rejected_without_archive(self):
        manifest_path = (
            self.circuit_root / '_shared_synthesis' / 'manifest.json')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['files']['1_1_yosys.log']['sha256'] = '0' * 64
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
        with self.assertRaisesRegex(
                ValueError, 'shared-synthesis manifest is invalid'):
            self.archive()
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
