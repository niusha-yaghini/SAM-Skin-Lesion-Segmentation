import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from scripts.audit_archives import audit, EXPECTED


class ArchiveAuditTests(unittest.TestCase):
    def test_valid_archive(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(EXPECTED, {'Training': 1}):
            path = Path(folder) / 'sample.zip'
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('nested/ISIC_0000001.jpg', b'example')
            result = audit(path, 'Training', 'images')
            self.assertEqual(result['errors'], [])
            self.assertEqual(result['ids'], ['ISIC_0000001'])
            self.assertEqual(len(result['sha256']), 64)

    def test_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(EXPECTED, {'Training': 2}):
            path = Path(folder) / 'sample.zip'
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('a/ISIC_0000001_segmentation.png', b'a')
                archive.writestr('b/ISIC_0000001_segmentation.png', b'b')
            self.assertIn('Duplicate sample IDs', audit(path, 'Training', 'masks')['errors'])

    def test_invalid_zip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bad.zip'
            path.write_bytes(b'not a zip')
            self.assertTrue(audit(path, 'Training', 'images')['errors'])
