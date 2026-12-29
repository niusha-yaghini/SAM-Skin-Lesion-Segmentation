import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from scripts.validate_dataset import validate_pair, run, index


class DatasetValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.images = self.root / 'ISIC2018_Task1-2_Training_Input'
        self.masks = self.root / 'ISIC2018_Task1_Training_GroundTruth'
        self.images.mkdir()
        self.masks.mkdir()
        self.image = self.images / 'ISIC_001.jpg'
        self.mask = self.masks / 'ISIC_001_segmentation.png'
        cv2.imwrite(str(self.image), np.zeros((4, 5, 3), np.uint8))
        cv2.imwrite(str(self.mask), np.full((4, 5), 255, np.uint8))

    def pair(self):
        return validate_pair('train', 'ISIC_001', self.image, self.mask, self.root)

    def test_valid_manifest(self):
        out = self.root / 'out'
        self.assertTrue(run(self.root, out, {'train': ('Training', 1)}))
        self.assertIn('ISIC_001', (out / 'manifest.csv').read_text())

    def test_nonbinary(self):
        cv2.imwrite(str(self.mask), np.full((4, 5), 127, np.uint8))
        self.assertIn('non_binary_mask', self.pair()['errors'])

    def test_empty_and_dimensions(self):
        cv2.imwrite(str(self.mask), np.zeros((2, 2), np.uint8))
        self.assertIn('empty_mask', self.pair()['errors'])
        self.assertIn('dimension_mismatch', self.pair()['errors'])

    def test_corrupt(self):
        self.image.write_bytes(b'bad')
        self.assertIn('invalid_image', self.pair()['errors'])

    def test_missing_mask(self):
        self.mask.unlink()
        self.assertFalse(run(self.root, self.root / 'out', {'train': ('Training', 1)}))

    def test_duplicate(self):
        nested = self.images / 'nested'
        nested.mkdir()
        (nested / self.image.name).write_bytes(self.image.read_bytes())
        self.assertTrue(index(self.images, r'(ISIC_\d+)\.jpg')[1])
