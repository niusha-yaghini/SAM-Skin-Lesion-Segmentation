import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts.analyze_dataset import summarize
from scripts.check_duplicates import find_pairs, fingerprint, scan


class EdaTests(unittest.TestCase):
    def test_bins_exclusions_and_pixel_weighting(self):
        rows = [dict(split=split, status="PASS", width=w, height=100, lesion_fraction=f)
                for split in ("train", "validation")
                for w, f in [(100, .01), (100, .05), (200, .5)]]
        rows.extend([dict(split="test", status="PASS"), dict(split="train", status="FAIL")])
        groups, report = summarize(rows)
        self.assertEqual(set(groups), {"train", "validation"})
        self.assertEqual(report["train"]["area_bins"], [1, 1, 1])
        self.assertAlmostEqual(report["train"]["foreground_pixel_pct"], 26.5)
        self.assertEqual(report["validation"]["resolutions"], 2)

    def test_missing_split(self):
        with self.assertRaises(ValueError):
            summarize([])

    def test_distance_cutoff(self):
        for bits, count in [(63, 1), (127, 0)]:
            pairs = find_pairs([("a", "train", "1", 0), ("b", "train", "2", bits)])
            self.assertEqual(len(pairs), count)
            if count:
                self.assertEqual(pairs[0]["kind"], "candidate")
                self.assertFalse(pairs[0]["cross_split"])

    def test_image_only_scan(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cv2.imwrite(str(root / "a.jpg"), np.zeros((128, 128, 3), np.uint8))
            manifest = root / "manifest.csv"
            manifest.write_text("id,split,status,image_path\na,train,PASS,a.jpg\nb,test,PASS,a.jpg\n")
            result = scan(root, manifest, root)
            self.assertEqual(len(result["pairs"]), 1)
            self.assertTrue(result["pairs"][0]["cross_split"])
            self.assertEqual(result["pairs"][0]["kind"], "exact")
            (root / "bad.jpg").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                fingerprint(root / "bad.jpg")
