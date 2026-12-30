import unittest
import numpy as np
from scripts.sam_sanity import partition, score, select, load_pair


class TestSanity(unittest.TestCase):
    def test_selection(self):
        rows = [dict(id=str(i), split="train", status="PASS", width=i+1, height=4,
                     lesion_fraction=[.02, .05, .5][i%3]) for i in range(15)]
        rows.append(dict(split="test"))
        self.assertEqual(len({r["id"] for r in select(rows)}), 12)
        self.assertEqual(select(rows), select(list(reversed(rows))))

    def test_guard(self):
        for split in ("validation", "test"):
            with self.assertRaises(ValueError):
                load_pair(None, {"split": split})

    def test_partition(self):
        rows = [dict(id=i, split=s) for i,s in enumerate(["train","validation","validation","test"])]
        pairs = [dict(left=a, right=b, distance=d) for a,b,d in [(1,0,0),(0,2,2),(3,2,0)]]
        self.assertEqual(partition(rows, pairs), {"official":[1,2], "selection":[2], "flagged":[1]})

    def test_overlap(self):
        a = np.array([True, True, False])
        b = np.array([False, True, True])
        self.assertEqual(score(a,b), {"dice": .5, "iou": 1/3})
        self.assertEqual(score(a,a)["dice"], 1.)
        with self.assertRaises(ValueError):
            score(a,b[:2])
