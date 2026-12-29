import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from unified.design import ROOT, fingerprint
from unified.evaluate import adjusted_ap, classification, evaluate, read_one
from unified.run import store


class Evaluation(unittest.TestCase):
    def test_reference_conditional_on_hits(self):
        from itertools import combinations

        from unified.evaluate import coverage_reference

        keys = pd.Series(["", "A", "A", "B", "C"])
        for hits in range(6):
            exact = np.mean([len(set(sub) - {""}) for sub in combinations(keys, hits)])
            self.assertAlmostEqual(coverage_reference(keys, hits), exact)

    def test_standardisation(self):
        y = np.array([1, 0, 1, 0, 0, 0])
        p = np.array([0.4, 0.8, 0.7, 0.4, 0.3, 0.6])
        self.assertAlmostEqual(adjusted_ap(y, p, y.mean()), average_precision_score(y, p))
        # Exactly duplicate positive observations to yield 50% positives.
        ids = np.r_[np.arange(len(y)), 0, 2]
        self.assertAlmostEqual(adjusted_ap(y, p, 0.5), average_precision_score(y[ids], p[ids]))
        with self.assertRaises(ValueError):
            adjusted_ap(np.zeros_like(y), p)

    def test_top50(self):
        y = np.zeros(51, dtype=int)
        y[[0, 1, 2, 3, 50]] = 1
        t = pd.DataFrame(
            {
                "y": y,
                "canonical": [f"{i:03d}" for i in range(51)],
                "scaffold": ["A", "A", "", "B"] + ["negative"] * 46 + ["Z"],
            }
        )
        p = np.full(51, 0.25)
        scores, sets = classification(t, p)
        self.assertEqual(
            (
                scores["hits50"],
                scores["active_scaffolds"],
                scores["active_acyclic"],
                scores["active_keys_incl_empty"],
            ),
            (4, 2, 1, 3),
        )
        self.assertEqual(scores["tie_crosses_50"], 1)
        self.assertEqual(sets[2], {"A", "B"})
        self.assertEqual(sets, classification(t.iloc[::-1], p)[1])
        self.assertNotIn(50, sets[0])

    def test_labels_and_row_identity(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            out = root / "esol/random_7/rf/101"
            df = pd.DataFrame(
                {"y": [0.0, 1.0, 2.0, 3.0], "random_7": ["train", "val", "test", "test"]}
            )
            job = SimpleNamespace(
                task="esol",
                fold="random_7",
                model="rf",
                fit_seed=101,
                train_sha256=fingerprint([0]),
                test_sha256=fingerprint([2, 3]),
            )
            meta = dict(
                **vars(job),
                protocol="unified-v1",
                train_n=1,
                test_n=2,
                val_sha256=fingerprint([1]),
                rdkit="2023.09.6",
                trees=500,
            )
            store(out, np.array([2, 3]), df.y.values, np.array([1.0, 4.0]), meta)
            np.testing.assert_array_equal(read_one(root, job, df), [1, 4])
            changed = df.copy()
            changed.loc[2, "y"] = 10.0
            with self.assertRaisesRegex(ValueError, "label mismatch"):
                read_one(root, job, changed)
            with (out / "test.csv").open("a") as f:
                f.write("x")
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_one(root, job, df)

    def test_missing_runs(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            with self.assertRaisesRegex(ValueError, "Incomplete results 0/108"):
                evaluate(ROOT / "runs/design", base, base)
            self.assertFalse((base / "summary.csv").exists())
            pd.read_csv(ROOT / "runs/design/jobs.csv").iloc[1:].to_csv(
                base / "jobs.csv", index=False
            )
            with self.assertRaisesRegex(ValueError, "Job manifest"):
                evaluate(base, base, base)
