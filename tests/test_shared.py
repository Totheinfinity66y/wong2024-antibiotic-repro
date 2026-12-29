import unittest
from collections import defaultdict

import pandas as pd

from unified.design import FITS, ROOT, SPLITS, load
from unified.shared import compare_common, first_test


class SharedRows(unittest.TestCase):
    def test_exact_intersection(self):
        for task, n in [("wong", 3023), ("esol", 35)]:
            df = load(ROOT / "runs/design", task)
            sources = defaultdict(dict)
            chosen = []
            for kind in ("random", "scaffold"):
                selected = first_test(df, kind, SPLITS)
                reverse = first_test(df, kind, SPLITS[::-1])
                self.assertTrue(((selected != -1) == (reverse != -1)).all())
                chosen.append(set(df.index[selected != -1]))
                for seed in SPLITS:
                    fold = f"{kind}_{seed}"
                    self.assertTrue((df.loc[selected == seed, fold] == "test").all())
                    test = df[df[fold] == "test"]
                    for fit in FITS:
                        sources["rf", "full"][kind, seed, fit] = test.y.astype(float)
            self.assertEqual(len(chosen[0] & chosen[1]), n)
            rows, cells = compare_common(task, df, sources)
            self.assertEqual(len(rows), 12)
            self.assertEqual(len({r["test_sha256"] for r in rows}), 1)
            self.assertEqual(sum(c["n_rows"] for c in cells), n)
            if task == "wong":
                self.assertEqual(sum(c["n_positive"] for c in cells), 53)
            for row in rows:
                self.assertEqual(row["single_mean"], float(task == "wong"))
            first = next(iter(sources["rf", "full"]))
            s = sources["rf", "full"][first]
            sources["rf", "full"][first] = pd.Series(s.to_numpy(), index=s.index[::-1])
            with self.assertRaises(ValueError):
                compare_common(task, df, sources)
