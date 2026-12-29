import unittest

import numpy as np

from unified.design import (
    ROOT,
    SPLITS,
    annotate,
    check,
    load,
    partition,
    plan_frame,
    read_source,
)


class Design(unittest.TestCase):
    def test_esol(self):
        df = annotate(read_source("esol"))
        fixed = plan_frame(df, "esol")
        stats = [check(df, "esol", f) for f in fixed]
        self.assertEqual(
            (df.canonical.nunique(), df.scaffold.nunique(), sum(df.scaffold == "")), (498, 148, 134)
        )
        self.assertEqual([r["test_scaffold_keys"] for r in stats], [25, 20, 31, 36, 39, 34])
        self.assertEqual([r["test_seen_rows"] for r in stats], [39, 40, 35, 0, 0, 0])
        self.assertEqual([r["test_acyclic"] for r in stats], [9, 13, 7, 0, 0, 0])
        for f in fixed:
            self.assertEqual(df.groupby("canonical")[f].nunique().max(), 1)
            if f.startswith("scaffold"):
                self.assertTrue((df.loc[df.scaffold.isin(["", "c1ccccc1"]), f] == "train").all())

    def test_wong(self):
        df = load(ROOT / "runs/design", "wong")
        self.assertEqual(
            (len(df), sum(df.y), df.scaffold.nunique(), sum(df.scaffold == "")),
            (39124, 505, 6838, 578),
        )
        labels = df.y.copy()
        df["y"] = labels.sample(frac=1, random_state=777).to_numpy()
        for typ in ["random", "scaffold"]:
            for seed in SPLITS:
                key = df.canonical if typ == "random" else df.scaffold
                np.testing.assert_array_equal(partition(key, seed), df[f"{typ}_{seed}"])
        df["y"] = labels
        for typ in ["random", "scaffold"]:
            rows = [check(df, "wong", f"{typ}_{seed}") for seed in SPLITS]
            self.assertEqual(len({r["test_sha256"] for r in rows}), 3)
            for r in rows:
                if typ == "scaffold":
                    self.assertEqual((r["test_seen_rows"], r["test_acyclic"]), (0, 0))
                sub = check(df, "wong", r["fold"] + "_matched")
                self.assertEqual((sub["train_n"], sub["train_pos"]), (31081, 196))
                self.assertEqual(
                    (sub["test_sha256"], sub["val_sha256"]), (r["test_sha256"], r["val_sha256"])
                )

    def test_tamper(self):
        df = annotate(read_source("esol"))
        plan_frame(df, "esol")
        i = df.index[df.scaffold == ""][0]
        j = df.index[df.scaffold_7 == "test"][0]
        df.loc[[i, j], "scaffold_7"] = ["test", "train"]
        with self.assertRaises(ValueError):
            check(df, "esol", "scaffold_7")
