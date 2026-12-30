"""Cross-check the three published studies without external downloads or model weights."""
import unittest

import numpy as np
import pandas as pd

from unified.design import ROOT

RESULTS = ROOT / "results"
CPU = ROOT / "solubility_cpu/runs"
UNIFIED = RESULTS / "unified"


class Published(unittest.TestCase):
    def test_original(self):
        old = pd.read_csv(RESULTS / "metrics.csv")
        audit = pd.read_csv(RESULTS / "legacy_rows.csv")
        audit = audit[audit.run != "mean3"].rename(columns={"run": "seed"}).astype({"seed": int})
        both = old.merge(audit, how="outer", on=["seed", "split", "model"], validate="1:1")
        self.assertEqual(len(both), 18)
        np.testing.assert_allclose(both.pr_auc, both.ap, atol=5.01e-5, rtol=0)
        np.testing.assert_allclose(both.top50_hit_rate * 50, both.hits)
        np.testing.assert_array_equal(both.top50_unique_scaffolds, both.all_keys)
        keys = ["split", "model"]
        target = pd.read_csv(RESULTS / "metrics_summary.csv").set_index(keys)
        for metric in ("pr_auc", "roc_auc", "ef5", "ef10", "top50_hit_rate", "top50_unique_scaffolds"):
            grouped = old.groupby(keys)[metric]
            for stat in ("mean", "std"):
                ref = target[metric + "_" + stat]
                np.testing.assert_allclose(ref, grouped.agg(stat).reindex(ref.index), rtol=0, atol=5.01e-5)

    def test_cpu_reference(self):
        rows = pd.read_csv(CPU / "split_study/scores.csv")
        self.assertEqual(len(rows), 18)
        summary = rows.groupby(["method", "model"])[["RMSE", "MAE"]].agg(["mean", "std"])
        summary.columns = ["_".join(p) for p in summary.columns]
        pd.testing.assert_frame_equal(summary.reset_index(), pd.read_csv(CPU / "split_study/summary.csv"))
        paired = pd.read_csv(CPU / "paired_scores.csv").set_index("model")
        for model, name in (("dmpnn5", "cpu_20261214_210601"), ("dmpnn50", "cpu_20261214_215243"),
                            ("rf", "rf_morgan_r2_2048_seed42")):
            source = pd.read_csv(CPU / name / "scores.csv", index_col=0)
            np.testing.assert_allclose(source.loc["test" if model == "rf" else "prediction", ["RMSE", "MAE"]],
                                       paired.loc[model, ["RMSE", "MAE"]])
            if model != "rf":
                np.testing.assert_allclose(source.loc["train_mean"], paired.loc["mean", ["RMSE", "MAE"]])

    def test_same_split_comparison(self):
        frame = pd.read_csv(RESULTS / "solubility_comparison.csv")
        self.assertEqual(len(frame), 12)
        self.assertFalse(frame.duplicated(["fold", "model"]).any())
        cpu = pd.read_csv(CPU / "split_study/scores.csv").set_index(["method", "seed", "model"])
        ledger = pd.read_csv(UNIFIED / "splits.csv").query("task=='esol'").set_index("fold")
        by = pd.read_csv(UNIFIED / "by_split.csv").query("task=='esol'")
        by = by.set_index(["split", "split_seed", "model", "metric"])
        for r in frame.itertuples():
            key = ledger.loc[r.fold]
            self.assertEqual((r.test_sha256, r.test_n, r.cpu_seed),
                             (key.test_sha256, key.test_n, key.split_seed))
            m = {"gnn": "DMPNN", "rf": "RF"}[r.model]
            for metric in ("rmse", "mae"):
                a = cpu.at[(key.split, r.cpu_seed, m), metric.upper()]
                b = by.at[(key.split, r.cpu_seed, r.model, metric), "single_mean"]
                values = [getattr(r, prefix + metric) for prefix in ("cpu_", "unified_", "delta_")]
                np.testing.assert_allclose(values, [a, b, b - a], rtol=0, atol=1e-9)

    def test_unified(self):
        status = pd.read_csv(UNIFIED / "status.csv")
        self.assertEqual(status.groupby("task").done.sum().to_dict(), {"wong": 72, "esol": 36})
        self.assertTrue((status.done == 1).all())
        jobs = pd.read_csv(UNIFIED / "jobs.csv")
        provenance = pd.read_csv(UNIFIED / "provenance.csv")
        keys = ["task", "fold", "model", "fit_seed", "test_sha256", "train_sha256"]
        self.assertEqual(len(jobs.merge(provenance, on=keys, validate="1:1")), 108)
        runs = pd.read_csv(UNIFIED / "per_run.csv")
        self.assertEqual(len(runs), 144)
        single = runs[runs.seed != "mean3"].copy()
        single["seed"] = single.seed.astype(int)
        self.assertEqual(len(single.merge(status, on=["task", "fold", "model", "seed"],
                                          validate="1:1")), 108)
        summary = pd.read_csv(UNIFIED / "summary.csv")
        self.assertEqual(len(summary), 88)
        for row in summary.itertuples():
            subset = runs[(runs.task == row.task) & (runs.model == row.model)
                          & (runs.split == row.split) & (runs.arm == row.arm)]
            repeated = subset[subset.seed != "mean3"].groupby("split_seed")[row.metric]
            self.assertEqual(repeated.size().to_dict(), {7: 3, 21: 3, 84: 3})
            means = repeated.mean()
            ensemble = subset.loc[subset.seed == "mean3", row.metric]
            self.assertEqual(len(ensemble), 3)
            np.testing.assert_allclose(
                [row.single, row.between_split_sd, row.within_train_sd_rms, row.ensemble],
                [means.mean(), means.std(), np.sqrt(repeated.var().mean()), ensemble.mean()],
                atol=1e-7, rtol=1e-8,
            )
