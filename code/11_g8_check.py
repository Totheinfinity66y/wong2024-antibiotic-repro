"""11 · G8 reproducibility check: rerun random_42 with the same seed.

Compares the original `runs/chemprop_random_42/test_preds.csv` with the repeat
in `runs/repro_random_42/test_preds.csv`:

    PR-AUC delta      the gate promised in the plan (+/- 0.01)
    Spearman rho      whether the ranking is stable even if PR-AUC moves
    top-50 Jaccard    whether the short-list is stable

Usage:
    python code/11_g8_check.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from importlib.util import module_from_spec, spec_from_file_location

_spec = spec_from_file_location("evaluate", Path(__file__).with_name("05_evaluate.py"))
_ev = module_from_spec(_spec)
_spec.loader.exec_module(_ev)


def load(path: Path) -> pd.DataFrame:
    return _ev.load_predictions(path, config.SPLITS / "test_random_42.csv")


def main() -> None:
    original = load(config.RUNS / "chemprop_random_42" / "test_preds.csv")
    repeat = load(config.RUNS / "repro_random_42" / "test_preds.csv")
    merged = original.merge(repeat, on="SMILES", suffixes=("_orig", "_rep"))
    if len(merged) != len(original):
        raise SystemExit(f"SMILES mismatch: {len(merged)} of {len(original)}")

    y = merged["ACTIVITY_orig"].to_numpy()
    ap_o = average_precision_score(y, merged["pred_orig"])
    ap_r = average_precision_score(y, merged["pred_rep"])
    rho = spearmanr(merged["pred_orig"], merged["pred_rep"]).correlation
    top50_o = set(merged.nlargest(50, "pred_orig")["SMILES"])
    top50_r = set(merged.nlargest(50, "pred_rep")["SMILES"])

    out = {
        "fold": "random_42",
        "n_test": int(len(merged)),
        "pr_auc_original": round(float(ap_o), 4),
        "pr_auc_repeat": round(float(ap_r), 4),
        "pr_auc_delta": round(float(ap_r - ap_o), 4),
        "spearman": round(float(rho), 4),
        "top50_jaccard": round(len(top50_o & top50_r) / len(top50_o | top50_r), 4),
        "gate_pass": bool(abs(ap_r - ap_o) <= 0.01),
    }
    (config.RESULTS / "g8_repro.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
