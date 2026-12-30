"""Sensitivity of Top-50 counts to all resolutions of exact boundary ties."""

from pathlib import Path

import numpy as np
import pandas as pd

from unified.design import ROOT, load
from unified.evaluate import read_one


def limits(test, scores, k=50):
    """Exact extrema, separately for hits and distinct non-empty active scaffolds."""
    cutoff = np.sort(scores)[-k]
    fixed = test.loc[scores > cutoff]
    tied = test.loc[scores == cutoff]
    seats = k - len(fixed)
    positive = tied.loc[tied.y == 1]
    hits = int(fixed.y.sum())
    known = set(fixed.loc[fixed.y == 1, "scaffold"]) - {""}
    novel = positive.loc[~positive.scaffold.isin(known | {""}), "scaffold"]
    # To minimize coverage, use up the slots adding no keys first. Then select
    # the most frequent remaining key, and so on until all slots are filled.
    left = seats - (len(tied) - len(novel))
    extra = 0
    counts = novel.value_counts().sort_values(ascending=False)
    for count in counts:
        if left <= 0:
            break
        extra += 1
        left -= count
    return {
        "tie_crosses_50": int(len(tied) > seats),
        "equal_scores": len(tied),
        "open_slots": seats,
        "hits_min": hits + max(0, seats - (len(tied) - len(positive))),
        "hits_max": hits + min(seats, len(positive)),
        "keys_min": len(known) + extra,
        "keys_max": len(known) + min(seats, len(counts)),
    }


def compute(design: Path, runs: Path):
    df = load(design, "wong")
    jobs = pd.read_csv(design / "jobs.csv").query("task == 'wong'")
    rows = []
    for job in jobs.itertuples():
        scores = read_one(runs, job, df)
        if scores is None:
            raise ValueError(f"Missing {job.fold}/{job.model}/{job.fit_seed}")
        rows.append({
            "fold": job.fold,
            "model": job.model,
            "seed": job.fit_seed,
            **limits(df[df[job.fold] == "test"], scores),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    result = compute(ROOT / "runs/design", ROOT / "runs/unified")
    out = ROOT / "results/unified/cutoff_sensitivity.csv"
    out.parent.mkdir(exist_ok=True, parents=True)
    result.to_csv(out, index=False, lineterminator="\n")
    print(out)
