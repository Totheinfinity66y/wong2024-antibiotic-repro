"""10 · Pick molecules for E3 rationale analysis.

Compares the D-MPNN and Morgan+RF top-50 lists on one fold and exports two
disjoint groups for `07_rationales.py`:

    shared    in both top-50 lists  (agreeing predictions)
    gnn_only  only in the D-MPNN top-50 (model-specific picks)

The paper's rationale workflow asks what substructure drives a prediction; the
interesting comparison is whether the D-MPNN's *unique* picks are explained by
a coherent substructure or by a spurious one.

Usage:
    python code/10_select_rationale_candidates.py --tag random_42 --k 10
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402


def load_scores(path: Path) -> pd.DataFrame:
    """Read a predictions CSV positionally (Chemprop duplicates the header)."""
    df = pd.read_csv(path)
    smi = df.iloc[:, 0].astype(str).str.strip()
    smi = smi.map(lambda x: x[2:-2] if (x.startswith("['") and x.endswith("']")) or
                  (x.startswith('[\"') and x.endswith('\"]')) else x)
    smi = smi.map(lambda x: x.replace(chr(92) * 2, chr(92)))
    return pd.DataFrame({"SMILES": smi, "pred": df.iloc[:, -1].astype(float)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="random_42")
    ap.add_argument("--k", type=int, default=10, help="molecules per group")
    ap.add_argument("--top", type=int, default=50, help="top-N used for the sets")
    args = ap.parse_args()

    gnn = load_scores(config.RUNS / f"chemprop_{args.tag}" / "test_preds.csv")
    rf = load_scores(config.RUNS / f"rf_morgan_{args.tag}.csv")
    gnn = gnn.sort_values("pred", ascending=False).reset_index(drop=True)
    rf = rf.sort_values("pred", ascending=False).reset_index(drop=True)
    gnn["gnn_rank"] = range(1, len(gnn) + 1)
    rf["rf_rank"] = range(1, len(rf) + 1)

    gset = set(gnn.head(args.top)["SMILES"])
    rset = set(rf.head(args.top)["SMILES"])
    gnn_only = gnn[gnn["SMILES"].isin(gset - rset)].head(args.k)
    shared = gnn[gnn["SMILES"].isin(gset & rset)].head(args.k)

    rows = []
    for group, sub in (("gnn_only", gnn_only), ("shared", shared)):
        merged = sub.merge(rf[["SMILES", "rf_rank"]], on="SMILES", how="left")
        for _, r in merged.iterrows():
            rows.append({"SMILES": r["SMILES"], "group": group,
                         "gnn_rank": int(r["gnn_rank"]),
                         "rf_rank": int(r["rf_rank"]) if pd.notna(r["rf_rank"]) else None,
                         "gnn_score": round(float(r["pred"]), 4)})

    out = pd.DataFrame(rows)
    path = config.RESULTS / "rationale_candidates.csv"
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    print(f"wrote {path} ({len(out)} molecules; "
          f"|top{args.top} GNN ∩ RF| = {len(gset & rset)}, "
          f"GNN-only = {len(gset - rset)}, RF-only = {len(rset - gset)})")


if __name__ == "__main__":
    main()
