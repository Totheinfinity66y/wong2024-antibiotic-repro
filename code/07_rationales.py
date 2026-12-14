"""07 · MCTS rationales with `chemprop_interpret`.

For a chosen set of molecules, run Chemprop's Monte Carlo tree search and
summarise the returned substructures.  The paper's search settings
(README/args.py) are rollout=10, c_puct=10, max_atoms=20, min_atoms=8,
prop_delta=0.1; prop_delta must stay below the predicted score of every input.

Usage:
    python code/07_rationales.py --input results/top20_test.csv --name top20
    python code/07_rationales.py --input data/hit.csv --name paper_hit
"""

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def find_interpret() -> str:
    for candidate in (config.SCRIPTS_DIR / "chemprop_interpret.exe",
                      config.SCRIPTS_DIR / "chemprop_interpret"):
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError("chemprop_interpret not found")


def clean_rationale(smiles: str) -> str:
    """Strip the MCTS atom-map markers (:1) so RDKit can parse the substructure."""
    return re.sub(r":\d+\]", "]", smiles)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="CSV with a SMILES column")
    ap.add_argument("--preds", help="prediction CSV; select its top-k molecules")
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--name", required=True, help="tag used in output filenames")
    ap.add_argument("--checkpoint_dir", default=str(config.CHECKPOINTS_STAPH))
    ap.add_argument("--rollout", type=int, default=200)
    ap.add_argument("--c_puct", type=float, default=10.0)
    ap.add_argument("--max_atoms", type=int, default=20)
    ap.add_argument("--min_atoms", type=int, default=8)
    ap.add_argument("--prop_delta", type=float, default=0.1)
    ap.add_argument("--property_id", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=600,
                    help="seconds allowed per molecule; MCTS can stall on fused aromatics")
    args = ap.parse_args()

    if args.preds:
        pred = pd.read_csv(args.preds)
        smi_col = "smiles" if "smiles" in pred.columns else "SMILES"
        score_col = next((c for c in ("pred_0", "pred", "0") if c in pred.columns), pred.columns[-1])
        pred = pred.sort_values(score_col, ascending=False).head(args.top_k)
        smiles = pred[smi_col].astype(str).tolist()
        pred[[smi_col, score_col]].to_csv(
            config.RESULTS / f"top{args.top_k}_{args.name}_input.csv", index=False
        )
    elif args.input:
        df = pd.read_csv(args.input)
        smi_col = "smiles" if "smiles" in df.columns else "SMILES"
        smiles = df[smi_col].astype(str).tolist()
    else:
        raise SystemExit("provide --input or --preds")

    # chemprop_interpret reads the first column as SMILES.  Molecules are run
    # one at a time with a per-molecule timeout: on fused aromatic systems
    # (e.g. fluoroquinolones) MCTS keeps proposing substructures that cannot
    # be kekulized and never terminates, so a timeout skips just that molecule
    # instead of losing the whole batch.
    out_path = config.RESULTS / f"rationales_{args.name}.csv"
    parsed = []
    failures = []

    def parse_row(stdout):
        for ln in stdout.splitlines():
            if not ln.strip():
                continue
            # stdout interleaves "Loading pretrained parameter ..." and
            # "Moving model to cuda"; only data rows hold four comma fields.
            if ln.startswith("smiles,") or ln.startswith("Elapsed time"):
                continue
            if ln.count(",") < 3:
                continue
            smi, score, rationale, rat_score = ln.rsplit(",", 3)
            try:
                score_v = float(score)
            except ValueError:
                continue
            # Chemprop prints the SMILES list as a Python repr: ['CCO'];
            # repr also doubles backslashes, so undo both quirks.
            smi = smi.strip()
            if (smi.startswith("['") and smi.endswith("']")) or \
                    (smi.startswith('["') and smi.endswith('"]')):
                smi = smi[2:-2]
            smi = smi.replace(chr(92) * 2, chr(92))
            try:
                rat_v = float(rat_score)
            except ValueError:
                rat_v = None
            return {"smiles": smi, "score": score_v,
                    "rationale": rationale.strip(), "rationale_score": rat_v}
        return None

    for i, smi in enumerate(smiles, 1):
        work = config.RESULTS / f"interpret_input_{args.name}_{i:02d}.csv"
        pd.DataFrame({"smiles": [smi]}).to_csv(work, index=False)

        cmd = [
            find_interpret(),
            "--data_path", str(work),
            "--checkpoint_dir", args.checkpoint_dir,
            "--property_id", str(args.property_id),
            "--features_generator", "rdkit_2d_normalized",
            "--no_features_scaling",
            "--rollout", str(args.rollout),
            "--c_puct", str(args.c_puct),
            "--max_atoms", str(args.max_atoms),
            "--min_atoms", str(args.min_atoms),
            "--prop_delta", str(args.prop_delta),
        ]
        env = os.environ.copy()
        env["PATH"] = str(config.SCRIPTS_DIR) + os.pathsep + env.get("PATH", "")

        print(f"[{i}/{len(smiles)}] {smi}", flush=True)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                                  timeout=args.timeout)
        except subprocess.TimeoutExpired as exc:
            partial = exc.stdout if isinstance(exc.stdout, str) else ""
            row = parse_row(partial)
            if row is not None:
                parsed.append(row)
            failures.append({"smiles": smi,
                             "reason": f"timeout>{args.timeout}s"})
            print(f"    timeout after {args.timeout}s", flush=True)
        else:
            (config.LOGS / f"interpret_{args.name}_{i:02d}.log").write_text(
                proc.stdout + "\n--- stderr ---\n" + proc.stderr, encoding="utf-8")
            row = parse_row(proc.stdout)
            if row is None:
                failures.append({"smiles": smi,
                                 "reason": f"exit {proc.returncode}"})
                print(f"    failed (exit {proc.returncode})", flush=True)
            else:
                parsed.append(row)
                print(f"    -> {row['rationale']}  ({row['rationale_score']})",
                      flush=True)

        cols = ["smiles", "score", "rationale", "rationale_score"]
        pd.DataFrame(parsed, columns=cols).to_csv(out_path, index=False)

    out = pd.DataFrame(parsed, columns=["smiles", "score", "rationale",
                                        "rationale_score"])
    print(out.to_string(index=False))

    scaffold_counts = Counter()
    valid = 0
    for rat in out["rationale"].dropna():
        if not rat:
            continue
        mol = Chem.MolFromSmiles(clean_rationale(rat))
        if mol is None:
            continue
        valid += 1
        scaffold_counts[MurckoScaffold.MurckoScaffoldSmiles(mol=mol)] += 1

    summary = {
        "name": args.name,
        "n_input": len(smiles),
        "n_with_rationale": int((out["rationale"].fillna("") != "").sum()),
        "n_parseable_rationales": valid,
        "median_score": float(out["score"].median()) if not out.empty else None,
        "median_rationale_score": float(out["rationale_score"].median())
        if out["rationale_score"].notna().any() else None,
        "unique_scaffolds_in_rationales": len(scaffold_counts),
        "top_scaffolds": scaffold_counts.most_common(10),
        "n_failed": len(failures),
        "failures": failures,
        "checkpoint_dir": args.checkpoint_dir,
        "settings": {"rollout": args.rollout, "c_puct": args.c_puct,
                     "max_atoms": args.max_atoms, "min_atoms": args.min_atoms,
                     "prop_delta": args.prop_delta, "timeout_s": args.timeout},
    }
    (config.RESULTS / f"rationales_{args.name}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
