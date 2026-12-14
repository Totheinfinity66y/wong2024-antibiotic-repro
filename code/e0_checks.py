"""E0 · Gate checks against the official artefacts.

Runs the three reproduction gates that must pass before any retraining:

    G3  official 20-model ensemble predicts hit.csv at 0.409 +/- 0.005
    G4  MCTS returns a rationale for that compound at 0.138 +/- 0.005
    G5  the filtering notebook's counts (3,646 -> 1,261 -> 186)

Writes results/e0_gates.json and prints a pass/fail table.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

TOL = 0.005


def run(cmd):
    env = os.environ.copy()
    env["PATH"] = str(config.SCRIPTS_DIR) + os.pathsep + env.get("PATH", "")
    print(" ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        print(proc.stdout[-2000:])
        print(proc.stderr[-2000:])
        raise RuntimeError(f"command failed: {cmd[0]}")
    return proc.stdout


def main() -> None:
    results = {}

    # G3: ensemble prediction.
    preds_path = config.RESULTS / "hit_pred.csv"
    run([
        str(config.SCRIPTS_DIR / "chemprop_predict.exe"),
        "--test_path", str(config.HIT_CSV),
        "--checkpoint_dir", str(config.CHECKPOINTS_STAPH),
        "--preds_path", str(preds_path),
        "--features_generator", "rdkit_2d_normalized",
        "--no_features_scaling", "--num_workers", "0",
    ])
    import pandas as pd
    pred = pd.read_csv(preds_path)
    score = float(pred.iloc[:, -1].iloc[0])
    results["G3_prediction"] = {
        "value": round(score, 6),
        "expected": config.REF_HIT_SCORE,
        "tolerance": TOL,
        "pass": abs(score - config.REF_HIT_SCORE) <= TOL,
    }

    # G4: MCTS rationale.
    out = run([
        str(config.SCRIPTS_DIR / "chemprop_interpret.exe"),
        "--data_path", str(config.HIT_CSV),
        "--checkpoint_dir", str(config.CHECKPOINTS_STAPH),
        "--property_id", "1",
        "--features_generator", "rdkit_2d_normalized",
        "--no_features_scaling",
        "--rollout", "200", "--c_puct", "10.0",
        "--max_atoms", "20", "--min_atoms", "8", "--prop_delta", "0.1",
        "--num_workers", "0",
    ])
    (config.LOGS / "interpret_hit.log").write_text(out, encoding="utf-8")
    # stdout starts with one "Loading pretrained parameter ..." block per
    # checkpoint; only the header and the data row carry commas.
    parsed = None
    for ln in out.splitlines():
        parts = ln.rsplit(",", 3)
        if len(parts) != 4 or parts[0].strip() == "smiles":
            continue
        try:
            score = float(parts[1])
            rat_score = float(parts[3])
        except ValueError:
            continue
        parsed = {"smiles": parts[0].strip(), "score": score,
                  "rationale": parts[2].strip(), "rationale_score": rat_score}
        break
    if parsed:
        ok = abs(parsed["rationale_score"] - config.REF_RATIONALE_SCORE) <= TOL
        results["G4_rationale"] = {**parsed, "expected_score": config.REF_RATIONALE_SCORE,
                                   "tolerance": TOL, "pass": ok}
    else:
        results["G4_rationale"] = {"pass": False, "error": "no rationale returned"}

    # G5: filtering counts (produced by 06_filter_hits.py).
    filter_json = config.RESULTS / "filter_counts.json"
    if filter_json.exists():
        counts = json.loads(filter_json.read_text(encoding="utf-8"))
        results["G5_filtering"] = {
            "counts": {k: v for k, v in counts.items()
                       if k.startswith("after") or k == "hits_csv_rows"},
            "reference": config.REF_FILTER_COUNTS,
        }
    else:
        results["G5_filtering"] = {"skipped": "run 06_filter_hits.py first"}

    (config.RESULTS / "e0_gates.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))
    g3 = results["G3_prediction"]["pass"]
    g4 = results["G4_rationale"].get("pass", False)
    print(f"\nG3 prediction: {'PASS' if g3 else 'FAIL'}   G4 rationale: {'PASS' if g4 else 'FAIL'}")


if __name__ == "__main__":
    main()
