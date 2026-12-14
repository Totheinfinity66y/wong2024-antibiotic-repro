#!/usr/bin/env bash
# Build a ZIP with the report, seven-question evidence guide, and small artifacts.
# Usage: bash code/package_submission.sh [new-output.zip]
set -eu
cd "$(dirname "$0")/.."

python -X utf8 - "$@" <<'PY'
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

parser = argparse.ArgumentParser(prog="package_submission.sh")
parser.add_argument("output", nargs="?", type=Path, default=Path("第07组_第三次作业_含数据说明.zip"),
                    help="a new .zip path (relative paths are based at the assignment root)")
output = parser.parse_args().output
if output.suffix.lower() != ".zip":
    parser.error("output must end in .zip")

# Match the ✔ entries in 数据与结果说明.md. Don't pick up scratch code, an
# old package, a training checkpoint, or partial results via filesystem globs.
paths = [Path(name) for name in """
report.md
数据与结果说明.md
figures/fig1_pipeline.png
figures/fig2_data_and_splits.png
figures/fig3_pr_curves.png
figures/fig4_enrichment_overlap.png
figures/fig5_rationales.png
code/00_env_check.py
code/01_prepare_data.py
code/02_make_splits.py
code/03_train_chemprop.py
code/04_baseline_rf.py
code/05_evaluate.py
code/06_filter_hits.py
code/07_rationales.py
code/08_make_figures.py
code/09_split_analysis.py
code/10_select_rationale_candidates.py
code/11_g8_check.py
code/config.py
code/e0_checks.py
code/e1_predict_analysis.py
code/package_submission.sh
code/precompute_features.py
code/README.md
code/run_training_all.sh
data/clean_train.csv
data/clean_test.csv
data/data_stats.json
data/sample_features.json
data/splits/splits.json
results/e0_gates.json
results/e1_distribution.csv
results/e1_summary.json
results/e1_test_preds.csv
results/e1_top20.csv
results/filter_counts.json
results/g8_repro.json
results/hit_pred.csv
results/metrics.csv
results/metrics_summary.csv
results/pr_curves.csv
results/rationale_candidates.csv
results/rationale_selection.csv
results/rationales_e3.csv
results/rationales_e3_summary.json
results/remaining_after_filters.csv
results/split_analysis.json
results/topk_overlap.csv
""".splitlines() if name]

missing = [path.as_posix() for path in paths if not path.is_file()]
if missing:
    parser.exit(1, "Missing required package files:\n  " + "\n  ".join(missing) + "\n")

# Open exclusively: keep the old submission (and any other existing output).
try:
    target = output.open("xb")
except FileExistsError:
    parser.exit(1, f"Output already exists: {output}\nChoose a new .zip path.\n")

try:
    with target, ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            archive.write(path, arcname=path.as_posix())
except BaseException:
    output.unlink(missing_ok=True)
    raise

print(f"Wrote {output} ({len(paths)} files, {output.stat().st_size:,} bytes)")
PY
