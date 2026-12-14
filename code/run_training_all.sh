#!/usr/bin/env bash
# Train every unfinished fold, three at a time, skipping finished ones.
# Safe to re-run after a timeout: it only retrains folds without test_preds.csv.
set -u
cd "$(dirname "$0")/.." || exit 1
PY="C:/Users/Totheinfinity/.conda/envs/wong-repro/python.exe"
TAGS="random_42 random_43 random_44 scaffold_42 scaffold_43 scaffold_44"

for round in $(seq 1 40); do
  pending=""
  for t in $TAGS; do
    [ -f "runs/chemprop_$t/test_preds.csv" ] || pending="$pending $t"
  done
  if [ -z "$pending" ]; then echo "ALL FOLDS DONE"; exit 0; fi
  echo "== round $round, pending:$pending"
  for t in $pending; do echo "$t"; done | \
    xargs -P 2 -I{} "$PY" code/03_train_chemprop.py --splits {} --ensemble_size 1 --epochs 30
done
echo "round limit reached"
