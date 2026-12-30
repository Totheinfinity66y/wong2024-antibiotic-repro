"""默认跑 5 轮。传入 --epochs 50 可用相同数据进行较长的独立训练。"""
import argparse
from pathlib import Path
import os
import sys
import sysconfig
import subprocess
import time
from importlib.metadata import version

from workdir import workdir
ROOT = workdir()
os.chdir(ROOT)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--epochs", type=int, choices=(5, 50), default=5)
epochs = parser.parse_args().epochs
run = Path("runs") / f"cpu_{epochs}"
run.mkdir(parents=True, exist_ok=False)
print("Output:", run, flush=True)
env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
           PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
exe = Path(sysconfig.get_path("scripts")) / ("chemprop.exe" if os.name == "nt" else "chemprop")
if not exe.is_file():
    raise FileNotFoundError(f"Install Chemprop in this Python environment: {exe}")
args = [
    str(exe), "train",
    "--data-path", "data/solubility_split.csv", "--output-dir", str(run),
    "--smiles-columns", "smiles", "--target-columns", "logSolubility",
    "--splits-column", "split", "--task-type", "regression",
    "--accelerator", "cpu", "--devices", "1", "--num-workers", "0",
    "--epochs", str(epochs), "--batch-size", "32", "--metrics", "rmse", "mae",
    "--data-seed", "42", "--pytorch-seed", "42",
]
with (run / "train.log").open("w", encoding="utf-8") as log:
    print(subprocess.list2cmdline(args), file=log)
    print(sys.version, file=log)
    for name in ("chemprop", "torch", "rdkit", "lightning", "pandas"):
        print(name, version(name), file=log)
    log.flush()
    start = time.perf_counter()
    result = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, env=env)
    elapsed = time.perf_counter() - start
    print(f"Elapsed with startup and testing: {elapsed:.1f} s", file=log)
print(f"Elapsed: {elapsed:.1f} s")
if result.returncode:
    print((run / "train.log").read_text(encoding="utf-8", errors="replace")[-1600:])
    raise SystemExit(result.returncode)

# 只在训练完成后检查留出集预测，使用训练集均值作最简单的对照。
import pandas as pd
df = pd.read_csv("data/solubility_split.csv")
test = df[df.split == "test"].reset_index(drop=True)
pred = pd.read_csv(run / "model_0" / "test_predictions.csv")
assert test.smiles.equals(pred.smiles), "Check prediction row order before joining"
test["prediction"] = pred["logSolubility"]
test["train_mean"] = df.loc[df.split == "train", "logSolubility"].mean()
assert test.notna().all().all()
test.to_csv(run / "test_comparison.csv", index=False)
scores = []
for name in ("prediction", "train_mean"):
    error = test[name] - test.logSolubility
    scores.append(dict(model=name, RMSE=error.pow(2).mean()**0.5, MAE=error.abs().mean()))
scores = pd.DataFrame(scores)
scores.to_csv(run / "scores.csv", index=False)
print(scores.to_string(index=False))
