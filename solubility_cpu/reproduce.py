"""Run the CPU experiments or reproduce figures in a fresh directory."""
import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys

from workdir import HERE, NAMES, workdir


def verify_source(folder, mode):
    with (HERE / "checksums.csv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            path = folder / row["file"]
            if path.suffix == ".pt" and mode == "plots":
                continue
            if not path.is_file():
                raise FileNotFoundError(f"Need original CPU archive (--source): {path}")
            data = path.read_bytes()
            if path.suffix not in (".png", ".pt"):
                data = data.replace(b"\r\n", b"\n")
            if sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Input differs from the recorded CPU run: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "plots", "audit", "splits"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--source", type=Path, default=HERE, help="Extracted CPU archive for plots or audit")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    if args.out:
        os.environ["SOLUBILITY_WORKDIR"] = str(args.out.resolve())
    else:
        os.environ["SOLUBILITY_WORKDIR"] = str(HERE.parent / "runs" / ("cpu_" + args.mode))
    out = workdir()
    if args.mode in ("plots", "audit"):
        verify_source(args.source, args.mode)
        if (args.source / "runs").resolve() in out.parents:
            raise ValueError("Keep the copy outside the source archive")
    out.mkdir(parents=True, exist_ok=False)
    (out / "figures").mkdir()
    os.environ.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")

    def run(script, *params):
        print(f"> {script} {' '.join(params)}", flush=True)
        subprocess.run([sys.executable, str(HERE / script), *params], cwd=out, check=True)

    if args.mode in ("plots", "audit"):
        shutil.copytree(args.source / "data", out / "data")
        skip = ["*.log", "*.ckpt", "checkpoints", "hparams.yaml"]
        if args.mode == "plots":
            skip.append("*.pt")
        shutil.copytree(args.source / "runs", out / "runs", ignore=shutil.ignore_patterns(*skip))
        for epochs, old in NAMES.items():
            (out / "runs" / old).rename(out / "runs" / f"cpu_{epochs}")
    else:
        (out / "data").mkdir()
        shutil.copyfile(HERE / "data/regression.csv", out / "data/regression.csv")
        run("01_prepare.py")
        run("07_splits.py")
        if args.mode == "splits":
            print(out)
            return

    for epochs in NAMES:
        if args.mode == "train":
            run("02_train.py", "--epochs", str(epochs))
        if args.mode != "plots":
            run("03_audit.py", f"cpu_{epochs}")
    if args.mode == "train":
        run("05_forest.py")
        run("08_train_splits.py", "--jobs", str(args.jobs))
    if args.mode != "plots":
        run("09_summary.py")
    run("04_figures.py")
    run("06_compare.py")
    run("10_plot_splits.py")
    print(out)


if __name__ == "__main__":
    main()
