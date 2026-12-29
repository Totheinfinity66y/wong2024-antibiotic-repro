"""Render a Kaggle script from the same tested network, trainer, and frozen split assignments."""

import argparse
import json
import re
from pathlib import Path

from .design import ROOT, digest


def build(folder, account, suffix, notebook=False):
    data = folder / "compact.xz"
    if not re.fullmatch("[a-z0-9-]+", suffix) or not re.fullmatch("[a-zA-Z0-9_-]+", account):
        raise ValueError("Invalid identifier")
    title = "Wong split study " + suffix
    slug = "wong-split-study-" + suffix
    dataset = f"{account}/wong-fixed-graphs-{suffix}"
    (folder / "dataset").mkdir(exist_ok=True)
    (folder / "kernel").mkdir(exist_ok=True)
    (folder / "dataset" / "wong.xz").write_bytes(data.read_bytes())
    meta = {"title": "Wong fixed graphs " + suffix, "id": dataset, "licenses": [{"name": "other"}]}
    (folder / "dataset" / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    meta = {
        "id": account + "/" + slug,
        "title": title,
        "code_file": "train.py",
        "language": "python",
        "kernel_type": "script",
        "enable_gpu": True,
        "machine_shape": "NvidiaTeslaT4",
        "is_private": True,
        "enable_internet": False,
        "dataset_sources": [dataset],
        "competition_sources": [],
        "kernel_sources": [],
    }
    if notebook:
        meta.update(code_file="train.ipynb", kernel_type="notebook")
    (folder / "kernel" / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    sources = {
        f.name: f.read_text(encoding="utf8")
        for f in (ROOT / "unified").glob("*.py")
        if f.name in ("network.py", "run.py", "design.py", "__init__.py")
    }
    # GPU workers load frozen graph inputs and labels. No RDKit install on the accelerator.
    launcher = (
        "EXPECTED = " + repr(digest(data.read_bytes())) + "\nSOURCES = " + repr(sources) + "\n"
    )
    launcher += (ROOT / "unified" / "worker.txt").read_text(encoding="utf8")
    compile(launcher, "train.py", "exec")
    if notebook:
        nb = {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {
                "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}
            },
            "cells": [
                {
                    "cell_type": "code",
                    "id": "run",
                    "execution_count": None,
                    "outputs": [],
                    "metadata": {},
                    "source": launcher.splitlines(keepends=True),
                }
            ],
        }
        (folder / "kernel" / "train.ipynb").write_text(json.dumps(nb), encoding="utf8")
    else:
        (folder / "kernel" / "train.py").write_text(launcher, encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, default=ROOT / "runs" / "gpu")
    p.add_argument("--account", required=True)
    p.add_argument("--suffix", required=True)
    p.add_argument("--notebook", action="store_true")
    a = p.parse_args()
    build(a.dir, a.account, a.suffix, a.notebook)
