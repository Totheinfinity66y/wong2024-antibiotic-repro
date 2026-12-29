"""Prepare frozen Chemprop v2 input tensors before upload. Contains no user credentials."""

import argparse
from pathlib import Path

import chemprop
import numpy as np
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from rdkit import Chem, rdBase

from .design import ROOT, load


def pack(df, path):
    if chemprop.__version__ != "2.2.1" or rdBase.rdkitVersion != "2023.09.6":
        raise RuntimeError("Use the pinned CPU environment to encode all graphs")
    encode = SimpleMoleculeMolGraphFeaturizer()
    graphs = [encode(Chem.MolFromSmiles(s)) for s in df.smiles]
    offsets = lambda values: np.cumsum([0] + values, dtype=np.int64)
    for g in graphs:
        if not np.array_equal(g.rev_edge_index, np.arange(len(g.E)) ^ 1):
            raise ValueError("Unexpected reverse-edge order")
    np.savez_compressed(
        path,
        V=np.concatenate([g.V for g in graphs]).astype("f"),
        E=np.concatenate([g.E for g in graphs]).astype("f"),
        edge=np.concatenate([g.edge_index for g in graphs], axis=1).astype("i"),
        vp=offsets([len(g.V) for g in graphs]),
        ep=offsets([len(g.E) for g in graphs]),
        chemprop=chemprop.__version__,
        rdkit=rdBase.rdkitVersion,
    )
    print(path, path.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--design", type=Path, default=ROOT / "runs" / "design")
    p.add_argument("--tasks", nargs="+", default=["esol", "wong"])
    a = p.parse_args()
    for task in a.tasks:
        pack(load(a.design, task), a.design / f"{task}.npz")
