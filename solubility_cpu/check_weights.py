"""Verify the eight archived weight files using raw float arrays and NumPy.

This is specific to these eight saved Chemprop models. Verify the hashes before
reading the fixed storage layout. Do not unpickle model metadata or run PyTorch.
"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def weights(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unrecognised weights: {path}")
    # Storage IDs from the state dictionaries of these exact eight archives.
    shapes = [(300, 86), (300, 300), (300, 372), (300,), (300, 300), (300,), (1, 300), (1,)]
    with ZipFile(path) as z:
        def data(i):
            return np.frombuffer(z.read(f"best/data/{i}"), dtype="<f4")
        tensors = [data(i).reshape(shape) for i, shape in enumerate(shapes, start=12)]
        return (*tensors, data(10)[0], data(11)[0])


def predict(arrays, index, params):
    wi, wh, wo, bo, w1, b1, w2, b2, mu, sigma = params
    i, j = arrays["vp"][index:index+2]
    a, b = arrays["ep"][index:index+2]
    v, e = arrays["V"][i:j], arrays["E"][a:b]
    src, dst = arrays["edge"][:, a:b]
    reverse = np.arange(len(src)) ^ 1
    if not np.array_equal(src, dst[reverse]):
        raise ValueError("Unexpected reverse edges")

    def incoming(h):
        value = np.zeros((len(v), h.shape[1]), dtype=h.dtype)
        np.add.at(value, dst, h)
        return value

    h0 = np.concatenate((v[src], e), axis=1) @ wi.T
    h = np.maximum(h0, 0)
    for _ in range(2):
        h = np.maximum(h0 + (incoming(h)[src] - h[reverse]) @ wh.T, 0)
    atoms = np.maximum(np.concatenate((v, incoming(h)), axis=1) @ wo.T + bo, 0)
    fp = atoms.sum(axis=0) / np.float32(100)
    y = w2 @ np.maximum(w1 @ fp + b1, 0) + b2
    return float(y[0] * sigma + mu)


def encode_sample(source):
    """Independent V2 encoder for this regression sample. See Chemprop v2.3.1."""
    from rdkit import Chem
    from rdkit.Chem.rdchem import HybridizationType as H, BondType as B

    def hot(value, options):
        return [int(value == x) for x in options] + [int(value not in options)]

    def atom(a):
        return (hot(a.GetAtomicNum(), [*range(1, 37), 53]) + hot(a.GetTotalDegree(), range(6))
                + hot(a.GetFormalCharge(), [-1, -2, 1, 2, 0]) + hot(int(a.GetChiralTag()), range(4))
                + hot(a.GetTotalNumHs(), range(5))
                + hot(a.GetHybridization(), [H.S, H.SP, H.SP2, H.SP2D, H.SP3, H.SP3D, H.SP3D2])
                + [float(a.GetIsAromatic()), a.GetMass() * 0.01])

    def bond(b):
        types = [B.SINGLE, B.DOUBLE, B.TRIPLE, B.AROMATIC]
        return ([0] + hot(b.GetBondType(), types)[:4] + [b.GetIsConjugated(), b.IsInRing()]
                + hot(int(b.GetStereo()), range(6)))

    v, e, edges, vp, ep = [], [], [], [0], [0]
    for row in rows(source):
        mol = Chem.MolFromSmiles(row["smiles"])
        v.extend(map(atom, mol.GetAtoms()))
        for b in mol.GetBonds():
            start, end = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            e.extend([bond(b)] * 2)
            edges.extend([(start, end), (end, start)])
        vp.append(len(v))
        ep.append(len(e))
    return dict(V=np.asarray(v, "f"), E=np.asarray(e, "f"), edge=np.asarray(edges, "i").T,
                vp=np.asarray(vp), ep=np.asarray(ep))


def verify(graph_file):
    if graph_file is None:
        arrays = encode_sample(HERE / "data/regression.csv")
    else:
        with np.load(graph_file, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in ("vp", "ep", "V", "E", "edge")}
    checks = {item["file"]: item["sha256"] for item in rows(HERE / "checksums.csv")
              if item["file"].endswith("/best.pt")}
    if len(checks) != 8 or len(arrays["vp"]) != 501:
        raise ValueError("Expected eight models on the 500-row sample")
    results = []
    for name, checksum in checks.items():
        path = HERE / name
        params = weights(path, checksum)
        run = path.parents[1]
        sample = run.parent / "input.csv" if run.name == "nn" else HERE / "data/solubility_split.csv"
        frame = rows(sample)
        ids = [i for i, row in enumerate(frame) if row["split"] == "test"]
        test = rows(path.with_name("test_predictions.csv"))
        if len(ids) != 50 or [frame[i]["smiles"] for i in ids] != [row["smiles"] for row in test]:
            raise ValueError(f"Test identity mismatch: {name}")
        actual = np.array([predict(arrays, i, params) for i in ids])
        expected = [float(row["logSolubility"]) for row in test]
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5, equal_nan=False)
        results.append((name, len(ids), np.abs(actual - expected).max()))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", type=Path, default=HERE / "data/audit_graphs.npz")
    parser.add_argument("--from-smiles", action="store_true", help="Build the graphs again using RDKit")
    args = parser.parse_args()
    for name, n, diff in verify(None if args.from_smiles else args.graphs):
        print(f"{name}  n={n}  max_abs_diff={diff:.8g}")
