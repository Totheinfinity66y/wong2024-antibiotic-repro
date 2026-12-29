"""Lossless deduplication of repeated feature rows for the private transfer only."""

import hashlib
import io
import lzma
import zipfile
from pathlib import Path

import numpy as np


def pack(path):
    with zipfile.ZipFile(io.BytesIO(lzma.decompress(path.read_bytes()))) as archive:
        g = np.load(io.BytesIO(archive.read("wong.npz")), allow_pickle=False)
        out = {}
        for name in ["V", "E"]:
            a = np.ascontiguousarray(g[name])
            values, idx = np.unique(
                a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1]))).ravel(),
                return_inverse=True,
            )
            assert len(values) <= 65535
            out[name] = values.view("f").reshape(-1, a.shape[1])
            out[name + "id"] = idx.astype("u1" if len(values) < 256 else "<u2")
            assert np.array_equal(a, out[name][out[name + "id"]])
        edge = g["edge"]
        assert edge.min() >= 0 and edge.max() < 65536
        out["edge"] = edge[:, 0::2].astype("<u2")
        assert np.array_equal(edge[:, 1::2], out["edge"][::-1])
        for key in ("vp", "ep", "rdkit", "chemprop"):
            out[key] = g[key]
        out["assign"] = np.frombuffer(archive.read("assign.csv"), dtype="u1")
        out["jobs"] = np.frombuffer(archive.read("jobs.csv"), dtype="u1")
        buf = io.BytesIO()
        np.savez(buf, **out)
        return lzma.compress(buf.getvalue(), preset=3)


if __name__ == "__main__":
    p = Path("runs/gpu/wong.xz")
    data = pack(p)
    p.with_name("compact.xz").write_bytes(data)
    print(len(data), hashlib.sha256(data).hexdigest())
