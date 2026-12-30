"""检查 Chemprop 溶解度示例，按分子结构分组后随机划分。"""
import hashlib
import math
import random
import pandas as pd
from rdkit import Chem

from workdir import workdir
DATA = workdir() / "data"
SOURCE = "https://raw.githubusercontent.com/chemprop/chemprop/v2.3.1/tests/data/regression.csv"
SEED = 42
raw = DATA / "regression.csv"
checksum = hashlib.sha256(raw.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
if checksum != "4218c6125407370c7bfb6256fdf16191c09caa699e26fccefd945b184aed463c":
    raise ValueError("Unexpected Chemprop regression.csv")
df = pd.read_csv(raw, keep_default_na=False)
assert list(df) == ["smiles", "logSolubility"]
df["logSolubility"] = pd.to_numeric(df["logSolubility"], errors="raise")
assert df["logSolubility"].map(math.isfinite).all()

def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid molecule: {smiles!r}")
    return Chem.MolToSmiles(mol, canonical=True)

# 结构编号只用于划分，不作为模型输入。保留原始测量，不合并有差异的标签。
keys = df["smiles"].map(canonical)
groups = sorted(set(keys))
random.Random(SEED).shuffle(groups)
n = round(len(groups) * 0.1)
split = {k: "test" if i < n else "val" if i < 2*n else "train"
         for i, k in enumerate(groups)}
df["split"] = keys.map(split)
assert df.groupby(keys)["split"].nunique().max() == 1
assert set(df["split"]) == {"train", "val", "test"}
df.to_csv(DATA / "solubility_split.csv", index=False)
dupes = df.assign(canonical=keys)[keys.duplicated(keep=False)]
dupes.to_csv(DATA / "repeated_structures.csv", index=False)
print("Source", SOURCE)
print("SHA256", checksum)
print("Rows, unique structures:", len(df), len(groups))
print(df.groupby("split").size().to_string())
print(dupes.to_string(index=False))
