"""实验 D：按完整结构或 Murcko 骨架分组。划分时不使用目标值。"""
import csv
from collections import Counter
import random
import hashlib
from rdkit import Chem
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

from workdir import workdir
ROOT = workdir()
OUT = ROOT / "runs" / "split_study"
SEEDS = (7, 21, 84)
raw = ROOT / "data/regression.csv"
assert hashlib.sha256(raw.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == "4218c6125407370c7bfb6256fdf16191c09caa699e26fccefd945b184aed463c"
with raw.open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
mols = [Chem.MolFromSmiles(row["smiles"]) for row in rows]
structures = [Chem.MolToSmiles(m) for m in mols]
scaffolds = [MurckoScaffoldSmiles(mol=m,includeChirality=False) for m in mols]
assert len(rows) == 500 and len(set(structures)) == 498

def write(path, entries):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(entries[0]))
        w.writeheader()
        w.writerows(entries)

def assign(keys, seed):
    counts = Counter(keys)
    # Yang 等将超过目标测试集一半的大组固定到训练集。其余组随机排序，整组放入。
    pool = sorted(k for k,n in counts.items() if n <= 25)
    random.Random(seed).shuffle(pool)
    mapping = {k:"train" for k in counts}
    for name in ("test","val"):
        left = 50
        for k in pool:
            if mapping[k]=="train" and counts[k] <= left:
                mapping[k] = name
                left -= counts[k]
            if left == 0:
                break
        assert left == 0
    return [mapping[k] for k in keys]

OUT.mkdir(parents=True, exist_ok=True)
write(OUT/"structures.csv", [dict(source_index=i,canonical=key,scaffold=scaffolds[i])
                            for i,key in enumerate(structures)])
summary = []
for seed in SEEDS:
    for kind,keys in [("random",structures),("scaffold",scaffolds)]:
        labels = assign(keys,seed)
        assert Counter(labels) == {"train":400,"val":50,"test":50}
        assert len(set(zip(structures,labels))) == len(set(structures))
        if kind=="scaffold":
            assert len(set(zip(scaffolds,labels))) == len(set(scaffolds))
        folder=OUT/f"{kind}_{seed}"
        folder.mkdir(exist_ok=True)
        entries = [dict(**row,split=labels[i]) for i,row in enumerate(rows)]
        write(folder/"input.csv",entries)
        train_keys = {s for s,a in zip(scaffolds,labels) if a=="train"}
        test = [s for s,a in zip(scaffolds,labels) if a=="test"]
        entry = dict(method=kind,seed=seed,train=400,val=50,test=50,
                     test_keys=len(set(test)),seen_in_train=sum(s in train_keys for s in test),
                     empty=test.count(""),benzene=test.count("c1ccccc1"))
        summary.append(entry)
        print(entry)
write(OUT/"splits_summary.csv",summary)
