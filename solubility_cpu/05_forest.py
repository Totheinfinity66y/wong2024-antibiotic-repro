"""在实验 A 的原始划分上拟合二进制 Morgan 指纹随机森林。"""
import json
import time
import platform

import numpy as np
import pandas as pd
import rdkit
import sklearn
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from workdir import workdir
root = workdir()
out = root / "runs" / "rf_morgan_r2_2048_seed42"
out.mkdir(exist_ok=True)
df = pd.read_csv(root / "data/solubility_split.csv")
raw = pd.read_csv(root / "data/regression.csv")
pd.testing.assert_frame_equal(raw, df[list(raw)])
idx = json.loads((root / "runs/cpu_5/splits.json").read_text())[0]
for name in ("train","val","test"):
    assert df.index[df.split == name].tolist() == idx[name]

start = time.perf_counter()
mols = [Chem.MolFromSmiles(s) for s in df.smiles]
assert all(m is not None for m in mols)
assert df.groupby([Chem.MolToSmiles(m) for m in mols]).split.nunique().max() == 1
generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048, includeChirality=False, countSimulation=False
)
X = np.stack([generator.GetFingerprintAsNumPy(m) for m in mols])
assert X.shape == (len(df),2048) and np.isin(X,[0,1]).all()
features_s = time.perf_counter()-start
y = df.logSolubility.to_numpy()
forest = RandomForestRegressor(n_estimators=500, criterion="squared_error",
    bootstrap=True, max_features=1.0, max_depth=None, min_samples_leaf=1,
    min_samples_split=2, random_state=42, n_jobs=4)
start = time.perf_counter()
forest.fit(X[idx["train"]], y[idx["train"]])
train_s = time.perf_counter()-start
scores = []
outputs = []
for name in ("val","test"):
    rows = idx[name]
    block = df.loc[rows].copy()
    block["prediction"] = forest.predict(X[rows])
    block["abs_error"] = abs(block.prediction - block.logSolubility)
    scores.append({"split":name, "n":len(rows),
        "RMSE":root_mean_squared_error(y[rows],block.prediction),
        "MAE":mean_absolute_error(y[rows],block.prediction)})
    outputs.append(block)
pd.concat(outputs).to_csv(out/"predictions.csv",index_label="source_index")
pd.DataFrame(scores).to_csv(out/"scores.csv",index=False)
# 用测试集第一条记录解释二进制向量和各树输出如何聚合。
i = idx["test"][0]
votes = np.array([tree.predict(X[[i]])[0] for tree in forest.estimators_])
np.testing.assert_allclose(votes.mean(), outputs[1].prediction.iloc[0], atol=1e-10)
sample = dict(source_index=i,smiles=df.smiles[i],on_bits=np.flatnonzero(X[i]).tolist(),
              first_five_trees=votes[:5].tolist(),forest_mean=votes.mean())
record = dict(python=platform.python_version(),sklearn=sklearn.__version__,rdkit=rdkit.__version__,
              numpy=np.__version__, params=forest.get_params(),fingerprint=generator.GetInfoString(),
              feature_seconds=features_s,fit_seconds=train_s, sample=sample)
(out/"settings.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
print(pd.DataFrame(scores).to_string(index=False))
print("Fingerprint seconds, fit seconds:", features_s,train_s)
print("Bits, prediction:",len(sample["on_bits"]),sample)
