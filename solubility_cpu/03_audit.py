"""复核原始划分和预测，追踪消息传递并重复计算重编号后的输出。"""
import json
import argparse
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
from chemprop import models, featurizers, data

from workdir import workdir
root = workdir()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", choices=["cpu_5", "cpu_50"], nargs="?", default="cpu_5")
run = root / "runs" / parser.parse_args().run
out = run / "audit"
out.mkdir(exist_ok=True)
torch.set_num_threads(4)
df = pd.read_csv(root / "data/solubility_split.csv")
raw = pd.read_csv(root / "data/regression.csv")
pd.testing.assert_frame_equal(df[list(raw)], raw)
groups = json.loads((run / "splits.json").read_text())[0]
for name in ("train", "val", "test"):
    assert groups[name] == df.index[df.split == name].tolist()
df["structure"] = df.smiles.map(lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s)))
assert df.groupby("structure").split.nunique().max() == 1
print(df.groupby("split").agg(n=("smiles","size"), unique=("structure","nunique"),
      mean=("logSolubility","mean"), low=("logSolubility","min"), high=("logSolubility","max")))
test = df[df.split == "test"].copy()
saved = pd.read_csv(run / "model_0/test_predictions.csv")
assert saved.smiles.tolist() == test.smiles.tolist()
test["prediction"] = saved.logSolubility.to_numpy()
train_y = df.loc[df.split == "train","logSolubility"]
test["baseline"] = train_y.mean()
scores = pd.read_csv(run / "scores.csv").set_index("model")
for col, label in [("prediction","prediction"),("baseline","train_mean")]:
    delta = test[col] - test.logSolubility
    np.testing.assert_allclose([np.sqrt((delta**2).mean()), delta.abs().mean()],
                               scores.loc[label,["RMSE","MAE"]], atol=1e-7)
    test[col+"_ae"] = delta.abs()
print("Improvement %", (100*(1-scores.loc["prediction"]/scores.loc["train_mean"])).to_dict())
print("Individual wins", (test.prediction_ae < test.baseline_ae).sum())
print(test[["logSolubility","prediction","prediction_ae"]].describe())
print(test.nlargest(3,"prediction_ae").to_string())

model = models.MPNN.load_from_file(run/"model_0/best.pt", map_location="cpu").eval()
featurize = featurizers.SimpleMoleculeMolGraphFeaturizer()
def batch(mol):
    return data.BatchMolGraph([featurize(mol)])

def trace(mol, graph):
    mp = model.message_passing
    h0 = mp.initialize(graph)
    h = mp.tau(h0)
    start, end = graph.edge_index
    # 选一条从至少有三个邻居的原子出发的有向边，手动核对排除反向边的加和。
    edge = next(i for i, a in enumerate(start) if int((end == a).sum()) >= 3)
    rev = int(graph.rev_edge_index[edge])
    incoming = torch.where(end == start[edge])[0].tolist()
    kept = [i for i in incoming if i != rev]
    manual = h[kept].sum(0)
    actual = mp.message(h,graph)[edge]
    torch.testing.assert_close(manual, actual, rtol=1e-5, atol=1e-6)
    states = mp(graph)
    fp = model.fingerprint(graph)
    torch.testing.assert_close(fp, states.sum(0,keepdim=True)/100)
    z = model.predictor.ffn(fp).item()
    y = model(graph).item()
    assert abs(z*train_y.std(ddof=0)+train_y.mean()-y) < 1e-5
    record = dict(formula=rdMolDescriptors.CalcMolFormula(mol), atoms=mol.GetNumAtoms(),
        bonds=mol.GetNumBonds(), atom_matrix=list(graph.V.shape), bond_matrix=list(graph.E.shape),
        edge_index=list(graph.edge_index.shape), rev_edge_index=list(graph.rev_edge_index.shape),
        initial_edges=list(h0.shape), atom_states=list(states.shape), fingerprint=list(fp.shape),
        n_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        edge=graph.edge_index[:,edge].tolist(), incoming=graph.edge_index[:,incoming].T.tolist(),
        kept=graph.edge_index[:,kept].T.tolist(), excluded=graph.edge_index[:,rev].tolist(),
        max_message_delta=float((actual-manual).abs().max()), scaled_output=z,
        prediction=y, train_mean=train_y.mean(), train_std=train_y.std(ddof=0))
    print(record)
    (out/"trace.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    drawer = rdMolDraw2D.MolDraw2DCairo(1050,540)
    drawer.drawOptions().addAtomIndices = True
    drawer.drawOptions().annotationFontScale = 0.85
    rdMolDraw2D.PrepareAndDrawMolecule(drawer,mol)
    drawer.FinishDrawing()
    (out/"sample.png").write_bytes(drawer.GetDrawingText())

values = []
with torch.inference_mode():
    for i, s in enumerate(test.smiles):
        m = Chem.MolFromSmiles(s)
        g = batch(m)
        if i == 0:
            trace(m,g)
        reversed_m = Chem.RenumberAtoms(m,list(reversed(range(m.GetNumAtoms()))))
        assert Chem.MolToSmiles(m) == Chem.MolToSmiles(reversed_m)
        values.append([model(g).item(), model(batch(reversed_m)).item()])
test[["original_order","reverse_order"]] = values
test["order_abs_diff"] = (test.original_order-test.reverse_order).abs()
test["reload_abs_diff"] = (test.original_order-test.prediction).abs()
assert test.reload_abs_diff.max() < 1e-5 and test.order_abs_diff.max() < 1e-5
print("Order and reload differences",test[["order_abs_diff","reload_abs_diff"]].agg(["mean","max"]))
print("Below tolerance",int((test.order_abs_diff<1e-5).sum()))
test.to_csv(out/"check.csv", index_label="source_index")

# 重新推理验证集，核实日志里的标准化 RMSE 如何换回文件标签的尺度。
val = df.loc[df.split=="val",["smiles","logSolubility"]].copy()
with torch.inference_mode():
    val["prediction"] = [model(batch(Chem.MolFromSmiles(s))).item() for s in val.smiles]
val.to_csv(out/"validation.csv",index_label="source_index")
log = pd.read_csv(run/"model_0/trainer_logs/version_0/metrics.csv").groupby("epoch").first()
best = log.loc[log.val_loss.idxmin()]
diff = val.prediction-val.logSolubility
original = [np.sqrt((diff**2).mean()),diff.abs().mean()]
np.testing.assert_allclose(original,best[["val/rmse","val/mae"]]*train_y.std(ddof=0),atol=1e-5)
print("Validation RMSE and MAE in original units:",original)
