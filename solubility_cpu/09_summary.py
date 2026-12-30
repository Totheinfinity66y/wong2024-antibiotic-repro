"""核对实验 D 的划分、模型和逐行预测，生成逐次与跨种子结果。"""
import json
from itertools import combinations
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from chemprop import data, models, featurizers

torch.set_num_threads(2)
from workdir import workdir
root = workdir()
base=root/"runs/split_study"
raw=pd.read_csv(root/"data/regression.csv")
mol=[Chem.MolFromSmiles(s) for s in raw.smiles]
keys=pd.Series([Chem.MolToSmiles(m) for m in mol])
scaf=pd.Series([MurckoScaffoldSmiles(mol=m,includeChirality=False) for m in mol])
featurize=featurizers.SimpleMoleculeMolGraphFeaturizer()
metrics=[]
blocks=[]
audits=[]
for group in pd.read_csv(base/"splits_summary.csv").itertuples():
    method,seed=group.method,group.seed
    folder=base/f"{method}_{seed}"
    nn=folder/"nn"
    df=pd.read_csv(folder/"input.csv")
    pd.testing.assert_frame_equal(df[list(raw)],raw)
    idx=json.loads((nn/"splits.json").read_text())[0]
    assert idx=={k:df.index[df.split==k].tolist() for k in ("train","val","test")}
    assert list(map(len,[idx["train"],idx["val"],idx["test"]]))==[400,50,50]
    assert keys.groupby(keys).size().sum()==len(df)
    assert df.split.groupby(keys).nunique().max()==1
    if method=="scaffold":
        assert df.split.groupby(scaf).nunique().max()==1
    rf=pd.read_csv(folder/"rf_predictions.csv",index_col="source_index")
    pd.testing.assert_frame_equal(rf[list(df)],df.loc[df.split!="train"],check_names=False)
    pred=pd.read_csv(nn/"model_0/test_predictions.csv")
    test=df.loc[idx["test"]].copy()
    assert pred.smiles.tolist()==test.smiles.tolist()
    test["DMPNN"]=pred.logSolubility.to_numpy()
    test["RF"]=rf.loc[test.index,"rf"]
    test["method"]=method
    test["seed"]=seed
    test["scaffold"]=scaf.loc[test.index]
    test["in_train"]=test.scaffold.isin(scaf.loc[idx["train"]])
    assert test.in_train.sum()==group.seen_in_train
    test["source_index"]=test.index
    test["mean"]=df.loc[idx["train"],"logSolubility"].mean()
    log=pd.read_csv(nn/"model_0/trainer_logs/version_0/metrics.csv").groupby("epoch").first()
    assert len(log)==50 and log.val_loss.notna().all()
    best=int(log.val_loss.idxmin())
    model=models.MPNN.load_from_file(nn/"model_0/best.pt",map_location="cpu").eval()
    with torch.inference_mode():
        def predict(part):
            return model(data.BatchMolGraph([featurize(mol[i]) for i in idx[part]])).flatten().numpy()
        reload_diff=np.abs(predict("test")-test.DMPNN).max()
        assert reload_diff<1e-5
        val_y=df.loc[idx["val"],"logSolubility"]
        val_rmse=np.sqrt(((predict("val")-val_y)**2).mean())
        saved=log.loc[best,"val/rmse"]*df.loc[idx["train"],"logSolubility"].std(ddof=0)
        np.testing.assert_allclose(val_rmse,saved,atol=1e-5)
    for name in ["DMPNN","RF","mean"]:
        err=test[name]-test.logSolubility
        assert np.isfinite(err).all()
        test[name+"_ae"]=err.abs()
        metrics.append(dict(method=method,seed=seed,model=name,RMSE=np.sqrt((err**2).mean()),
                            MAE=err.abs().mean()))
    audits.append(dict(method=method,seed=seed,best_epoch=best+1,validation_rmse=val_rmse,
                       reload_max_diff=reload_diff,test_mean=test.logSolubility.mean(),
                       test_sd=test.logSolubility.std(ddof=0),nn_wins=int((test.DMPNN_ae<test.RF_ae).sum())))
    blocks.append(test)

results=pd.DataFrame(metrics)
all_test=pd.concat(blocks,ignore_index=True)
assert len(results)==18 and len(all_test)==300
summary=results.groupby(["method","model"])[["RMSE","MAE"]].agg(["mean","std"])
summary.columns=["_".join(c) for c in summary.columns]
summary.to_csv(base/"summary.csv")
results.to_csv(base/"scores.csv",index=False)
all_test.to_csv(base/"predictions.csv",index=False)
pd.DataFrame(audits).to_csv(base/"audit.csv",index=False)
print(summary.round(5).to_string())
print(results.pivot(index=["method","seed"],columns="model",values=["RMSE","MAE"]).round(4))
print(pd.DataFrame(audits).to_string(index=False))
sets={}
for method, block in all_test.groupby("method"):
    samples=[set(b.source_index) for _,b in block.groupby("seed")]
    sets[method]=set.union(*samples)
    print(method,len(sets[method]),"distinct test rows, pairwise overlap",
          [len(a&b) for a,b in combinations(samples,2)])
print("Shared across protocols:",len(set.intersection(*sets.values())))
