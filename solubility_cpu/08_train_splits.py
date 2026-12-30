"""实验 D，使用同一份 input.csv 训练两种模型。用 --jobs 1 可串行运行。"""
import argparse
import gc
import json
import os
import sys
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1")
from workdir import workdir
ROOT = workdir()
os.chdir(ROOT)
BASE=Path("runs/split_study")

def train_seed(seed):
    import numpy as np
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    from sklearn.ensemble import RandomForestRegressor
    for kind in ("random","scaffold"):
        folder=BASE/f"{kind}_{seed}"
        path=folder/"input.csv"
        d=pd.read_csv(path)
        assert d.split.value_counts().to_dict()=={"train":400,"val":50,"test":50}
        # 保留之前的训练结果，防止重复运行时将两次日志混在一起。
        dest=folder/"nn"
        if dest.exists():
            raise FileExistsError(f"Use an empty output directory: {dest}")
        args=[sys.executable, "-c", "from chemprop.cli.main import main; main()", "train","--data-path",str(path),"--output-dir",str(dest),
              "--smiles-columns","smiles","--target-columns","logSolubility",
              "--splits-column","split","--task-type","regression","--accelerator","cpu",
              "--devices","1","--num-workers","0","--epochs","50","--batch-size","32",
              "--metrics","rmse","mae","--data-seed",str(seed),"--pytorch-seed",str(seed)]
        print(folder,"start",flush=True)
        start=time.perf_counter()
        with (folder/"train.log").open("w",encoding="utf-8") as log:
            print("chemprop " + " ".join(args[3:]), file=log, flush=True)
            subprocess.run(args, check=True, stdout=log, stderr=subprocess.STDOUT)
        nn_s=time.perf_counter()-start
        gc.collect()
        assert json.loads((dest/"splits.json").read_text())[0]=={
            k:d.index[d.split==k].tolist() for k in ["train","val","test"]}
        start=time.perf_counter()
        gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,
                   includeChirality=False,countSimulation=False)
        X=np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in d.smiles])
        train=d.split=="train"
        rf=RandomForestRegressor(n_estimators=500,criterion="squared_error",
             bootstrap=True,max_features=1.0,max_depth=None,min_samples_leaf=1,
             min_samples_split=2,random_state=seed,n_jobs=2)
        rf.fit(X[train],d.loc[train,"logSolubility"])
        hold=d.loc[~train].copy()
        hold["rf"]=rf.predict(X[~train])
        hold.to_csv(folder/"rf_predictions.csv",index_label="source_index")
        rf_s=time.perf_counter()-start
        info=dict(seed=seed,method=kind,nn_seconds=nn_s,rf_seconds=rf_s,rf=rf.get_params())
        (folder/"settings.json").write_text(json.dumps(info,indent=2))
        print(folder,"done",round(nn_s,1),round(rf_s,1),flush=True)
        del rf

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,choices=[1,2,3],default=3)
    parser.add_argument("--seeds",nargs="+",type=int,choices=[7,21,84],default=[7,21,84])
    args=parser.parse_args()
    if args.jobs==1:
        for seed in args.seeds:
            train_seed(seed)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(train_seed,args.seeds))
