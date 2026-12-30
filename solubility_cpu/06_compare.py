"""按源行号对齐同一批预测，核算原始尺度误差并绘制图 4。"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from workdir import workdir, plot_font
root = workdir()
runs = root/"runs"
short = runs/"cpu_5"
long = runs/"cpu_50"
rf = runs/"rf_morgan_r2_2048_seed42"
df = pd.read_csv(root/"data/solubility_split.csv")
df.index.name="source_index"
for run in (short,long):
    splits = json.loads((run/"splits.json").read_text())[0]
    assert all(df.index[df.split==k].tolist()==v for k,v in splits.items())
test = df[df.split=="test"].copy()
train = df[df.split=="train"].logSolubility
test["mean"] = train.mean()
pred = pd.read_csv(rf/"predictions.csv",index_col="source_index")
pred = pred[pred.split=="test"]
pd.testing.assert_frame_equal(pred[list(df)],test[list(df)])
test["rf"] = pred.prediction
for run,name in [(short,"dmpnn5"),(long,"dmpnn50")]:
    d = pd.read_csv(run/"test_comparison.csv")
    assert d.smiles.tolist()==test.smiles.tolist()
    np.testing.assert_allclose(d.logSolubility,test.logSolubility)
    test[name] = d.prediction.to_numpy()
table = []
for name in ("mean","dmpnn5","rf","dmpnn50"):
    err = test[name]-test.logSolubility
    assert np.isfinite(err).all()
    test[name+"_ae"] = err.abs()
    table.append([name,np.sqrt((err**2).mean()),err.abs().mean(),test[name].std(ddof=0)])
scores = pd.DataFrame(table, columns=["model","RMSE","MAE","std_prediction"]).set_index("model")
for run,col in [(short,"dmpnn5"),(long,"dmpnn50"),(rf,"rf")]:
    other=pd.read_csv(run/"scores.csv",index_col=0).loc["test" if col=="rf" else "prediction"]
    np.testing.assert_allclose(other[["RMSE","MAE"]],scores.loc[col,["RMSE","MAE"]],atol=1e-6)
print(scores)
print("Reduction vs RF",1-scores.loc["dmpnn50"]/scores.loc["rf"])
print("wins vs RF and short", (test.dmpnn50_ae<test.rf_ae).sum(),(test.dmpnn50_ae<test.dmpnn5_ae).sum())
test["gain_vs_rf"] = test.rf_ae - test.dmpnn50_ae
cols=["logSolubility","rf","dmpnn5","dmpnn50","gain_vs_rf"]
print(test.loc[[1,316,216,482,test.gain_vs_rf.idxmax(),test.gain_vs_rf.idxmin()],cols])
test.to_csv(runs/"paired_test.csv")
scores.to_csv(runs/"paired_scores.csv")
m = pd.read_csv(long/"model_0/trainer_logs/version_0/metrics.csv").groupby("epoch").first()
assert len(m)==50 and not m["val_loss"].isna().any()
best = int(m.val_loss.idxmin())
y = m["val/rmse"]*train.std(ddof=0)
print("chosen",best+1,"RMSE",y.loc[best],"MAE",m.loc[best,"val/mae"]*train.std(ddof=0),
      "last",y.iloc[-1],"best MSE",m.val_loss.min())
ink,blue,green,light,red = "#18334b","#2666ab","#057564","#8297ad","#ac4e24"
matplotlib.rcParams.update({"font.family":plot_font(),"axes.unicode_minus":False,
    "font.size":11,"text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,
    "ytick.color":ink,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#b4c1cd","axes.titleweight":"bold","axes.titlepad":14})
fig,(a,b)=plt.subplots(1,2,figsize=(12.5,4.8),layout="constrained")
a.set_title("A  验证集误差随训练轮次的变化",loc="left")
a.plot(m.index+1,y,c=blue,lw=2.1)
a.scatter(best+1,y.loc[best],s=62,color=green,zorder=4)
a.annotate(f"第 {best+1} 轮   {y.loc[best]:.3f}",(best+1,y.loc[best]),xytext=(best-5,1.47),
           color=green,weight="bold",arrowprops={"arrowstyle":"->","color":green})
a.set(xlabel="训练轮次",ylabel="RMSE（原始标签尺度）",xticks=[1,10,20,30,40,50],ylim=(.55,max(y)+.12))
b.set_title("B  相同 50 条测试记录上的误差",loc="left")
names=["训练均值","D-MPNN · 5 轮","Morgan + RF",f"D-MPNN · 第 {best+1} 轮"]
rows=np.arange(4)
for offset,metric,c in [(-.17,"RMSE",blue),(.17,"MAE",green)]:
    bars=b.barh(rows+offset,scores[metric],height=.29,color=c,label=metric)
    b.bar_label(bars,fmt="%.3f",padding=4,fontsize=10)
b.set(yticks=rows,yticklabels=names,xlim=(0,2.12),ylim=(3.55,-.55),xlabel="误差越小越好")
b.legend(loc="lower right",frameon=False,fontsize=10)
for ax,axis in [(a,"y"),(b,"x")]:
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color="#dce4ec",lw=.8)
fig.savefig(root/"figures/comparison.png",dpi=190,bbox_inches="tight",pad_inches=.18)
