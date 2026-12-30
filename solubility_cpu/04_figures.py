"""根据已保存的预测表和日志绘制图 1–3。无需训练。"""
import json
import shutil
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from workdir import workdir, plot_font
root = workdir()
run = root/"runs/cpu_5"
figs = root/"figures"
figs.mkdir(exist_ok=True)
shutil.copyfile(run/"audit/sample.png",figs/"sample.png")
scale = json.loads((run/"audit/trace.json").read_text())["train_std"]
log = pd.read_csv(run/"model_0/trainer_logs/version_0/metrics.csv").groupby("epoch").first()
d = pd.read_csv(run/"audit/check.csv")
ink,blue,teal,red = "#18334b","#2865ad","#07776d","#b34220"
mpl.rcParams.update({"font.family":plot_font(),"axes.unicode_minus":False,
    "font.size":11,"text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,
    "ytick.color":ink,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#b4c1cd","axes.titleweight":"bold","axes.titlepad":12})
def style(ax,title,xlab,ylab):
    ax.set_title(title,loc="left",fontsize=13)
    ax.set_xlabel(xlab,labelpad=6)
    ax.set_ylabel(ylab,labelpad=6)
    ax.grid(axis="y",color="#dce4ec",lw=.7)
    ax.set_axisbelow(True)
def save(fig,name):
    fig.savefig(figs/name,dpi=190,facecolor="white",bbox_inches="tight",pad_inches=.19)
    plt.close(fig)
fig,(a,b)=plt.subplots(1,2,figsize=(11.2,4.4),layout="constrained")
style(a,"A  训练与验证损失","训练轮次","均方误差（标准化尺度）")
style(b,"B  验证集误差","训练轮次","误差（原始标签尺度）")
for ax,col,y,label,c,marker in [(a,"train_loss_epoch",1,"训练",blue,"o"),(a,"val_loss",1,"验证",teal,"s"),
                              (b,"val/rmse",scale,"RMSE",blue,"o"),(b,"val/mae",scale,"MAE",teal,"s")]:
    series=log[col]*y
    ax.plot(log.index+1,series,label=label,color=c,lw=2.4,marker=marker,ms=6)
    ax.text(5.12,series.iloc[-1],f"{series.iloc[-1]:.3f}",va="center",color=c)
    ax.set(xticks=range(1,6),xlim=(.8,5.93))
for ax in (a,b):
    ax.margins(y=.16)
    ax.legend(frameon=False,ncol=2,loc="upper right")
save(fig,"learning.png")
fig,(a,b)=plt.subplots(1,2,figsize=(11.7,5.45),layout="constrained")
style(a,"A  预测值与实测值","实测 logSolubility","预测 logSolubility")
style(b,"B  各样本的绝对误差","均值基线的绝对误差","D-MPNN 的绝对误差")
for ax,x,y,lo,hi,label in [(a,"logSolubility","prediction",-8.6,1,"理想预测"),(b,"baseline_ae","prediction_ae",-.23,5.35,"两种方法误差相等")]:
    ax.set(xlim=(lo,hi),ylim=(lo,hi),aspect="equal")
    ax.plot([lo,hi],[lo,hi],"--",lw=1.4,color="#778797",label=label)
    ax.scatter(d[x],d[y],s=35,color=blue,alpha=.78,edgecolor="white",linewidth=.55)
    for idx in [316,216,482]:
        row=d[d.source_index==idx].iloc[0]
        ax.scatter(row[x],row[y],s=48,color=red,edgecolor="white",linewidth=.5)
        offset = (-21,-15) if idx==216 and ax is a else ((-27,8) if idx==216 or row[x]>hi-.95 else (5,6))
        ax.annotate(str(idx),(row[x],row[y]),xytext=offset,
                    textcoords="offset points",fontsize=10,color=red,weight="bold")
    ax.legend(loc="upper left",frameon=False,fontsize=10)
save(fig,"test.png")
