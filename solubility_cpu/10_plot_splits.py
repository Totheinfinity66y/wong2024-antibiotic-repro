"""图 5。短横线显示均值，误差线为三次运行的样本标准差。"""
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from workdir import workdir, plot_font
root = workdir()
scores=pd.read_csv(root/"runs/split_study/scores.csv")
ink="#18334b"
mpl.rcParams.update({"font.family":plot_font(),"font.size":11,"axes.unicode_minus":False,
    "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
    "axes.edgecolor":"#b4c1cd","text.color":ink,"axes.labelcolor":ink,
    "xtick.color":ink,"ytick.color":ink})
fig,axes=plt.subplots(1,2,figsize=(11,4.7))
fig.subplots_adjust(top=.82,bottom=.19,left=.065,right=.985,wspace=.23)
for ax,metric,title in zip(axes,["RMSE","MAE"],["A   均方根误差（RMSE）","B   平均绝对误差（MAE）"]):
    ax.set_title(title,loc="left",pad=14,weight="bold",fontsize=13)
    ax.grid(axis="y",color="#dce4ec",lw=.8)
    ax.set_axisbelow(True)
    high=0
    for x,(model,method) in enumerate([("DMPNN","random"),("DMPNN","scaffold"),
                                    ("RF","random"),("RF","scaffold")]):
        values=scores[(scores.model==model)&(scores.method==method)].sort_values("seed")[metric]
        assert len(values)==3
        avg=values.mean()
        sd=values.std(ddof=1)
        color="#2066a8" if method=="random" else "#b44b20"
        ax.errorbar(x,avg,yerr=sd,color=ink,lw=1.3,capsize=5,zorder=2)
        ax.plot([x-.16,x+.16],[avg,avg],color=ink,lw=2.2,zorder=3)
        for dx,v,mark in zip([-.19,.11,.24],values,["o","s","^"]):
            ax.scatter(x+dx,v,marker=mark,color=color,s=62,edgecolors="white",linewidth=.9,zorder=4)
        y=max(avg+sd,values.max())+.08
        ax.text(x,y,f"{avg:.3f}",fontsize=11,ha="center",va="bottom",weight="bold",color=color)
        high=max(high,y)
    ax.set(xticks=range(4),xticklabels=["随机","骨架","随机","骨架"],xlim=(-.5,3.5),ylim=(0,high+.18))
    ax.axvline(1.5,color="#d1dae4",lw=1)
    for x,model in [(.5,"D-MPNN"),(2.5,"Morgan + RF")]:
        ax.text(x,-.15,model,ha="center",transform=ax.get_xaxis_transform(),weight="bold")
legend=[Line2D([],[],marker=m,color=ink,ls="",label=f"种子 {s}",markersize=6)
        for s,m in zip([7,21,84],["o","s","^"])]
legend.append(Line2D([],[],color=ink,lw=2,label="均值与样本标准差"))
fig.legend(handles=legend,loc="upper center",ncol=4,frameon=False)
fig.savefig(root/"figures/splits.png",dpi=190,bbox_inches="tight",pad_inches=.18)
