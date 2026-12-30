"""Generate the manuscript's three vector graphics from the checked CSVs."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures'
DARK, GREY, RULE = '#192e40', '#46596a', '#dce3e8'
BLUE, RED = '#13679b', '#ad470d'
mpl.rcParams.update({'font.size': 8.5, 'font.family':'DejaVu Sans',
                     'axes.labelcolor':DARK, 'text.color':DARK, 'axes.edgecolor':RULE,
                     'xtick.color':GREY, 'ytick.color':GREY, 'pdf.fonttype':42, 'svg.hashsalt':'group07', 'svg.fonttype':'none',
                     'axes.spines.top':False, 'axes.spines.left':False,
                     'axes.spines.right':False, 'xtick.major.size':0,
                     'ytick.major.size':0, 'legend.frameon':False, 'axes.linewidth':.65})
WIDTH = 5.15


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f'{name}.pdf', metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(OUT / f'{name}.svg', metadata={'Date':None})
    plt.close(fig)


def effects(b):
    part = b[(b.k == 50) & (b.split == 'scaffold')]
    means = part.groupby(['model', 'split_seed'])[['ap','hits','cores']].mean()
    dif = means.loc['gnn'] - means.loc['rf']
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.88))
    fig.subplots_adjust(left=.116, right=.99, top=.79, bottom=.24, wspace=.14)
    config = [('A   AP', 'ap', (-.115,.247), [-.10,0,.10,.20]),
              ('B   Hits', 'hits', (-10,14), [-8,0,8]),
              ('C   Scaffolds', 'cores', (-10,14), [-8,0,8])]
    for i,(ax,(title, col, lim, ticks)) in enumerate(zip(axes, config)):
        ax.set_title(title, color=DARK, fontsize=9, weight='bold', loc='left', pad=8)
        ax.axvspan(lim[0],0,fc='#fcf5ef')
        ax.axvspan(0,lim[1],fc='#f1f7fa')
        ax.axvline(0, color='#8194a1',lw=.8)
        ax.axhline(.55,color='#a9b9c1',lw=.7)
        ax.set(xlim=lim, ylim=(-.47,3.55), xticks=ticks, yticks=[3,2,1,0])
        ax.set_yticklabels(['7','21','84','Mean'] if not i else [])
        ax.tick_params(axis='x',labelsize=7.4,pad=4)
        ax.set_xticklabels([f'{v:g}'.replace('-','−') for v in ticks])
        for j,val in enumerate([*dif[col], dif[col].mean()]):
            y = 3-j
            c = BLUE if val>=0 else RED
            ax.plot([0,val],[y,y],color=c,lw=1.6,solid_capstyle='butt')
            ax.scatter(val,y,color=c,s=20 if j<3 else 26,marker='o' if j<3 else 'D',zorder=4)
            valstr = (f'{val:+.4f}' if i==0 else f'{val:+.2f}').replace('-', '−')
            # Place labels inside the plotting area, clear of their markers.
            if val<0:
                xpos,ha = (lim[1]*.065,'left')
            else:
                xpos,ha = (val+(lim[1]-lim[0])*.046,'left')
            ax.text(xpos,y,valstr,va='center',ha=ha,color=c,fontsize=7.65,
                    weight='bold' if j==3 else 'normal')
    fig.text(.012,.85,'Split',color=DARK,fontsize=8.2,weight='bold')
    fig.text(.50,.013,'D-MPNN minus random forest',ha='center',color=GREY,fontsize=8.1)
    save(fig, 'contrasts')


def occupancy():
    slots = pd.read_csv(ROOT/'tables'/'slots.csv').query('split_seed==21')
    rf = slots.query("model=='rf'")
    groups = rf.key_min_test_id.value_counts().nlargest(3)
    assert list(groups)==[61,36,21]
    shade = ['#63a9c7','#e9a149','#9a86be','#e4e9ed']
    palette = dict(zip(groups.index, shade))
    fig,ax = plt.subplots(figsize=(WIDTH, 1.98))
    fig.subplots_adjust(left=.196,right=.922,top=.83,bottom=.28)
    for j,((model,seed),rows) in enumerate(slots.groupby(['model','fit_seed'])):
        y = 5-j+(.5 if j<3 else 0)
        for row in rows.itertuples():
            ax.add_patch(Rectangle((row.rank-.47,y-.39),.94,.78,ec='none',
                                    fc=palette.get(row.key_min_test_id,shade[-1])))
        pos = rows.loc[rows.y==1,'rank']
        ax.scatter(pos,[y]*len(pos),s=11,c='#0d2131',edgecolors='white',
                   linewidths=.38,zorder=4)
        ax.text(51.6,y,str(len(pos)),va='center',ha='left',weight='bold',fontsize=8)
        ax.text(-.8,y,str(seed),va='center',ha='right',fontsize=7.8,color=GREY)
        if j in [1,4]:
            ax.text(-5.4,y,'D-MPNN' if j==1 else 'RF',ha='right',va='center',
                    weight='bold',fontsize=7.9)
    ax.set(xlim=(.4,50.6),ylim=(-.6,6.05),xticks=[1,10,20,30,40,50],yticks=[])
    ax.tick_params(axis='x',pad=3,labelsize=8)
    ax.set_title('Rank within each list',loc='left',weight='bold',fontsize=8.8,pad=5)
    ax.text(51.4,6.43,'Hits',weight='bold',fontsize=8.2)
    ax.text(-.8,6.43,'Fit',ha='right',weight='bold',fontsize=8.2)
    items = [Patch(fc=c,label=title) for c,title in zip(shade, ['Core A','Core B','Core C','Others'])]
    items.append(Line2D([],[],linestyle='',marker='o',color=DARK,ms=4,label='Positive'))
    fig.legend(handles=items,ncol=5,loc='lower center',bbox_to_anchor=(.5,.006),
               columnspacing=1.05,handletextpad=.45,handlelength=1.12,fontsize=8)
    save(fig,'occupancy')


def coverage(b):
    x = b[b.k==50].groupby(['split','model','split_seed'])[['cores','expected_cores']].mean()
    fig,axes = plt.subplots(1,2,figsize=(WIDTH,2.30))
    fig.subplots_adjust(left=.215,right=.98,top=.818,bottom=.25,wspace=.16)
    for j,(ax,s) in enumerate(zip(axes,['random','scaffold'])):
        ax.set_title(('A   Random holdout','B   Scaffold holdout')[j],fontsize=8.9,
                     weight='bold',loc='left',pad=8)
        ax.set(xlim=(4,28),ylim=(-.55,5.9),yticks=[],xticks=[5,10,15,20,25])
        ax.tick_params(axis='x',labelsize=8,pad=3)
        ax.xaxis.grid(color=RULE,linewidth=.6)
        ax.axhline(2.68,c=RULE,lw=.8)
        for i,((m,seed),r) in enumerate(x.loc[s].iterrows()):
            y=5-i+(.35 if i<3 else 0)
            a,b0 = r.cores,r.expected_cores
            col = BLUE if m=='gnn' else RED
            ax.plot([a,b0],[y,y],color=col,lw=1.5,zorder=3)
            ax.scatter(b0,y,marker='o',s=29,facecolor='white',edgecolor=col,lw=1.05,zorder=4)
            ax.scatter(a,y,marker='o',s=13,color=col,zorder=5)
            if j==0:
                ax.text(2.7,y,str(seed),va='center',ha='right',color=GREY,fontsize=8)
                if i in (1,4):
                    ax.text(-1.7,y,'D-MPNN' if m=='gnn' else 'RF',fontsize=8,
                            va='center',ha='right',color=col,weight='bold')
    fig.text(.158,.87,'Split',ha='center',color=DARK,weight='bold',fontsize=8)
    fig.text(.59,.119,'Distinct scaffolds among hits',ha='center',fontsize=8.3)
    items=[Line2D([],[],ls='',marker='o',ms=4.7,mec=DARK,mfc=c,label=t)
           for c,t in [(DARK,'Observed'),('white','Expected at the same hit count')]]
    fig.legend(handles=items,ncol=2,loc='lower center',bbox_to_anchor=(.5,-.022),
               handlelength=1,handletextpad=.35,fontsize=8)
    save(fig,'coverage')


if __name__ == '__main__':
    budget = pd.read_csv(ROOT / 'tables' / 'budgets.csv')
    effects(budget)
    occupancy()
    coverage(budget)
