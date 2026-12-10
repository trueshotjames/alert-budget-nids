import os; HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R=os.path.join(HERE,"data")+"/"; OUT=os.path.join(HERE,"out")+"/"
BLUE,ORANGE,TEAL,NAVY,INK="#2a78d6","#eb6834","#0f9d6b","#12308F","#0b0b0b"
plt.rcParams.update({"font.family":"Carlito","font.size":11,"font.weight":"bold","axes.labelweight":"bold","axes.titleweight":"bold",
 "axes.titlesize":13.5,"axes.titlecolor":NAVY,"axes.titlelocation":"left","axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,"axes.edgecolor":"#333",
 "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.3,"axes.axisbelow":True,"legend.frameon":False,"axes.unicode_minus":False})
PAIRS=[("CSE","ToN"),("CSE","UNSW"),("ToN","CSE"),("ToN","UNSW"),("UNSW","CSE"),("UNSW","ToN")]
lab=[f"{a}→{b}" for a,b in PAIRS]
d=pd.read_csv(R+"ab1_ab2_point_estimates_by_cell.csv"); d=d[d.source!=d.target].set_index(["source","target"])
def sel(m,b): return d[(d.model==m)&(d.budget==b)].loc[PAIRS]
# fig 1: ranking vs drift
fig,axs=plt.subplots(1,2,figsize=(10.5,4.2),sharey=True)
for ax,m,t in zip(axs,("rf","if"),("a  Random Forest","b  Isolation Forest")):
    q=sel(m,.01); rl,td=q.ranking_loss.values,q.threshold_drift.values; x=np.arange(6)
    ax.bar(x,rl,.62,color=BLUE); ax.bar(x,td,.62,bottom=np.where(td>=0,rl,0),color=ORANGE)
    ax.plot(x,q.rise.values,"_",color=INK,ms=26,mew=3.5); ax.axhline(0,color="#333",lw=1)
    ax.set_xticks(x,lab,rotation=25,ha="right"); ax.set_title(t,color=INK); ax.grid(axis="x",visible=False)
axs[0].set_ylabel("rise in miss rate vs. home\n(1.0 = 100 points)")
from matplotlib.patches import Patch; from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([],[],color=INK,marker="_",ms=18,mew=3.5,ls="",label="total rise in miss rate"),Patch(color=BLUE,label="ranking loss (fix: retrain)"),Patch(color=ORANGE,label="threshold drift (fix: re-tune)")],
 loc="lower center",ncol=3,fontsize=11.5,labelcolor=INK,bbox_to_anchor=(.5,-.04))
fig.tight_layout(rect=(0,.07,1,1)); fig.savefig(OUT+"p1_ranking_vs_drift.png",dpi=250,bbox_inches="tight",facecolor="white"); plt.close(fig)
# fig 2: budget use
fig,ax=plt.subplots(figsize=(8.6,4.6)); x=np.arange(6); w=.2
for k,(m,b,c,h) in enumerate([("rf",.01,BLUE,None),("rf",.001,BLUE,"///"),("if",.01,ORANGE,None),("if",.001,ORANGE,"///")]):
    v=np.maximum(sel(m,b).fpr_over_budget.values,1e-2)
    ax.bar(x+(k-1.5)*w,v,w,color="white" if h else c,edgecolor=c,hatch=h,lw=1.6,label=f"{m.upper()}, b = {b*100:g}%")
ax.set_yscale("log"); ax.axhline(1,color=INK,lw=1.6,ls="--"); ax.set_xticks(x,lab,rotation=25,ha="right"); ax.grid(axis="x",visible=False)
ax.set_ylabel("budget use (log scale)\n1 = exactly on budget"); ax.set_ylim(.01,1000)
ax.text(-.45,1.25,"on budget",ha="left",color=INK,fontsize=10.5)
ax.legend(ncol=2,fontsize=11.5,labelcolor=INK,loc="upper right",bbox_to_anchor=(1,1.22))
fig.text(.99,-.1,"Bars at the floor (0.01) = silent detector (no alerts). Mean of five seeds.",ha="right",fontsize=10,color="#333",style="italic")
fig.savefig(OUT+"p1_ab2_budget_use.png",dpi=250,bbox_inches="tight",facecolor="white"); plt.close(fig)
# fig 3: few shot
FS=pd.read_csv(R+"p4_fewshot_retraining.csv"); FSM=FS.groupby(["variant","k"])[["miss","miss_oracle"]].mean().reset_index()
fig,ax=plt.subplots(figsize=(7.2,4.6)); xs=[0,1,2,3]; kl=["0","300","3,000","30,000"]
for v,ls,nm in (("plain","-","plain"),("upweighted","--","up-weighted")):
    z=FSM[(FSM.variant==v)|((FSM.k==0)&(FSM.variant=="plain"))].sort_values("k")
    ax.plot(xs,z.miss.values,ls,marker="o",ms=8,lw=2.6,color=BLUE,label=f"{nm}: miss rate")
    ax.plot(xs,z.miss_oracle.values,ls,marker="s",ms=7,lw=2.6,color=TEAL,label=f"{nm}: oracle miss rate")
ax.set_xticks(xs,kl); ax.set_xlabel("labelled target flows added, k"); ax.set_ylabel("miss rate (mean of 6 cross cells)"); ax.set_ylim(0,1.05); ax.grid(axis="x",visible=False)
ax.legend(fontsize=11,labelcolor=INK,loc="upper right")
fig.savefig(OUT+"p4_fewshot_retraining.png",dpi=250,bbox_inches="tight",facecolor="white"); plt.close(fig)
