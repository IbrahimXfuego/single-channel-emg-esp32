"""Rebuild the two final evaluation figures using aggregate trial counts."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np

root = Path(__file__).resolve().parent / "results"
data = json.loads((root / "summary.json").read_text())
plt.rcParams.update({"font.size":8.5,"pdf.fonttype":42,"text.color":"#142d42",
                     "axes.labelcolor":"#142d42","xtick.color":"#142d42","ytick.color":"#142d42"})

def save(fig,name):
    for ext in ["pdf","png"]:
        fig.savefig(root/f"{name}.{ext}",dpi=235,bbox_inches="tight",pad_inches=.06)
    plt.close(fig)

fig,ax=plt.subplots(figsize=(3.45,2.05))
models=["V3 logistic","V3-only vote","BioPatRec head","V3 + BioPatRec vote"]
counts=data["recent_training"]["centered"]
ys=np.arange(4)[::-1]
for y,row in zip(ys,counts.values()):
    ax.plot([2*row["older"],2*row["recent"]],[y,y],lw=1.5,color="#bccbd3",zorder=1)
for i,(key,color,marker) in enumerate([("older","#205083","o"),("recent","#ab470b","D")]):
    vals=[100*row[key]/data["trials_per_period"] for row in counts.values()]
    ax.scatter(vals,ys,c=color,s=23,marker=marker,label=key.capitalize(),zorder=3)
    for x,y in zip(vals,ys):
        ax.annotate(f"{x:.0f}",(x,y),xytext=((6 if i else -6),0),textcoords="offset points",
                    va="center",ha="left" if i else "right",weight="bold",color=color,fontsize=8)
ax.set(yticks=ys,yticklabels=models,xticks=range(70,101,10),xlim=(69,101),ylim=(-.45,3.45),
       xlabel="Centered accuracy (%)")
ax.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=2,frameon=False,handletextpad=.15)
ax.grid(axis="x",lw=.6,color="#dce5eb")
ax.set_axisbelow(True)
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
save(fig,"period_comparison")

fig,ax=plt.subplots(figsize=(3.35,2.5))
cm=np.array(data["recent_confusion"])
colors=ListedColormap(["#f1f5f8","#ffce97","#517ba2","#123e64"])
ax.imshow(cm,cmap=colors,norm=BoundaryNorm([-.5,.5,4.5,8.5,10.5],4))
labels=["Rest","Open","Close","Point","Thumbs-up"]
ax.set(xticks=range(5),yticks=range(5),yticklabels=labels,xlabel="Predicted gesture",ylabel="Cued gesture")
ax.set_xticklabels(labels,rotation=32,ha="right",rotation_mode="anchor")
for (y,x),v in np.ndenumerate(cm):
    ax.text(x,y,str(v),ha="center",va="center",fontsize=10,weight="bold" if v else "normal",
            color="white" if v>4 else "#733004" if v else "#677d8e")
for s in ax.spines.values(): s.set_visible(False)
ax.set_xticks(np.arange(-.5,5),minor=True)
ax.set_yticks(np.arange(-.5,5),minor=True)
ax.grid(which="minor",color="white",linewidth=1.5)
ax.tick_params(which="both",length=0)
save(fig,"final_confusion")
