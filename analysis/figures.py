"""Render the vector figures directly from the archived data."""
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

root=Path(__file__).resolve().parents[1]
out=root/"results/final"
with gzip.open(out/"drives.jsonl.gz","rt") as f:
    runs={d["run"]:d["frames"] for d in map(json.loads,f)}
def data(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))
def save(fig,name):
    fig.savefig(root/"report/figures"/(name+".pdf"),transparent=True)
    plt.close(fig)
ink="#16334a"
sea="#006e70"
rust="#b34124"
blue="#315e91"
slate="#536b7d"
line="#d5e2e4"
matplotlib.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,
    "text.color":ink,"axes.labelcolor":slate,"axes.edgecolor":line,
    "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
    "xtick.color":slate,"ytick.color":slate,"xtick.major.size":0,"ytick.major.size":0,
    "axes.axisbelow":True,"pdf.fonttype":42,"axes.titleweight":"bold","axes.titlepad":8})

# Components and their actual topic names. The side inputs are detailed on page 1.
fig=plt.figure(figsize=(8.1,2.72))
ax=fig.add_axes([0,0,1,1],xlim=(0,100),ylim=(0,36))
ax.axis("off")
def box(x,y,title,sub,dark=False):
    ax.add_patch(Rectangle((x,y),29.8,8.75,fc=ink if dark else "#e8f3f3",ec="none"))
    ax.text(x+14.9,y+5.6,title,fontsize=10.4,weight="bold",ha="center",va="center",color="white" if dark else sea)
    ax.text(x+14.9,y+2.5,sub,fontsize=8.0,ha="center",va="center",color="#e2f5f5" if dark else ink)
def arrow(x,y,u,v):
    ax.annotate("",(u,v),(x,y),arrowprops=dict(arrowstyle="-|>",color=slate,lw=1.1,shrinkA=1,shrinkB=1))
box(.1,27,"Sensor manager","/carla/gnss/fix",True)
box(35,27,"GNSS pass-through","/gnss/fix_used")
box(70,27,"Extended Kalman filter","/localization/pose  +  odom")
box(.1,13.55,"YOLOv8s detector","/perception/detections")
box(35,13.55,"Camera + LiDAR fusion","/perception/fused_objects")
box(70,13.55,"Map tracker","/perception/tracks")
box(70,.1,"A* planner","/planning/path")
box(35,.1,"Behavior tree","/behavior/target_speed")
box(.1,.1,"Vehicle controller","/control/vehicle_cmd",True)
for y in (31.4,17.9):
    arrow(29.9,y,35,y)
    arrow(64.8,y,70,y)
arrow(15,27,15,22.3)
arrow(84.9,27,49.9,22.3)
arrow(85,13.55,85,8.85)
arrow(74,13.55,55,8.85)
arrow(70,4.45,64.8,4.45)
arrow(35,4.45,29.9,4.45)
ax.text(16.7,24.5,"RGB",va="center",color=slate,fontsize=8.2)
save(fig,"flow")

# Speed changes in the two scripted encounters. The two clocks share an event origin.
fig,ax=plt.subplots(1,2,figsize=(8.1,2.17))
fig.subplots_adjust(left=.055,right=.985,top=.81,bottom=.255,wspace=.185)
ev=data("events.csv")
for pane,sc,event,title,limit in zip(ax,["crossing","intersection"],["walker starts to cross","red-light runner released"],
                                   ["Mid-block crossing","Left turn"],[10,17]):
    for i,col in [(1,sea),(2,rust)]:
        name=f"{sc}_{i}"
        t0=float(next(e["sim_s"] for e in ev if e["run"]==name and e["action"]==event))
        f=runs[name]
        pane.plot([r["t"]-t0 for r in f],[r["v"] for r in f],lw=1.9 if i==1 else 1.6,
                  ls="-" if i==1 else "--",color=col,label="Run "+str(i))
    pane.set(xlim=(0,limit),ylim=(-.15,8.2),yticks=[0,2,4,6,8])
    pane.set_title(title,loc="left",fontsize=10.6)
    pane.grid(axis="y",color=line,lw=.8)
    pane.set_xlabel("Seconds after "+("first step" if sc=="crossing" else "runner release"),labelpad=6)
    pane.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True))
ax[1].legend(frameon=False,loc="upper right",fontsize=8.6,borderaxespad=.12)
save(fig,"encounters")

# The two diagnostics deliberately have different denominators.
fig,ax=plt.subplots(1,2,figsize=(8.1,1.93))
fig.subplots_adjust(left=.129,right=.975,top=.78,bottom=.17,wspace=.17)
metrics={r["run"]:r for r in data("runs.csv")}
test={r["run"]:r for r in data("validation.csv")}
for j,a in enumerate(ax):
    for i,(n,color) in enumerate(zip(["rain_baseline","rain_1","rain_2"],[slate,sea,rust])):
        r=metrics[n] if j==0 else test[n]
        num,den=(int(r["tracked"]),int(r["sightings"])) if j==0 else (int(r["boxes_no_fusion"]),int(r["has_boxes"]))
        pct=100*num/den
        a.barh(2-i,pct,height=.44,color=color)
        a.text(pct+2,2-i,f"{pct:.1f}%",va="center",color=color,fontsize=9.4,weight="bold")
    a.set_title(["Sightings with a track","Box frames with empty fusion"][j],loc="left",fontsize=10.4)
    a.set(yticks=[2,1,0],yticklabels=["Baseline","Rain 1","Rain 2"] if j==0 else [""]*3,
          ylim=(-.55,2.55),xlim=(0,100),xticks=[0,25,50,75,100])
    a.grid(axis="x",color=line,lw=.7)
save(fig,"rain")

# Each square below represents one stamped perception or command message.
fig,(top,ax)=plt.subplots(2,1,figsize=(8.1,2.55),sharex=True,gridspec_kw={"height_ratios":[1.1,1]})
fig.subplots_adjust(left=.152,right=.977,bottom=.22,top=.85,hspace=.13)
f=[r for r in runs["crossing_tta3"] if 19.432<=r["t"]<=20.682]
t=np.array([r["t"] for r in f])
top.plot(t,[r["v"] for r in f],color=ink,lw=2,label="Measured speed")
top.step(t,[r["target"] for r in f],where="mid",color=rust,lw=1.55,label="Target")
top.set(ylim=(-.4,8.5),yticks=[0,4,8],ylabel="m/s")
top.grid(axis="y",color=line,lw=.7)
top.legend(loc="lower left",ncol=2,bbox_to_anchor=(-.02,1.01),frameon=False,fontsize=8.6,borderaxespad=0)
for k,r in enumerate(f):
    statuses=[any(b[0]=="pedestrian" for b in r["boxes"]),any(b[0]=="pedestrian" for b in r["fused"]),
              any(b[1]=="pedestrian" for b in r["tracks"]),r["cmd"][1]>.5]
    for i,flag in enumerate(statuses):
        ax.add_patch(Rectangle((t[k]-.022,3-i-.355),.044,.71,fc=(rust if i==3 else sea) if flag else "#e6edef"))
for a in (top,ax):
    a.axvline(20.582,color=rust,ls=":",lw=1.2,zorder=6)
    a.axvspan(19.907,20.257,color="#fceddf",zorder=-2)
top.text(20.582,9.05,"Contact",ha="center",va="bottom",fontsize=8.9,color=rust,weight="bold")
ax.set(yticks=range(4),yticklabels=["Full brake","Track","Fused","Box"],ylim=(-.65,3.6),xlim=(t[0]-.025,t[-1]+.025))
xt=[19.532,19.732,19.932,20.132,20.282,20.432,20.582]
ax.set_xticks(xt,[f"{v:.3f}" for v in xt],fontsize=8.7)
ax.set_xlabel("Simulation time (s)",labelpad=5)
save(fig,"failure")

# Actual locations of the scripted walker relative to the ego car at minimum distance.
fig,ax=plt.subplots(figsize=(8.1,2.46))
fig.subplots_adjust(left=.25,right=.97,bottom=.23,top=.94)
cond=data("boundary.csv")
actors={r["run"]:r for r in data("actors.csv") if r["actor"]=="crossing_ped"}
ax.axvspan(-1.1,1.1,color="#f8e6df")
ax.axvline(0,color=slate,lw=.8)
for i,b in enumerate(cond):
    r=actors[b["run"]]
    y=len(cond)-1-i
    x=float(r["left_m"])
    col=rust if int(b["hits"]) else (sea if b["stop_s"] else blue)
    ax.scatter(x,y,s=44,c=col,marker="X" if int(b["hits"]) else "o",zorder=3)
    dx=.15 if x<=2 else -.15
    ax.text(x+dx,y,f'{x:+.2f} m',ha="left" if dx>0 else "right",va="center",color=col,fontsize=8.7)
ax.set(yticks=range(len(cond)),yticklabels=[r["run"] for r in cond[::-1]],xlim=(-3.3,5.1),
       ylim=(-.55,len(cond)-.45),xlabel="Pedestrian lateral position at closest approach (m, positive left)")
ax.tick_params(axis="y",labelsize=8.7)
ax.grid(axis="y",color=line,linewidth=.65)
save(fig,"position")

# Matched frames on the fixed trajectory, excluding the first collision stamp.
f=[r for r in json.loads((out/"replay.json").read_text()) if r["t"]<20.582]
fig,ax=plt.subplots(figsize=(8.1,1.24))
fig.subplots_adjust(left=.215,right=.997,top=.98,bottom=.3)
for k,r in enumerate(f):
    for j,key in enumerate(["base_match","variant_match"]):
        ax.add_patch(Rectangle((k-.45,1-j-.335),.9,.67,fc=(blue if j==0 else sea) if r[key] else "#e4ecee"))
ax.set(xlim=(-.5,len(f)+2.1),ylim=(-.6,1.6),yticks=[1,0],yticklabels=["Original fusion","Camera fallback"])
for j,key in enumerate(["base_match","variant_match"]):
    ax.text(len(f)+.02,1-j,f"{sum(r[key] for r in f)}/{len(f)}",va="center",color=ink,weight="bold",fontsize=10)
ax.set_xticks([0,4,8,12,16,20],[f'{r["t"]:.3f}' for r in f[::4]],fontsize=9)
save(fig,"replay")
