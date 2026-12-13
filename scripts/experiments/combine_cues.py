"""All pairs of main and second-look models, with and without knee tap or sound, chosen leave-one-match-out on val."""
# Experiment, not part of the pipeline: results in docs/DEVLOG.md (13 Dec, 18:25).
import os
import sys,csv,itertools,numpy as np; sys.path[:0]=["src","scripts"]
from pathlib import Path
from sklearn.metrics import average_precision_score as ap
from cricketcv import OUTCOMES
from select_legbye import load,f1s,LB
from select_system import fuse
R=Path(os.environ.get("EDGEFLEET_ROOT", "/scratch/rahulsingal/edgefleet"))/"runs"; C=R.parent/"cues"
Y={(r["match_id"],r["delivery_id"]):OUTCOMES.index(r["label"]) for r in csv.DictReader(open(R.parent/"data/labels/windows_all.csv")) if r["split"]=="val" and r["label"] in OUTCOMES and r["label_source"]!="unlabelled"}
V={k.name:[load(p) for p in sorted(k.glob("seed*/pred_val.csv"))] for k in sorted((R/"video").iterdir()) if k.name in("main","r2x","r3x","r3s","r4x","r7","r8")}; V={k:v for k,v in V.items() if v}; G=[load(p) for p in sorted((R/"pose/main").glob("seed*/pred_val.csv"))]
K=[k for k in Y if all(k in p for v in [*V.values(),G] for p in v)]; y=np.array([Y[k] for k in K]); g=np.array([k[0] for k in K]); A={r:np.array([[p[k] for k in K] for p in v]).mean(0) for r,v in V.items()}; g0=np.array([[p[k] for k in K] for p in G]).mean(0)
def ext(f,c):
    if not f.exists(): return None
    D={(r["match_id"],str(int(r["delivery_id"]))):float(r[c]) for r in csv.DictReader(open(f))}; return np.array([D.get((k[0],str(int(k[1]))),0) for k in K])
tap=ext(C/"tap_scores.csv","tap_top3"); snd=ext(C/"snd_scores_0.01.csv","p")
print(len(y),"val",(y==LB).sum(),"leg byes; seeds",{k:len(v) for k,v in V.items()}); print("AP of leg-bye score",{r:round(ap(y==LB,a[:,LB]),3) for r,a in A.items()},"tap",None if tap is None else round(ap(y==LB,tap),3),"sound",None if snd is None else round(ap(y==LB,snd),3))
X={"none":np.zeros(len(y))}; 
if tap is not None: X["tap"]=tap
if snd is not None: X["snd"]=snd
TH=np.r_[.1:.8:.05,1]; W=(0,.25,.35,.5,.7,1); U=(.3,.5,.7,.9); out=[]
L={r:a[:,LB] for r,a in A.items() if r!="main"}; L.update({f"{a}+{b}":(L[a]+L[b])/2 for a,b in itertools.combinations(list(L),2)})
Mn={r:a for r,a in A.items() if r!="r8"}; Mn.update({f"{a}+{b}":(A[a]+A[b])/2 for a,b in itertools.combinations(list(Mn),2)})
M=np.unique(g); gi=np.searchsorted(M,g); Yh=np.eye(5)[y]; Gh=np.eye(len(M))[gi]; tot=np.einsum("nk,ng->gk",Yh,Gh)
def run(a):
    m,l,x=a; Cf=[(w,t,u) for w in W for t in TH for u in (U if x!="none" else (0,))]; Pm={w:fuse(Mn[m],g0,w).argmax(1) for w in W}; Sx={u:1-(1-L[l])*(1-u*X[x]) for u in {c[2] for c in Cf}}
    Q=np.array([np.where((Pm[w]==0)&(Sx[u]>t),LB,Pm[w]) for w,t,u in Cf]); H=np.zeros((len(M),len(Cf)))
    tp=np.zeros((len(Cf),len(M),5)); pr=np.zeros_like(tp)
    for k in range(5): e=(Q==k).astype(np.float32); pr[...,k]=e@Gh; tp[...,k]=(e*(y==k))@Gh
    for i in range(len(M)):
        a1=tp.sum(1)-tp[:,i]; b1=pr.sum(1)-pr[:,i]; c1=tot.sum(0)-tot[i]; H[i]=(2*a1/np.maximum(b1+c1,1)).mean(1)
    z=np.zeros(len(y),int); acc=[]
    for i in range(len(M)): b=max(range(len(Cf)),key=lambda q:(round(H[i,q],6),Cf[q][1])); z[gi==i]=Q[b][gi==i]
    f=f1s(y,z); full=(2*tp.sum(1)/np.maximum(pr.sum(1)+tot.sum(0),1)).mean(1); b=max(range(len(Cf)),key=lambda q:(round(full[q],6),Cf[q][1]))
    return (f.mean(),f"{m} | look {l} | {x}",f.round(2),f"LB {((z==LB)&(y==LB)).sum()}/{(z==LB).sum()}",Cf[b])
from multiprocessing import get_context
with get_context("fork").Pool(8) as p: out=p.map(run,list(itertools.product(Mn,L,X)),chunksize=4)
for o in sorted(out,key=lambda o:-o[0])[:30]: print("%.4f"%o[0],*o[1:])
for x in X: print("best with",x,max((o for o in out if o[1].endswith(x)),key=lambda o:o[0])[:2])

for k in ("main","r4x","r7","main+r7","main+r4x"):
    v=[o for o in out if o[1].split(" | ")[0]==k and "+" not in o[1].split("look ")[1]]
    for o in sorted(v,key=lambda o:-o[0])[:4]: print("simple %.4f"%o[0],*o[1:])
