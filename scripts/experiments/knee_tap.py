"""Knee-tap score for every person, trained on marked signal times of training leg byes."""
# Experiment, not part of the pipeline: results in docs/DEVLOG.md (13 Dec, 18:25).
import csv,os,sys,numpy as np
from pathlib import Path
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
R=Path(os.environ.get("EDGEFLEET_ROOT", "/scratch/rahulsingal/edgefleet")); D=R/"cues/pose"
W=list(csv.DictReader(open(R/"cues/windows.csv"))); taps={(r["match_id"],int(r["delivery_id"])):r for r in csv.DictReader(open("data/labels/leg_bye_signals_train.csv"))}
L=[(5,7),(6,8),(11,13),(12,14),(13,15),(14,16)]
def feat(z):
    k,b=z["kp"],z["box"]; H=(b[:,3]-b[:,1]).clip(1); W_=(b[:,2]-b[:,0]).clip(1); x,y,c=k[...,0],k[...,1],k[...,2]
    X=(x-((b[:,0]+b[:,2])/2)[:,None])/H[:,None]; Y=(y-b[:,1:2])/H[:,None]; F=[X,Y,c]
    e=[]
    for w in (9,10):
        for n in (13,14,11,12,5,6): e.append(np.hypot(x[:,w]-x[:,n],y[:,w]-y[:,n])/H)
    e+=[(y[:,13]-y[:,14])/H,(y[:,13]-y[:,11])/H,(y[:,14]-y[:,12])/H,(y[:,15]-y[:,16])/H,(y[:,9]-y[:,11])/H,(y[:,10]-y[:,12])/H]
    for a,m,d in ((11,13,15),(12,14,16),(5,7,9),(6,8,10)):
        u=np.stack([x[:,a]-x[:,m],y[:,a]-y[:,m]],1); v=np.stack([x[:,d]-x[:,m],y[:,d]-y[:,m]],1); e.append((u*v).sum(1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)+1e-3))
    e+=[H/720,W_/H,(b[:,0]+b[:,2])/2560,b[:,3]/720,b[:,4]]
    G=np.concatenate([*F,np.stack(e,1)],1); G[~np.isfinite(G)]=0; return G.astype(np.float32),H/720
def ctx(z,G):  # same person is not tracked: add the nearest person one frame before/after
    f,b=z["frame"],z["box"]; c=np.stack([(b[:,0]+b[:,2])/2,(b[:,1]+b[:,3])/2,b[:,3]-b[:,1]],1); out=[G]
    for s in (-1,1):
        Q=np.zeros_like(G)
        for i in range(len(f)):
            j=np.flatnonzero(f==f[i]+s)
            if len(j):
                d=np.abs(c[j]-c[i]).sum(1); m=d.argmin()
                if d[m]<1.0*c[i,2]: Q[i]=G[j[m]]-G[i]
        out.append(Q)
    return np.concatenate(out,1)
rng=np.random.default_rng(0); XT,YT,WG,EV=[],[],[],{}; miss=0; npos=0
for r in W:
    k=(r["match_id"],int(r["delivery_id"])); p=D/f"{k[0]}_{k[1]:04d}.npz"
    if not p.exists(): miss+=1; continue
    z={a:v for a,v in np.load(p).items()}
    if not len(z["frame"]): continue
    G,h=feat(z); t=z["frame"]/3; ok=(h>.15); 
    if r["split"]!="train":
        if r["split"]=="val" or "--test" in sys.argv: EV[k]=(r["label"],r["split"],ctx(z,G)[ok],t[ok],h[ok])
        continue
    tp=taps.get(k); y=np.zeros(len(t)); use=ok.copy()
    if r["label"]=="leg_bye":
        if not tp or tp["leg_bye"]!="yes" or not tp["tap_s"]: continue
        s=float(r["start_s"]); a=float(tp["tap_s"])-s; e=(float(tp["tap_end_s"]) if tp["tap_end_s"] else float(tp["tap_s"]))-s
        near=(t>=a-0.5)&(t<=e+1.0); big=np.array([h[i]>=0.75*h[z["frame"]==z["frame"][i]].max() for i in range(len(t))])
        lo=np.minimum(z["kp"][:,13,1],z["kp"][:,14,1]); hk=np.minimum(*[np.hypot(z["kp"][:,w,0]-z["kp"][:,n,0],z["kp"][:,w,1]-z["kp"][:,n,1]) for w,n in ((9,13),(10,14))]); hk=np.minimum(hk,np.minimum(*[np.hypot(z["kp"][:,w,0]-z["kp"][:,n,0],z["kp"][:,w,1]-z["kp"][:,n,1]) for w,n in ((9,14),(10,13))]))/(z["box"][:,3]-z["box"][:,1])
        y=(near&ok&big&(hk<.22)).astype(float); use=ok&((t<a-2)|(t>e+3)|(y>0)); npos+=y.any()
    i=np.flatnonzero(use); 
    if not y.any() and len(i)>25: i=rng.choice(i,25,False)
    XT.append(ctx(z,G)[i]); YT.append(y[i]); WG+= [k[0]]*len(i)
X,y=np.concatenate(XT),np.concatenate(YT); print("missing",miss,"train people-frames",len(y),"tap frames",int(y.sum()),"balls with a usable tap",npos,flush=True)
def fit(X,y): return [ExtraTreesClassifier(300,min_samples_leaf=3,max_features="sqrt",class_weight="balanced_subsample",n_jobs=8,random_state=s).fit(X,y) for s in (0,)]
from sklearn.model_selection import GroupKFold
g=np.array(WG); oof=np.zeros(len(y))
for tr,te in GroupKFold(5).split(X,y,g): oof[te]=np.mean([m.predict_proba(X[te])[:,1] for m in fit(X[tr],y[tr])],0)
print("people-frame, other training matches: AP %.3f AUC %.3f"%(ap(y,oof),auc(y,oof)),flush=True)
M=fit(X,y); import joblib; joblib.dump(M,R/"cues/tap_model.joblib",compress=3)
out=[]
for k,(lab,sp,Q,t,h) in EV.items():
    if len(Q): p=np.mean([m.predict_proba(Q)[:,1] for m in M],0); s=np.sort(p)[::-1]; out.append((*k,lab,sp,s[0],s[:3].mean(),t[p.argmax()]))
    else: out.append((*k,lab,sp,0,0,0))
csv.writer(open(R/"cues/tap_scores.csv","w")).writerows([["match_id","delivery_id","label","split","tap_max","tap_top3","t"]]+out)
v=[o for o in out if o[3]=="val"]; Y=np.array([o[2]=="leg_bye" for o in v]); print("val balls",len(v),"leg byes",Y.sum())
if Y.any():
    for j,n in ((4,"max"),(5,"top3")): s=np.array([o[j] for o in v]); print(n,"AP %.3f AUC %.3f"%(ap(Y,s),auc(Y,s)))
    for o in sorted(v,key=lambda o:-o[5])[:25]: print(o[0],o[1],o[2],"%.2f %.2f %.1fs"%o[4:])
    print("leg byes:",[round(float(o[5]),2) for o in v if o[2]=="leg_bye"])
