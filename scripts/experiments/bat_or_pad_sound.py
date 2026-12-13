"""Bat or pad? AudioSet features of the sound at contact -> logistic regression on training matches."""
# Experiment, not part of the pipeline: results in docs/DEVLOG.md (13 Dec, 18:25).
import os
import csv,numpy as np,torch
from pathlib import Path
from transformers import ASTModel,ASTFeatureExtractor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold,cross_val_predict
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
C=Path(os.environ.get("EDGEFLEET_ROOT", "/scratch/rahulsingal/edgefleet"))/"cues"; R=[r for r in csv.DictReader(open(C/"labels_r8.csv")) if r["split"]!="test" and r["label"] in("normal","leg_bye") and (C/"snd"/f"{r['match_id']}_{int(r['delivery_id']):04d}.npz").exists()]
torch.set_num_threads(8); N="MIT/ast-finetuned-audioset-10-10-0.4593"; fe=ASTFeatureExtractor.from_pretrained(N,max_length=128); m=ASTModel.from_pretrained(N,max_length=128,ignore_mismatched_sizes=True).eval()
src=ASTModel.from_pretrained(N).embeddings.position_embeddings.data  # (1, 2+12*101, d): keep the first time columns
f,t=m.config.num_mel_bins,128; nt=(t-16)//10+1; g=src[:,2:].reshape(1,12,101,-1)[:,:,:nt]; m.embeddings.position_embeddings.data=torch.cat([src[:,:2],g.reshape(1,12*nt,-1)],1)
X=[]; raw=[]
for i in range(0,len(R),16):
    z=[np.load(C/"snd"/f"{r['match_id']}_{int(r['delivery_id']):04d}.npz") for r in R[i:i+16]]; s=[a["s"] for a in z]; raw+=[[float(a["k"]),float(a["t"]),float(np.abs(a["s"]).max())] for a in z]
    with torch.no_grad(): X.append(m(**fe(s,sampling_rate=16000,return_tensors="pt")).pooler_output.numpy())
    if i%320==0: print(i,len(R),flush=True)
X=np.concatenate(X); raw=np.array(raw); y=np.array([r["label"]=="leg_bye" for r in R]); sp=np.array([r["split"] for r in R]); g=np.array([r["match_id"] for r in R]); T=sp=="train"; V=sp=="val"
for c in (.001,.01,.1):
    M=make_pipeline(StandardScaler(),LogisticRegression(C=c,class_weight="balanced",max_iter=2000)); o=cross_val_predict(M,X[T],y[T],groups=g[T],cv=GroupKFold(5),method="predict_proba")[:,1]; M.fit(X[T],y[T]); p=M.predict_proba(X[V])[:,1]
    print(f"C={c} other training matches AUC {auc(y[T],o):.3f} AP {ap(y[T],o):.3f} (chance {y[T].mean():.3f}) | val AUC {auc(y[V],p):.3f} AP {ap(y[V],p):.3f} (chance {y[V].mean():.3f})",flush=True)
    csv.writer(open(C/f"snd_scores_{c}.csv","w")).writerows([["match_id","delivery_id","p"]]+[[R[i]["match_id"],R[i]["delivery_id"],q] for i,q in zip(np.flatnonzero(V),p)])
