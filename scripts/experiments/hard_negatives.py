"""Training list for round r7: the normals a finished model finds most like a leg bye. Usage: hard_negatives.py MODEL_DIR OUT_CSV"""
# Made the training list of the shipped leg-bye second look (data/labels/windows_r7.csv). Notes: docs/DEVLOG.md, 13 Dec 18:25 and 21:21.
import os
import csv,sys,json,random,numpy as np,torch,cv2,collections
from pathlib import Path
from torch.utils.data import DataLoader,Dataset
from transformers import VideoMAEForVideoClassification as V
from cricketcv.activity.video_model import to_tensor
T=Path(os.environ.get("EDGEFLEET_ROOT", "/scratch/rahulsingal/edgefleet"))/"r4pk"; M=Path(sys.argv[1]); BAD={(x["match_id"],int(x["delivery_id"])) for x in csv.DictReader(open("data/labels/leg_bye_signals_train.csv")) if x["leg_bye"]!="yes"}; R=[r for r in csv.DictReader(open(T/"labels/windows_r4x.csv")) if not (r["split"]=="train" and r["label"]=="leg_bye" and (r["match_id"],int(r["delivery_id"])) in BAD)]; f=lambda r:T/"packed"/f"{r['match_id']}_{int(r['delivery_id']):04d}_m0.jpg"
N=[r for r in R if r["split"]=="train" and r["label"]=="normal" and f(r).exists()]
class S(Dataset):
    def __len__(s): return len(N)
    def __getitem__(s,i): return to_tensor(cv2.imread(str(f(N[i])))[:,:,::-1].reshape(-1,224,224,3).copy())
m=V.from_pretrained(M).cuda().eval().half(); k=json.loads((M/"meta.json").read_text())["labels"].index("leg_bye"); P=[]
for x in DataLoader(S(),24,num_workers=5):
    with torch.no_grad(): P+=torch.softmax(m(pixel_values=x.cuda().half()).logits.float(),-1)[:,k].tolist()
o=np.argsort(-np.array(P)); print("hardest",np.sort(P)[::-1][:10].round(2),"500th",sorted(P)[-500]); random.seed(0)
keep=[N[i] for i in o[:500]]+random.sample([N[i] for i in o[500:]],350); cap={"wide":200,"boundary_four":300,"boundary_six":150,"leg_bye":999}; D=collections.defaultdict(list)
for r in R:
    if r["split"]=="train" and r["label"] in cap: D[r["label"]].append(r)
for l,v in D.items(): random.shuffle(v); keep+=v[:cap[l]]
keep+=[r for r in R if r["split"]!="train"]; w=csv.DictWriter(open(sys.argv[2],"w",newline=""),list(R[0])); w.writeheader(); w.writerows(keep); print(len(keep),collections.Counter((r["split"],r["label"]) for r in keep))
