"""Poses of all people, 3 per second, from the ball until 22 s later. Usage: cue_pose.py SHARD N_SHARDS"""
# Experiment, not part of the pipeline: results in docs/DEVLOG.md (13 Dec, 18:25).
import sys,csv,json,os,subprocess,time,numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from ultralytics import YOLO
R=Path(os.environ.get("EDGEFLEET_ROOT", "/scratch/rahulsingal/edgefleet")); D=R/"data"; O=R/"cues/pose"; O.mkdir(parents=True,exist_ok=True); i,n=int(sys.argv[1]),int(sys.argv[2])
rows=[r for r in csv.DictReader(open(R/"cues/windows.csv"))]; pr={"val":0,"train":1,"test":2}
rows.sort(key=lambda r:(pr[r["split"]],r["label"]!="leg_bye" and r["split"]=="train",r["match_id"],int(r["start_frame"]))); rows=rows[i::n]
SEG={m:json.loads((D/"seg"/f"{m}.json").read_text()) for m in {r["match_id"] for r in rows}}
P=lambda r:O/f"{r['match_id']}_{int(r['delivery_id']):04d}.npz"
def dec(r):
    if P(r).exists(): return None
    j=SEG[r["match_id"]]; s=int(r["start_frame"]); nx=min([w["start"] for w in j["windows"] if w["start"]>s+j["fps"]],default=10**9); e=max(int(r["end_frame"]),min(int(s+22*j["fps"]),nx))
    p=subprocess.run(["ffmpeg","-v","error","-threads","2","-ss",f"{s/j['fps']:.3f}","-t",f"{(e-s)/j['fps']:.3f}","-i",str(D/"raw"/f"{r['match_id']}.mp4"),"-vf","fps=3,scale=1280:720","-an","-f","rawvideo","-pix_fmt","bgr24","-"],capture_output=True)
    f=np.frombuffer(p.stdout,np.uint8); return f[:len(f)//2764800*2764800].reshape(-1,720,1280,3)
m=YOLO(str(R/"weights/pretrained/yolo11m-pose.pt") if (R/"weights/pretrained/yolo11m-pose.pt").exists() else "yolo11m-pose.pt"); t=time.time()
with ThreadPoolExecutor(4) as ex:
    q=[]; it=iter(rows)
    for r in it:
        q.append((r,ex.submit(dec,r)))
        if len(q)<8: continue
        break
    k=0
    while q:
        r,f=q.pop(0); F=f.result(); nr=next(it,None)
        if nr is not None: q.append((nr,ex.submit(dec,nr)))
        k+=1
        if k%50==0: print(i,k,len(rows),int(time.time()-t),flush=True)
        if F is None or not len(F): continue
        fr,bx,kp=[],[],[]
        for b in range(0,len(F),24):
            for j,x in enumerate(m.predict(list(F[b:b+24]),imgsz=960,half=True,verbose=False,conf=0.3,classes=[0])):
                a=x.keypoints.data.cpu().numpy() if x.keypoints is not None else np.zeros((0,17,3)); o=np.argsort(-(x.boxes.xyxy[:,3]-x.boxes.xyxy[:,1]).cpu().numpy())[:12]
                for c in o: fr.append(b+j); bx.append([*x.boxes.xyxy[c].tolist(),float(x.boxes.conf[c])]); kp.append(a[c])
        np.savez_compressed(P(r),n=len(F),frame=np.array(fr,np.int16),box=np.array(bx,np.float32).reshape(-1,5),kp=np.array(kp,np.float32).reshape(-1,17,3))
print("POSE SHARD DONE",i,int(time.time()-t),flush=True)
