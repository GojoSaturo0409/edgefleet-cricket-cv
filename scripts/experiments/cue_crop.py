"""Batter crops around the sharpest sound of the bowler's-end shot, plus 1 s of that sound."""
# Experiment, not part of the pipeline: results in docs/DEVLOG.md (13 Dec, 18:25).
import sys,csv,json,os,subprocess,time,numpy as np,cv2
from pathlib import Path
from multiprocessing import get_context
R=Path(os.environ.get("EDGEFLEET_ROOT", "/scratch/rahulsingal/edgefleet")); D=R/"data"; O=R/"cues"; (O/"crop").mkdir(parents=True,exist_ok=True); (O/"snd").mkdir(exist_ok=True)
SR=16000
def ff(v,s,d,vf):
    return subprocess.run(["ffmpeg","-v","error","-threads","2","-ss",f"{max(s,0):.3f}","-t",f"{d:.3f}","-i",v,*vf],capture_output=True).stdout
def one(r):
    n=f"{r['match_id']}_{int(r['delivery_id']):04d}"
    if (O/"snd"/f"{n}.npz").exists(): return 0
    try:
        j=FPS[r["match_id"]]; v=str(D/"raw"/f"{r['match_id']}.mp4"); s,f,e=(int(r[k])/j for k in ("start_frame","fpv_end","end_frame")); L=min(max(f-s,1.5),9)
        a=np.frombuffer(ff(v,s,L+1,["-vn","-ac","1","-ar",str(SR),"-f","f32le","-"]),np.float32)
        tc=min(2.5,L/2); strength=0.0
        if len(a)>SR:
            w=np.lib.stride_tricks.sliding_window_view(a,512)[::160]; X=np.abs(np.fft.rfft(w*np.hanning(512),axis=1)); hi=np.log(X[:,64:].sum(1)+1e-3); d=hi[3:]-hi[:-3]; c=np.arange(len(d))*0.01; ok=(c>0.8)&(c<L)
            if ok.any(): k=np.argmax(np.where(ok,d,-9)); tc=float(c[k]+0.03); strength=float(d[k])
        i0=int(max(tc-0.35,0)*SR); sn=np.zeros(SR,np.float32); q=a[i0:i0+SR]; sn[:len(q)]=q
        W,H=1280,720; fr=np.frombuffer(ff(v,s,L,["-vf","fps=12,scale=1280:720","-an","-f","rawvideo","-pix_fmt","rgb24","-"]),np.uint8); fr=fr[:len(fr)//2764800*2764800].reshape(-1,720,1280,3)
        fo=np.frombuffer(ff(v,f,max(e-f,1),["-vf",f"fps={3/max(e-f,1):.4f},scale=224:224","-an","-f","rawvideo","-pix_fmt","rgb24","-"]),np.uint8); fo=fo[:len(fo)//150528*150528].reshape(-1,224,224,3)
        box=[int(x) for x in r["scorebug_box"].split(",")] if r["scorebug_box"] else None; w0,h0=WH[r["match_id"]]
        def crop(t):
            x=fr[int(np.clip(round(t*12),0,len(fr)-1))].copy()
            if box: x[int(box[1]*720/h0):int(box[3]*720/h0),int(box[0]*1280/w0):int(box[2]*1280/w0)]=0
            return cv2.resize(x[20:520,390:890],(224,224),interpolation=cv2.INTER_AREA)
        C=[crop(t) for t in np.linspace(0.3,L-0.2,6)]+[crop(tc+o) for o in (-.25,-.12,0,.12,.25,.45,.7)]
        fo=[fo[min(k,len(fo)-1)].copy() if len(fo) else C[-1] for k in range(3)]
        if box:
            for x in fo: x[int(box[1]*224/h0):int(box[3]*224/h0)+1,int(box[0]*224/w0):int(box[2]*224/w0)+1]=0
        cv2.imwrite(str(O/"crop"/f"{n}_m0.jpg"),np.stack(C+fo).reshape(-1,224,3)[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,95]); np.savez(O/"snd"/f"{n}.npz",s=sn,t=tc,k=strength,L=L)
    except Exception as ex: print("fail",n,repr(ex)[:100],flush=True)
    return 1
rows=list(csv.DictReader(open(R/"cues/windows.csv"))); pr={"val":0,"train":1,"test":2}; rows.sort(key=lambda r:(pr[r["split"]],r["match_id"],int(r["start_frame"])))
FPS={m:json.loads((D/"seg"/f"{m}.json").read_text())["fps"] for m in {r["match_id"] for r in rows}}; WH={}
for m in FPS: c=cv2.VideoCapture(str(D/"raw"/f"{m}.mp4")); WH[m]=(c.get(3),c.get(4)); c.release()
if __name__=="__main__":
    t=time.time()
    with get_context("fork").Pool(int(os.environ.get("PROCS","12"))) as p:
        for i,_ in enumerate(p.imap_unordered(one,rows,chunksize=2)):
            if i%100==0: print(i,len(rows),int(time.time()-t),flush=True)
    print("CROP DONE",int(time.time()-t),flush=True)
