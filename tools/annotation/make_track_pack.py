#!/usr/bin/env python
"""Tracking ground truth (MOT-style, sparse) for IDF1/MOTA on short TEST clips.

make (GPU):  cut a clip (default 12 s) from a test match, pre-label persons with a *different* detector+tracker from
             the ones being evaluated (YOLO11x + ByteTrack) to limit bias, keep every --stride-th frame, write
             frames/*.jpg + prelabels.json + track_review.html.
review:      click a box -> type an ID (digits, Enter) -> the new ID is applied to that track in this frame AND all
             later frames, swapping with any box that already had the new ID (fixes ID switches in one go); X/Delete removes a box; drag on empty space adds one (then
             type its ID); Left/Right = frame; S = save gt_tracks.json.
apply:       python tools/annotation/make_track_pack.py apply --pack <dir> --gt gt_tracks.json
             -> data/labels/gt_tracks/<clip>.json  {match, start_frame, stride, frames: {frame: [[id,x1,y1,x2,y2]...]}}

python tools/annotation/make_track_pack.py make --data $DATA --match eng_pak_t20i --start-s 1834 --out $DATA/track_pack
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Track GT</title><style>
body{margin:0;background:#111;color:#eee;font-family:system-ui,sans-serif}#top{padding:6px 12px;background:#222;display:flex;gap:14px;align-items:center}
canvas{display:block;margin:6px auto;max-width:98vw;cursor:crosshair}</style></head><body>
<div id="top"><b>Track IDs</b><span id="pos"></span><span id="typed"></span><button onclick="save()">Save JSON (S)</button></div>
<canvas id="c"></canvas><script>
const META=__META__; const KEY='tracks_'+META.clip; let st=JSON.parse(localStorage.getItem(KEY)||'null')||META.frames;
const F=Object.keys(st).map(Number).sort((a,b)=>a-b); let fi=0, sel=-1, typed='', drag=null; const img=new Image();
const c=document.getElementById('c'), x=c.getContext('2d');
function col(id){const h=(id*137.508)%360;return `hsl(${h},85%,60%)`}
function load(){img.onload=draw; img.src='frames/'+String(F[fi]).padStart(7,'0')+'.jpg'}
function boxes(){return st[F[fi]]}
function draw(){c.width=img.width;c.height=img.height;x.drawImage(img,0,0);x.lineWidth=2;x.font='15px sans-serif';
 boxes().forEach((b,k)=>{x.strokeStyle=col(b[0]);if(k===sel){x.lineWidth=4}x.strokeRect(b[1],b[2],b[3]-b[1],b[4]-b[2]);x.lineWidth=2;
  x.fillStyle=col(b[0]);x.fillText('#'+b[0],b[1],b[2]-3)});
 if(drag){x.strokeStyle='#fff';x.strokeRect(drag[0],drag[1],drag[2]-drag[0],drag[3]-drag[1])}
 document.getElementById('pos').textContent=`frame ${F[fi]} (${fi+1}/${F.length})`;
 document.getElementById('typed').textContent=sel>=0?`selected #${boxes()[sel][0]} → new id: ${typed}_`:''}
function persist(){localStorage.setItem(KEY,JSON.stringify(st))}
function pt(e){const r=c.getBoundingClientRect();return [(e.clientX-r.left)*c.width/r.width,(e.clientY-r.top)*c.height/r.height]}
c.onmousedown=e=>{const [px,py]=pt(e);sel=boxes().findIndex(b=>px>=b[1]&&px<=b[3]&&py>=b[2]&&py<=b[4]);typed='';
 if(sel<0)drag=[px,py,px,py];draw()};
c.onmousemove=e=>{if(drag){const p=pt(e);drag[2]=p[0];drag[3]=p[1];draw()}};
c.onmouseup=e=>{if(drag){const [a,b,cc,d]=drag;drag=null;if(Math.abs(cc-a)>5&&Math.abs(d-b)>5){
 boxes().push([0,Math.min(a,cc),Math.min(b,d),Math.max(a,cc),Math.max(b,d)]);sel=boxes().length-1;persist()}draw()}};
document.addEventListener('keydown',e=>{const k=e.key;
 if(k>='0'&&k<='9'&&sel>=0){typed+=k;draw()}
 else if(k==='Enter'&&sel>=0&&typed){const old=boxes()[sel][0],nw=+typed;boxes()[sel][0]=nw;
  if(old!==0)for(let j=fi+1;j<F.length;j++)st[F[j]].forEach(b=>{if(b[0]===old)b[0]=nw;else if(b[0]===nw)b[0]=old});
  typed='';persist();draw()}
 else if((k==='x'||k==='Delete')&&sel>=0){boxes().splice(sel,1);sel=-1;persist();draw()}
 else if(k==='ArrowRight'){fi=Math.min(F.length-1,fi+1);sel=-1;load()}else if(k==='ArrowLeft'){fi=Math.max(0,fi-1);sel=-1;load()}
 else if(k==='s'||k==='S'){save()}});
function save(){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(st)],{type:'application/json'}));
 a.download='gt_tracks.json';a.click()}
load();
</script></body></html>"""


def make(a) -> None:
    from ultralytics import YOLO

    from cricketcv.detection.detector import resolve_weights

    cap = cv2.VideoCapture(str(a.data / "raw" / f"{a.match}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    f0 = int(round(a.start_s * fps))
    n = int(round(a.seconds * fps))
    clip = f"{a.match}_{f0:07d}"
    out = a.out / clip
    (out / "frames").mkdir(parents=True, exist_ok=True)
    model = YOLO(resolve_weights(a.weights))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    frames = {}
    for k in range(n):
        ok, img = cap.read()
        if not ok:
            break
        r = model.track(img, persist=True, tracker="bytetrack.yaml", classes=[0], imgsz=1280, conf=0.3,
                        verbose=False)[0]
        if k % a.stride:
            continue
        s = a.width / img.shape[1]
        cv2.imwrite(str(out / "frames" / f"{f0 + k:07d}.jpg"), cv2.resize(img, None, fx=s, fy=s),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [0] * len(r.boxes)
        frames[f0 + k] = [[int(i)] + [round(float(v) * s, 1) for v in b] for i, b in
                          zip(ids, r.boxes.xyxy.cpu().numpy())]
    meta = {"clip": clip, "match": a.match, "start_frame": f0, "n_frames": n, "stride": a.stride,
            "scale": a.width / cap.get(cv2.CAP_PROP_FRAME_WIDTH), "fps": fps, "frames": frames}
    (out / "prelabels.json").write_text(json.dumps(meta))
    (out / "track_review.html").write_text(HTML.replace("__META__", json.dumps(meta)))
    print(f"{len(frames)} frames -> {out}/track_review.html")


def apply(a) -> None:
    meta = json.loads((a.pack / "prelabels.json").read_text())
    gt = json.loads(Path(a.gt).read_text())
    s = meta["scale"]
    frames = {int(f): [[b[0]] + [round(v / s, 1) for v in b[1:]] for b in bs if b[0] > 0] for f, bs in gt.items()}
    dst = ROOT / "data/labels/gt_tracks" / f"{meta['clip']}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps({k: meta[k] for k in ("clip", "match", "start_frame", "n_frames", "stride", "fps")}
                              | {"frames": frames}))
    print(f"{len(frames)} GT frames, {len({b[0] for bs in frames.values() for b in bs})} identities -> {dst}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--data", type=Path, required=True)
    m.add_argument("--match", required=True)
    m.add_argument("--start-s", type=float, required=True)
    m.add_argument("--seconds", type=float, default=12.0)
    m.add_argument("--stride", type=int, default=3)
    m.add_argument("--width", type=int, default=960)
    m.add_argument("--weights", default="yolo11x.pt")
    m.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("apply")
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--gt", required=True)
    a = ap.parse_args()
    make(a) if a.cmd == "make" else apply(a)


if __name__ == "__main__":
    main()
