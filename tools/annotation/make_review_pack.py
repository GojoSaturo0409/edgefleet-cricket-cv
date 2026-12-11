#!/usr/bin/env python
"""Build a self-contained review pack for human verification of weak delivery labels.

For every window in $DATA/weak_labels/<match>.csv, cut a small 360p clip (window +1 s) and write review.html:
one clip at a time, the weak label pre-selected, keyboard shortcuts to accept/fix, progress saved in the
browser (localStorage) and exported as verified_labels.csv. Copy the folder to a laptop and open review.html.

Keys:  Enter/Space = accept weak label & next | 1 normal 2 wide 3 leg_bye 4 four 5 six 6 wicket 7 no_ball
       8 not-a-delivery (replay / bad window) | Left/Right = prev/next | R = replay clip | S = save CSV

python tools/annotation/make_review_pack.py --data $DATA --out $DATA/review_pack [--matches a,b] [--only-events]
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LABELS = ["normal", "wide", "leg_bye", "boundary_four", "boundary_six", "wicket", "no_ball", "not_delivery"]


def cut(src: Path, dst: Path, s: float, e: float) -> None:
    if dst.exists():
        return
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0, s):.2f}", "-i", str(src), "-t", f"{e - s:.2f}",
                    "-vf", "scale=-2:360", "-c:v", "libx264", "-preset", "veryfast", "-crf", "30", "-an",
                    "-movflags", "+faststart", str(dst)], check=True)


HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Delivery label review</title>
<style>body{font-family:system-ui,sans-serif;margin:0;background:#111;color:#eee}
#top{display:flex;gap:16px;align-items:center;padding:8px 14px;background:#222}
video{display:block;margin:10px auto;max-width:96vw;max-height:70vh;background:#000}
#labels{display:flex;flex-wrap:wrap;gap:6px;justify-content:center;padding:6px}
button{font-size:15px;padding:8px 12px;border-radius:6px;border:1px solid #555;background:#333;color:#eee;cursor:pointer}
button.sel{background:#2d7be5;border-color:#2d7be5}button.weak{outline:2px dashed #e5b52d}
#meta{text-align:center;color:#aaa;font-size:14px}#bar{height:6px;background:#2d7be5}</style></head><body>
<div id="top"><b>Delivery review</b><span id="pos"></span><span id="done"></span>
<button onclick="save()">Save CSV (S)</button><label><input type="checkbox" id="onlyev"> only weak-labelled events</label></div>
<div id="bar"></div><video id="v" controls autoplay muted></video><div id="labels"></div><div id="meta"></div>
<script>
const ITEMS = __ITEMS__; const LABELS = __LABELS__; const KEY='review_'+__PACK__;
let st = JSON.parse(localStorage.getItem(KEY)||'{}'); let i = 0;
function list(){return document.getElementById('onlyev').checked? ITEMS.filter(x=>x.weak && x.weak!=='normal'):ITEMS}
function cur(){return list()[i]}
function render(){const L=list(); if(!L.length) return; i=Math.max(0,Math.min(i,L.length-1)); const it=cur();
 const v=document.getElementById('v'); if(!v.src.endsWith(it.clip)) v.src=it.clip;
 document.getElementById('pos').textContent=`${i+1} / ${L.length}  ·  ${it.match} #${it.delivery_id}`;
 const n=Object.keys(st).length; document.getElementById('done').textContent=`verified: ${n} / ${ITEMS.length}`;
 document.getElementById('bar').style.width=(100*n/ITEMS.length)+'%';
 const lab=document.getElementById('labels'); lab.innerHTML='';
 LABELS.forEach((l,k)=>{const b=document.createElement('button'); b.textContent=`${k+1} ${l}`;
  if(st[it.id]===l) b.className='sel'; if(it.weak===l) b.className+=' weak'; b.onclick=()=>set(l); lab.appendChild(b)});
 document.getElementById('meta').textContent=`weak: ${it.weak||'—'} | ocr: ${it.ocr||'—'} | delta: ${it.delta||'—'} | cricsheet: ${it.cs||'—'} (${it.csref||''}) | t=${it.start_s}s`}
function set(l){st[cur().id]=l; localStorage.setItem(KEY,JSON.stringify(st)); i++; render()}
function save(){let rows=['match_id,delivery_id,start_frame,end_frame,weak_label,verified_label'];
 ITEMS.forEach(x=>{if(st[x.id]) rows.push([x.match,x.delivery_id,x.start_frame,x.end_frame,x.weak,st[x.id]].join(','))});
 const a=document.createElement('a'); a.href=URL.createObjectURL(new Blob([rows.join('\n')],{type:'text/csv'}));
 a.download='verified_labels_'+__PACK__+'.csv'; a.click()}
document.addEventListener('keydown',e=>{const k=e.key; if(k>='1'&&k<='8') set(LABELS[+k-1]);
 else if(k==='Enter'||k===' '){e.preventDefault(); if(cur().weak) set(cur().weak)}
 else if(k==='ArrowRight'){i++;render()} else if(k==='ArrowLeft'){i--;render()}
 else if(k==='r'||k==='R'){const v=document.getElementById('v'); v.currentTime=0; v.play()}
 else if(k==='s'||k==='S') save()});
document.getElementById('onlyev').onchange=()=>{i=0;render()}; render();
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--matches", help="comma-separated match ids (default: all with weak labels)")
    ap.add_argument("--only-events", action="store_true", help="only windows whose weak label is not normal")
    ap.add_argument("--normal-frac", type=float, default=0.0,
                    help="with --only-events: also keep this fraction of normal/unlabelled windows")
    ap.add_argument("--split", help="comma-separated splits to include (default: all)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    files = sorted((a.data / "weak_labels").glob("*.csv"))
    if a.matches:
        keep = set(a.matches.split(","))
        files = [f for f in files if f.stem in keep]
    (a.out / "clips").mkdir(parents=True, exist_ok=True)
    items, jobs = [], []
    for f in files:
        for r in csv.DictReader(open(f)):
            if a.split and r["split"] not in a.split.split(","):
                continue
            if a.only_events and r["weak_label"] in ("", "normal"):
                # keep a deterministic share of normal/unlabelled windows: estimates segmentation precision
                # (not_delivery) and catches events the weak labels missed
                if (zlib.crc32(f"{r['match_id']}:{r['delivery_id']}".encode()) % 1000) >= a.normal_frac * 1000:
                    continue
            clip = f"clips/{r['match_id']}_{int(r['delivery_id']):04d}.mp4"
            jobs.append((a.data / "raw" / f"{r['match_id']}.mp4", a.out / clip, float(r["start_s"]),
                         float(r["end_s"]) + 1.0))
            items.append({"id": f"{r['match_id']}:{r['delivery_id']}", "match": r["match_id"],
                          "delivery_id": int(r["delivery_id"]), "start_frame": int(r["start_frame"]),
                          "end_frame": int(r["end_frame"]), "start_s": r["start_s"], "clip": clip,
                          "weak": r["weak_label"], "ocr": r["ocr_raw"], "delta": r["delta_label"],
                          "cs": r["cricsheet_label"], "csref": r["cricsheet_ref"]})
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda j: cut(*j), jobs))
    pack = a.out.name
    html = (HTML.replace("__ITEMS__", json.dumps(items)).replace("__LABELS__", json.dumps(LABELS))
            .replace("__PACK__", json.dumps(pack)))
    (a.out / "review.html").write_text(html)
    print(f"{len(items)} clips -> {a.out}/review.html")


if __name__ == "__main__":
    main()
