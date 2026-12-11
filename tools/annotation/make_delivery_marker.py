#!/usr/bin/env python
"""Ground-truth delivery marks for segmentation recall (eval_segmentation.py).

Cuts one contiguous span (default 12 min, chosen deterministically from the middle of the video) of each TEST
match to a 360p proxy and writes marker.html: play the video, press D at the moment of every delivery's release
(live action only, NOT replays). Export -> gt_<match>.csv with columns match_id,span_start_s,span_end_s,time_s;
copy into data/labels/gt_deliveries/<match>.csv.

Keys: Space play/pause | D mark release | Backspace undo last mark | Left/Right -5/+5 s | [ ] speed | S save CSV

python tools/annotation/make_delivery_marker.py --data $DATA --out $DATA/marker_pack [--minutes 12]
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Mark deliveries</title><style>
body{background:#111;color:#eee;font-family:system-ui,sans-serif;margin:0}#top{padding:8px 14px;background:#222;display:flex;gap:14px;align-items:center}
video{display:block;margin:8px auto;max-width:96vw;max-height:74vh}#marks{padding:6px 14px;color:#aaa;font-size:13px}</style></head><body>
<div id="top"><b>Mark every delivery release (live, not replays)</b><select id="sel"></select><span id="info"></span>
<button onclick="save()">Save CSV (S)</button></div><video id="v" controls></video><div id="marks"></div>
<script>
const ITEMS=__ITEMS__; const KEY='marks_v1'; let st=JSON.parse(localStorage.getItem(KEY)||'{}'); let cur=0;
const v=document.getElementById('v'), sel=document.getElementById('sel');
ITEMS.forEach((x,k)=>{const o=document.createElement('option');o.value=k;o.textContent=x.match;sel.appendChild(o)});
sel.onchange=()=>load(+sel.value);
function load(k){cur=k; v.src=ITEMS[k].clip; render()}
function marks(){return st[ITEMS[cur].match]=st[ITEMS[cur].match]||[]}
function render(){const m=marks(); document.getElementById('info').textContent=`${m.length} marks | speed ${v.playbackRate}x`;
 document.getElementById('marks').textContent=m.map(t=>t.toFixed(1)).join('  ')}
function persist(){localStorage.setItem(KEY,JSON.stringify(st)); render()}
document.addEventListener('keydown',e=>{const k=e.key;
 if(k==='d'||k==='D'){marks().push(v.currentTime); marks().sort((a,b)=>a-b); persist()}
 else if(k==='Backspace'){marks().pop(); persist(); e.preventDefault()}
 else if(k===' '){v.paused?v.play():v.pause(); e.preventDefault()}
 else if(k==='ArrowLeft'){v.currentTime-=5}else if(k==='ArrowRight'){v.currentTime+=5}
 else if(k===']'){v.playbackRate=Math.min(4,v.playbackRate+0.25);render()}else if(k==='['){v.playbackRate=Math.max(0.25,v.playbackRate-0.25);render()}
 else if(k==='s'||k==='S'){save()}});
function save(){ITEMS.forEach(x=>{const m=st[x.match]||[]; let rows=['match_id,span_start_s,span_end_s,time_s'];
 m.forEach(t=>rows.push([x.match,x.s0,x.s1,(x.s0+t).toFixed(2)].join(',')));
 if(!m.length) rows.push([x.match,x.s0,x.s1,''].join(','));
 const a=document.createElement('a'); a.href=URL.createObjectURL(new Blob([rows.join('\n')],{type:'text/csv'}));
 a.download='gt_'+x.match+'.csv'; a.click()})}
load(0);
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--minutes", type=float, default=12.0)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    (a.out / "clips").mkdir(parents=True, exist_ok=True)
    items = []
    for r in csv.DictReader(open(ROOT / "data/sources.csv")):
        if r["split"] != a.split:
            continue
        src = a.data / "raw" / f"{r['match_id']}.mp4"
        meta = a.data / "raw" / f"{r['match_id']}.json"
        if not src.exists():
            continue
        dur = float(json.loads(meta.read_text()).get("duration_s", r["duration_s"])) if meta.exists() \
            else float(r["duration_s"])
        span = min(a.minutes * 60, dur)
        s0 = round(max(0.0, dur / 2 - span / 2), 1)  # middle of the video: deterministic, avoids pre-match chat
        clip = f"clips/{r['match_id']}.mp4"
        if not (a.out / clip).exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(s0), "-i", str(src), "-t", str(span),
                            "-vf", "scale=-2:360", "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-an",
                            "-movflags", "+faststart", str(a.out / clip)], check=True)
        items.append({"match": r["match_id"], "clip": clip, "s0": s0, "s1": round(s0 + span, 1)})
    (a.out / "marker.html").write_text(HTML.replace("__ITEMS__", json.dumps(items)))
    print(f"{len(items)} spans -> {a.out}/marker.html")


if __name__ == "__main__":
    main()
