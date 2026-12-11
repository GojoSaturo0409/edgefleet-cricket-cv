#!/usr/bin/env python
"""Pack auto-labelled person/role images into a browser correction tool, and apply the corrections back.

  make:  python tools/annotation/make_role_pack.py make  --data $DATA --out $DATA/role_pack [--split val,test] [--max 400]
  apply: python tools/annotation/make_role_pack.py apply --data $DATA --corrections role_corrections.json

role_review.html — click a box to select it; 1 striker 2 non_striker 3 umpire 4 wicketkeeper 5 other;
Delete/X removes it; drag on empty space to add a box (role 'other', then press a number); Enter = accept image
and next; Left/Right = prev/next; S = save JSON. Per-image time and number of edits are recorded for the report.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from cricketcv import ROLES  # noqa: E402

HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Role correction</title><style>
body{margin:0;background:#111;color:#eee;font-family:system-ui,sans-serif}#top{padding:6px 12px;background:#222;display:flex;gap:14px;align-items:center}
#wrap{position:relative;margin:6px auto;width:fit-content}canvas{display:block;max-width:98vw;cursor:crosshair}
.k{display:inline-block;padding:2px 6px;border-radius:4px;margin-right:4px;color:#000}</style></head><body>
<div id="top"><b>Role correction</b><span id="pos"></span><span id="done"></span><span id="legend"></span>
<button onclick="save()">Save JSON (S)</button></div><div id="wrap"><canvas id="c"></canvas></div>
<script>
const ITEMS=__ITEMS__, ROLES=__ROLES__, KEY='roles_'+__PACK__;
const COL={striker:'#ff8c00',non_striker:'#ffe600',umpire:'#ffffff',wicketkeeper:'#a03cc8',other:'#969696'};
document.getElementById('legend').innerHTML=ROLES.map((r,i)=>`<span class=k style="background:${COL[r]}">${i+1} ${r}</span>`).join('');
let st=JSON.parse(localStorage.getItem(KEY)||'{}'), i=0, sel=-1, img=new Image(), boxes=[], t0=Date.now(), edits=0, drag=null;
const c=document.getElementById('c'), x=c.getContext('2d');
function load(){const it=ITEMS[i]; const s=st[it.name]; boxes=JSON.parse(JSON.stringify(s?s.boxes:it.boxes)); edits=s?s.edits:0; sel=-1; t0=Date.now();
 img.onload=()=>{c.width=img.width;c.height=img.height;draw()}; img.src=it.img;
 document.getElementById('pos').textContent=`${i+1}/${ITEMS.length} ${it.name} (${it.view})`;
 document.getElementById('done').textContent=`done ${Object.keys(st).length}`}
function draw(){x.drawImage(img,0,0); boxes.forEach((b,k)=>{const [x1,y1,x2,y2]=b.xyxy; x.lineWidth=k===sel?4:2;
 if(b.role==='umpire'){x.strokeStyle='#000';x.lineWidth+=2;x.strokeRect(x1,y1,x2-x1,y2-y1);x.lineWidth-=2}
 x.strokeStyle=COL[b.role]; x.strokeRect(x1,y1,x2-x1,y2-y1); x.fillStyle=COL[b.role]; x.font='14px sans-serif';
 x.fillRect(x1,y1-16,x.measureText(b.role).width+6,16); x.fillStyle='#000'; x.fillText(b.role,x1+3,y1-3)});
 if(drag&&drag.x2){x.strokeStyle='#0f0';x.strokeRect(drag.x1,drag.y1,drag.x2-drag.x1,drag.y2-drag.y1)}}
function pt(e){const r=c.getBoundingClientRect();return [(e.clientX-r.left)*c.width/r.width,(e.clientY-r.top)*c.height/r.height]}
c.onmousedown=e=>{const [px,py]=pt(e); let hit=-1, area=1e12; boxes.forEach((b,k)=>{const [x1,y1,x2,y2]=b.xyxy; const a=(x2-x1)*(y2-y1);
 if(px>=x1&&px<=x2&&py>=y1&&py<=y2&&a<area){hit=k;area=a}}); if(hit>=0){sel=hit;draw()} else drag={x1:px,y1:py}};
c.onmousemove=e=>{if(drag){[drag.x2,drag.y2]=pt(e);draw()}};
c.onmouseup=e=>{if(drag&&drag.x2&&Math.abs(drag.x2-drag.x1)>6){const b={xyxy:[Math.min(drag.x1,drag.x2),Math.min(drag.y1,drag.y2),Math.max(drag.x1,drag.x2),Math.max(drag.y1,drag.y2)],role:'other'};
 boxes.push(b); sel=boxes.length-1; edits++} drag=null; draw()};
function commit(){st[ITEMS[i].name]={boxes,edits,seconds:(Date.now()-t0)/1000+((st[ITEMS[i].name]||{}).seconds||0)}; localStorage.setItem(KEY,JSON.stringify(st))}
function save(){commit(); const a=document.createElement('a'); a.href=URL.createObjectURL(new Blob([JSON.stringify(st)],{type:'application/json'}));
 a.download='role_corrections_'+__PACK__+'.json'; a.click()}
document.addEventListener('keydown',e=>{const k=e.key;
 if(k>='1'&&k<='5'&&sel>=0){boxes[sel].role=ROLES[+k-1];edits++;draw()}
 else if((k==='Delete'||k==='x'||k==='Backspace')&&sel>=0){boxes.splice(sel,1);sel=-1;edits++;draw()}
 else if(k==='Enter'){commit();if(i<ITEMS.length-1){i++;load()}}
 else if(k==='ArrowRight'){commit();if(i<ITEMS.length-1){i++;load()}} else if(k==='ArrowLeft'){commit();if(i>0){i--;load()}}
 else if(k==='s'||k==='S')save(); else if(k==='Tab'){e.preventDefault();sel=(sel+1)%Math.max(boxes.length,1);draw()}});
load();
</script></body></html>"""


def make(a) -> None:
    from PIL import Image

    root = a.data / "persons"
    out = a.out
    (out / "img").mkdir(parents=True, exist_ok=True)
    items = []
    for split in a.split.split(","):
        imgs = sorted((root / "images" / split).glob("*.jpg"))[: a.max]
        for p in imgs:
            im = Image.open(p)
            W, H = im.size
            lab = root / "labels" / split / (p.stem + ".txt")
            boxes = []
            for line in lab.read_text().splitlines() if lab.exists() else []:
                c, cx, cy, w, h = line.split()
                cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
                boxes.append({"xyxy": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], "role": ROLES[int(c)]})
            shutil.copy(p, out / "img" / p.name)
            items.append({"name": p.stem, "split": split, "img": f"img/{p.name}", "W": W, "H": H, "boxes": boxes,
                          "view": "fpv"})
    pack = out.name
    html = HTML.replace("__ITEMS__", json.dumps(items)).replace("__ROLES__", json.dumps(ROLES)).replace(
        "__PACK__", json.dumps(pack))
    (out / "role_review.html").write_text(html)
    (out / "items.json").write_text(json.dumps(items))
    print(f"{len(items)} images -> {out}/role_review.html")


def apply(a) -> None:
    corr = json.loads(Path(a.corrections).read_text())
    root = a.data / "persons"
    n, secs, edits = 0, 0.0, 0
    for name, c in corr.items():
        lab = next(root.glob(f"labels/*/{name}.txt"), None)
        img = next(root.glob(f"images/*/{name}.jpg"), None)
        if lab is None or img is None:
            continue
        from PIL import Image

        W, H = Image.open(img).size
        with open(lab, "w") as f:
            for b in c["boxes"]:
                x1, y1, x2, y2 = b["xyxy"]
                f.write(f"{ROLES.index(b['role'])} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                        f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
        n += 1
        secs += c.get("seconds", 0)
        edits += c.get("edits", 0)
    log = root / "correction_log.json"
    prev = json.loads(log.read_text()) if log.exists() else {"images": 0, "seconds": 0.0, "edits": 0}
    prev = {"images": prev["images"] + n, "seconds": prev["seconds"] + secs, "edits": prev["edits"] + edits}
    log.write_text(json.dumps(prev, indent=2))
    (root / "verified.txt").open("a").write("".join(f"{k}\n" for k in corr))
    print(f"applied {n} images; {edits} edits; {secs / max(n, 1):.1f} s/image; totals {prev}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--data", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--split", default="val,test")
    m.add_argument("--max", type=int, default=400)
    p = sub.add_parser("apply")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--corrections", required=True)
    a = ap.parse_args()
    make(a) if a.cmd == "make" else apply(a)


if __name__ == "__main__":
    main()
