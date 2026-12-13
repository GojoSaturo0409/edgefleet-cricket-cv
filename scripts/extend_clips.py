#!/usr/bin/env python
"""Label table with longer model clips (cricketcv.activity.video_model.clip_end); delivery windows and labels do not change.

A window ends at the next bowler's-end shot even if that shot is too close (< 8 s) to start a new window, so some clips stop
before the runs or the signal. Unchanged clips are hard-linked from clip_cache into clip_cache_x.
--thin-normals keeps 35% of the normal balls of the added (r2_, r4_) matches: training draws the classes equally often anyway.

python scripts/extend_clips.py --data $DATA --labels windows_r2.csv --out windows_r2x.csv
"""
import argparse
import csv
import json
import os
import sys
import zlib
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cricketcv.activity.video_model import clip_end  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thin-normals", action="store_true")
    ap.add_argument("--only", default="", help="keep only matches whose id starts with this")
    a = ap.parse_args()
    W = [r for r in csv.DictReader(open(a.data / "labels" / a.labels)) if r["match_id"].startswith(a.only)]
    if a.thin_normals:
        W = [r for r in W if not (r["match_id"].startswith(("r2_", "r4_", "r6_")) and r["label"] == "normal"
                                  and zlib.crc32(f"{r['match_id']}:{r['delivery_id']}".encode()) % 100 >= 35)]
    nxt = {}
    for m in {r["match_id"] for r in W}:
        j = json.loads((a.data / "seg" / f"{m}.json").read_text())
        w = sorted(j["windows"], key=lambda x: x["start"])
        for x, y in zip(w, [*w[1:], None]):
            nxt[m, int(x["delivery_id"])] = (int(x["start"]), int(y["start"]) if y else None, j["fps"])
    changed, count = set(), Counter()
    for r in W:
        k = (r["match_id"], int(r["delivery_id"]))
        start, n, fps = nxt[k]
        assert start == int(r["start_frame"]), k
        end = clip_end(start, int(r["end_frame"]), n, fps)
        if end != int(r["end_frame"]):
            r["end_frame"], r["end_s"] = end, round(end / fps, 2)
            changed.add(k)
            count[r["split"], r["label"]] += 1
    with open(a.data / "labels" / a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(W[0]))
        wr.writeheader()
        wr.writerows(W)
    keep, linked = {(r["match_id"], int(r["delivery_id"])) for r in W} - changed, 0
    (a.data / "clip_cache_x").mkdir(exist_ok=True)
    for f in os.scandir(a.data / "clip_cache") if (a.data / "clip_cache").exists() else ():
        if f.name.endswith(".npy") and ".tmp" not in f.name:
            m, d, _ = f.name[:-4].rsplit("_", 2)
            t = a.data / "clip_cache_x" / f.name
            if (m, int(d)) in keep and not t.exists():
                os.link(f.path, t)
                linked += 1
    print("train", dict(Counter(r["label"] for r in W if r["split"] == "train")))
    print("windows", len(W), "longer clips", len(changed), dict(count), "linked", linked)


if __name__ == "__main__":
    main()
