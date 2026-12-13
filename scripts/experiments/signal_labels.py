"""Windows for round r11: clips that run up to 14 s, so that 14 of the 16 frames cover the part after the ball, where the umpire signals.

python scripts/experiments/signal_labels.py <data dir with raw/ and seg/> <labels in> <labels out> [<table with the checked test rows>]
Keeps the windows whose video is in <data dir>. Test rows are kept only if a person checked them.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from cricketcv.activity.video_model import clip_end

D = Path(sys.argv[1])
H = {(r["match_id"], r["delivery_id"]) for r in csv.DictReader(open(sys.argv[4])) if r["label_source"] == "human"} if len(sys.argv) > 4 else set()
seg, out = {}, []
for r in csv.DictReader(open(sys.argv[2])):
    m = r["match_id"]
    if not (D / "raw" / f"{m}.mp4").exists() or not (D / "seg" / f"{m}.json").exists() or not r["label"]:
        continue
    if r["split"] == "test" and (m, r["delivery_id"]) not in H:
        continue
    j = seg.setdefault(m, json.loads((D / "seg" / f"{m}.json").read_text()))
    s = int(r["start_frame"])
    n = min((int(w["start"]) for w in j["windows"] if w["start"] > s), default=None)
    r["end_frame"] = max(int(r["end_frame"]), clip_end(s, int(r["end_frame"]), n, j["fps"], 14.0))
    out.append(r)
w = csv.DictWriter(open(sys.argv[3], "w", newline=""), list(out[0]))
w.writeheader()
w.writerows(out)
print(len(out), Counter((r["split"], r["label"]) for r in out))
