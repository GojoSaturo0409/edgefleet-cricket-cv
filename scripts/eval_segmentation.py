#!/usr/bin/env python
"""Delivery-window segmentation metrics on TEST matches -> eval/segmentation_metrics.json.

Predicted windows: $DATA/seg/<match>.json (pass 1 of the pipeline, cached by autolabel_events.py).
Ground truth (two complementary sources, both person-checked with model assistance, see report 3.3-3.4):
  * GT release marks  data/labels/gt_deliveries/<match>.csv  (time_s of every delivery's release inside an
    annotated span [span_start_s, span_end_s], made with tools/annotation/make_delivery_marker.py). A GT delivery
    is detected iff some predicted window's FPV part contains its release time (+-tol); each window can match one
    delivery. Gives recall, precision (within the span) and duplicate rate.
  * Review verdicts   data/labels/verified/*.csv  (delivery review packs): precision = 1 - share of predicted
    windows marked `not_delivery` (replays, crowd shots, bad cuts). Covers many more windows than the spans.
The spec's IoU>=0.5 criterion needs GT window ends, which are ill-defined (follow-up length is a broadcast choice);
the release-inside-FPV-shot criterion is stricter about *which* shot starts the window and is used instead.

python scripts/eval_segmentation.py --data $DATA [--tol 1.0]
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tol", type=float, default=1.0, help="seconds of slack around the FPV shot")
    a = ap.parse_args()
    split = {r["match_id"]: r["split"] for r in csv.DictReader(open(ROOT / "data/sources.csv"))}
    matches = [m for m, s in split.items() if s == a.split]

    per_match, tot = {}, defaultdict(int)
    # <match>.csv is the mid-match span; <match>_A.csv and <match>_B.csv are the later spans at 20% and 75% of the video
    for m, name in [(m, m + x) for m in matches for x in ("", "_A", "_B")]:
        seg_p = a.data / "seg" / f"{m}.json"
        gt_p = ROOT / "data/labels/gt_deliveries" / f"{name}.csv"
        if not seg_p.exists() or not gt_p.exists():
            continue
        seg = json.loads(seg_p.read_text())
        fps = seg["fps"]
        rows = list(csv.DictReader(open(gt_p)))
        span = (float(rows[0]["span_start_s"]), float(rows[0]["span_end_s"]))
        gt = sorted(float(r["time_s"]) for r in rows if r.get("time_s"))
        wins = [(w["start"] / fps, w["fpv_end"] / fps) for w in seg["windows"]]
        wins = [w for w in wins if w[1] >= span[0] and w[0] <= span[1]]
        used, tp = set(), 0
        for t in gt:
            cands = [k for k, (s, e) in enumerate(wins) if s - a.tol <= t <= e + a.tol and k not in used]
            if cands:
                used.add(min(cands, key=lambda k: abs(wins[k][0] - t)))
                tp += 1
        dup = sum(1 for k, (s, e) in enumerate(wins) if k not in used
                  and any(s - a.tol <= t <= e + a.tol for t in gt))
        fp = len(wins) - len(used)
        r = {"span_s": span, "gt": len(gt), "pred": len(wins), "tp": tp, "fp": fp, "duplicates": dup,
             "recall": tp / max(len(gt), 1), "precision": tp / max(len(wins), 1)}
        per_match[name] = r
        for k in ("gt", "pred", "tp", "fp", "duplicates"):
            tot[k] += r[k]

    review = defaultdict(lambda: defaultdict(int))
    for f in (ROOT / "data/labels/verified").glob("*.csv"):
        for r in csv.DictReader(open(f)):
            if split.get(r["match_id"]) == a.split:
                review[r["match_id"]]["reviewed"] += 1
                review[r["match_id"]]["not_delivery"] += r["verified_label"] == "not_delivery"
    rv_tot = {k: sum(v[k] for v in review.values()) for k in ("reviewed", "not_delivery")}

    out = {
        "split": a.split, "criterion": f"GT release inside predicted FPV shot +-{a.tol}s (one-to-one)",
        "gt_marks": {"per_match": per_match, **tot,
                     "recall": tot["tp"] / max(tot["gt"], 1), "precision": tot["tp"] / max(tot["pred"], 1)},
        "review_precision": {"per_match": {m: dict(v) for m, v in review.items()}, **rv_tot,
                             "precision": 1 - rv_tot["not_delivery"] / max(rv_tot["reviewed"], 1)},
    }
    (ROOT / "eval").mkdir(exist_ok=True)
    (ROOT / "eval/segmentation_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: (v if k != "gt_marks" else {x: y for x, y in v.items() if x != "per_match"})
                      for k, v in out.items() if k != "review_precision"}, indent=2))
    print("review precision:", out["review_precision"]["precision"], rv_tot)


if __name__ == "__main__":
    main()
