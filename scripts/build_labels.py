#!/usr/bin/env python
"""Merge weak and person-checked delivery labels into one training table -> $DATA/labels/windows.csv.

Priority per window (key = match_id + start_frame, stable across re-runs of the same segmentation):
  1. human     data/labels/verified/*.csv (review packs). `not_delivery` windows are dropped.
  2. cricsheet Cricsheet-aligned label from autolabel_events.py.
  3. ocr       score-bug delta only. NOT used unless --use-ocr: reviewers agreed with just 20 of 62 of these labels
               (Cricsheet: 258 of 284).
`label_source` records which rule produced each label.
With --no-test-human-only, unlabelled TEST windows are kept as "normal" / label_source=unlabelled, only so that the
trained models write predictions for them; they are never scored.
`--test-human-only` (default on) keeps only human labels on TEST so reported metrics never rest on weak labels.

python scripts/build_labels.py --data $DATA [--no-test-human-only]
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["match_id", "split", "delivery_id", "start_frame", "end_frame", "fpv_end", "start_s", "end_s", "label",
          "label_source", "weak_label", "scorebug_box"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--verified", type=Path, default=ROOT / "data/labels/verified")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--test-human-only", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-ocr", action="store_true")
    a = ap.parse_args()
    out = a.out or a.data / "labels" / "windows.csv"
    human = {}
    for f in sorted(a.verified.glob("*.csv")):
        for r in csv.DictReader(open(f)):
            human[(r["match_id"], int(r["start_frame"]))] = r["verified_label"]  # later files win
    rows, stats = [], Counter()
    agree = Counter()
    for f in sorted((a.data / "weak_labels").glob("*.csv")):
        for r in csv.DictReader(open(f)):
            key = (r["match_id"], int(r["start_frame"]))
            weak = r["weak_label"]
            if key in human:
                lab, src = human[key], "human"
                if weak:
                    agree[("agree" if weak == lab else "disagree", "cricsheet" if r["cricsheet_label"] else "ocr")] += 1
                if lab == "not_delivery":
                    stats[(r["split"], "dropped_not_delivery")] += 1
                    continue
            elif r["cricsheet_label"]:
                lab, src = r["cricsheet_label"], "cricsheet"
            elif not a.use_ocr:
                if r["split"] == "test" and not a.test_human_only:
                    lab, src = "normal", "unlabelled"
                else:
                    stats[(r["split"], "unlabelled")] += 1
                    continue
            elif r["delta_label"] in ("boundary_four", "boundary_six", "wicket"):
                lab, src = r["delta_label"], "ocr"
            elif r["delta_label"] == "wide_or_noball":
                lab, src = "wide", "ocr_ambiguous"
            elif r["delta_label"] == "normal_or_legbye":
                lab, src = "normal", "ocr_ambiguous"
            else:
                stats[(r["split"], "unlabelled")] += 1
                continue
            if a.test_human_only and r["split"] == "test" and src != "human":
                stats[("test", "weak_withheld")] += 1
                continue
            rows.append({**{k: r.get(k, "") for k in FIELDS}, "label": lab, "label_source": src})
            stats[(r["split"], src, lab)] += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    summary = {"rows": len(rows), "counts": {" / ".join(k): v for k, v in sorted(stats.items())},
               "weak_vs_human": {" / ".join(k): v for k, v in sorted(agree.items())}}
    (out.parent / f"{out.stem}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
