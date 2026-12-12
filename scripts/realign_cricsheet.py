#!/usr/bin/env python
"""Redo the Cricsheet labels in $DATA/weak_labels/*.csv from the saved OCR text (no video needed, ~1 min for all).

Run after autolabel_events.py, or whenever a cricsheet_id in data/sources.csv changes.
python scripts/realign_cricsheet.py --data $DATA --cricsheet $DATA/public/cricsheet
"""
import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cricketcv.segmentation import cricsheet as cs  # noqa: E402

FROM_DELTA = {"wide_or_noball": "wide", "normal_or_legbye": "normal"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--cricsheet", type=Path, required=True)
    a = ap.parse_args()
    files = {p.stem: p for p in a.cricsheet.rglob("*.json")}
    total = Counter()
    for src in csv.DictReader(open(ROOT / "data/sources.csv")):
        f = a.data / "weak_labels" / f"{src['match_id']}.csv"
        if not f.exists() or src["cricsheet_id"] not in files:
            print(f"{src['match_id']}: skipped (no windows or no Cricsheet file {src['cricsheet_id']!r})")
            continue
        rows = list(csv.DictReader(open(f)))
        _, dels = cs.load_match(files[src["cricsheet_id"]])
        idx, share = cs.align_text([r["ocr_raw"] for r in rows], dels)
        ok = share >= cs.MIN_ALIGNED
        for r, i in zip(rows, idx):
            d = dels[i] if ok and i is not None else None
            r["cricsheet_label"] = d.label if d else ""
            r["cricsheet_ref"] = f"{src['cricsheet_id']} inn{d.innings + 1} {d.over}.{d.ball_in_over}" if d else ""
            r["weak_label"] = r["cricsheet_label"] or FROM_DELTA.get(r["delta_label"], r["delta_label"])
        tmp = f.with_suffix(".tmp")
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, f)
        n = Counter(r["cricsheet_label"] for r in rows if r["cricsheet_label"])
        total.update({(src["split"], k): v for k, v in n.items()})
        print(f"{src['match_id']}: exact {share:.2f}, labelled {sum(n.values())}/{len(rows)}"
              + ("" if ok else "  REJECTED (too few exact matches)"), flush=True)
    for s in ("train", "val", "test"):
        print(s, {k[1]: v for k, v in sorted(total.items()) if k[0] == s})


if __name__ == "__main__":
    main()
