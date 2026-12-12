#!/usr/bin/env python
"""Sanity gate between auto-labelling and training. Exits 1 if segmentation or weak labels look broken.

A full-match broadcast has very roughly 60-90 deliveries per hour; the failed colour heuristic found 6.
python scripts/check_labels.py --data $DATA [--min-per-hour 40] [--min-train-rows 800] [--min-matches 26]
"""
import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--min-per-hour", type=float, default=40)
    ap.add_argument("--min-train-rows", type=int, default=800)
    ap.add_argument("--min-matches", type=int, default=26)
    a = ap.parse_args()
    src = {r["match_id"]: r for r in csv.DictReader(open(ROOT / "data/sources.csv"))}
    rates, n_seg = [], 0
    for m, r in src.items():
        p = a.data / "seg" / f"{m}.json"
        if not p.exists():
            print(f"{m:26s} MISSING")
            continue
        n_seg += 1
        j = json.loads(p.read_text())
        rate = len(j["windows"]) / (j["n_frames"] / j["fps"] / 3600)
        print(f"{m:26s} {r['kind']:12s} {len(j['windows']):4d} windows {rate:6.1f}/h")
        if r["kind"] == "full_match":
            rates.append(rate)
    f = a.data / "labels" / "windows_all.csv"
    rows = list(csv.DictReader(open(f))) if f.exists() else []
    for s in ("train", "val", "test"):
        print(s, dict(Counter(r["label"] for r in rows if r["split"] == s)))
    train = sum(r["split"] == "train" for r in rows)
    med = statistics.median(rates) if rates else 0.0
    checks = {f"segmented matches {n_seg} >= {a.min_matches}": n_seg >= a.min_matches,
              f"median full-match deliveries/h {med:.1f} >= {a.min_per_hour}": med >= a.min_per_hour,
              f"labelled train windows {train} >= {a.min_train_rows}": train >= a.min_train_rows}
    for k, ok in checks.items():
        print("PASS" if ok else "FAIL", k)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
