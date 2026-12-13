#!/usr/bin/env python
"""Split the marker page's balls.csv (span, span_start_s, span_end_s, time_s) into data/labels/gt_deliveries/<span>.csv.

python scripts/import_ball_marks.py balls.csv
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    known = {r["match_id"] for r in csv.DictReader(open(ROOT / "data/sources.csv")) if r["split"] == "test"}
    by = defaultdict(list)
    for r in csv.DictReader(open(sys.argv[1])):
        by[r["span"]].append(r)
    for span, rows in sorted(by.items()):
        match, part = span.rsplit("_", 1)
        assert match in known and part in ("A", "B"), span
        marks = [float(r["time_s"]) for r in rows if r["time_s"]]
        lo, hi = float(rows[0]["span_start_s"]), float(rows[0]["span_end_s"])
        assert all(lo <= t <= hi for t in marks), span
        if not marks:
            print("no marks, not written:", span)   # an unfinished clip must not count as 'no balls'
            continue
        with open(ROOT / "data/labels/gt_deliveries" / f"{span}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["match_id", "span_start_s", "span_end_s", "time_s"])
            w.writerows([match, lo, hi, f"{t:.2f}"] for t in sorted(marks))
        print(span, len(marks), "balls")


if __name__ == "__main__":
    main()
