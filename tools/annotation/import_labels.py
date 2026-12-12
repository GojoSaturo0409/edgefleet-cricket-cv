#!/usr/bin/env python3
"""Sort files saved by the labelling pages into data/labels/ (any folder depth; browser suffixes like " (1)" are fine).

  verified_labels_<pack>.csv     -> verified/verified_labels_<pack>.csv
  gt_<match>.csv                 -> gt_deliveries/<match>.csv      (skipped while a match has no marks)
  role_corrections_<pack>.json   -> role_corrections/
  <match>_<7-digit frame>.json   -> tracks_raw/                    (gt_tracks.json renamed after its clip folder)
When several copies of a file exist the newest wins. python3 import_labels.py <inbox> <data/labels>
"""
import csv
import re
import shutil
import sys
from pathlib import Path


def target(p: Path):
    n = re.sub(r"\s*\(\d+\)$", "", p.stem) + p.suffix.lower()
    if re.fullmatch(r"verified_labels_\w+\.csv", n):
        return f"verified/{n}"
    if m := re.fullmatch(r"gt_(\w+)\.csv", n):
        return f"gt_deliveries/{m[1]}.csv" if any(r.get("time_s") for r in csv.DictReader(open(p))) else None
    if re.fullmatch(r"role_corrections_\w+\.json", n):
        return f"role_corrections/{n}"
    if re.fullmatch(r"\w+_\d{7}\.json", n):
        return f"tracks_raw/{n}"
    return None


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    for p in sorted((p for p in src.rglob("*") if p.is_file()), key=lambda p: p.stat().st_mtime):
        t = target(p)
        if t is None:
            print("ignored", p.relative_to(src))
            continue
        q = dst / t
        if not q.exists() or q.read_bytes() != p.read_bytes():
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)
            print("imported", p.name, "->", t)


if __name__ == "__main__":
    main()
