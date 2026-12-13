#!/usr/bin/env python
"""Annotation samples that match the demo videos: per demo, its slice of frames.jsonl / frames.csv and its deliveries.

Frame numbers and times are those of the full match video (demos.json gives the cut); with run_starts_at_s, of the clip that starts there.
python scripts/make_samples.py --runs $RUNS/infer_test/final --demos samples/videos/demos.json --out samples/annotations
"""
import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--demos", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--legbye-run", type=Path, help="as in make_demos.py")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, d in json.loads(a.demos.read_text()).items():
        if name == "demo_full_over":  # same format, much larger
            continue
        run = a.legbye_run if a.legbye_run and d["match"] == a.legbye_run.name else a.runs / d["match"]
        s, e = d["start_s"], d["end_s"]
        with open(run / "frames.jsonl") as f, open(a.out / f"{name}.frames.jsonl", "w") as g:
            for line in f:
                t = json.loads(line)["time_s"]
                if t > e:
                    break
                if t >= s:
                    g.write(line)
        with open(run / "frames.csv") as f, open(a.out / f"{name}.frames.csv", "w", newline="") as g:
            r = csv.DictReader(f)
            w = csv.DictWriter(g, fieldnames=r.fieldnames)
            w.writeheader()
            w.writerows(x for x in r if s <= float(x["time_s"]) <= e)
        ev = json.loads((run / "events.json").read_text())
        ev["deliveries"] = [x for x in ev["deliveries"] if x["start_s"] < e and x["end_s"] > s]
        ev["shots"] = [x for x in ev["shots"] if x["start"] / ev["fps"] < e and x["end"] / ev["fps"] > s]
        ev.pop("config", None)
        (a.out / f"{name}.events.json").write_text(json.dumps(ev, indent=2))
        print(name, "ok")


if __name__ == "__main__":
    main()
