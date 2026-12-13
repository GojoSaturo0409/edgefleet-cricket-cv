#!/usr/bin/env python
"""Most confident wrong outcomes on person-checked TEST deliveries -> eval/failure_cases/*.jpg + README.md.

Each image shows four moments of the delivery. The explanations come from eval/failure_notes.csv, written after looking at the frames.
python scripts/failure_cases.py --data $DATA --runs $RUNS/infer_test/final [--n 10]
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    truth = {(r["match_id"], int(r["start_frame"])): r["label"]
             for r in csv.DictReader(open(a.data / "labels/windows.csv"))
             if r["split"] == "test" and r["label_source"] == "human"}
    bad = []
    for p in sorted(a.runs.glob("*/events.json")):
        for d in json.loads(p.read_text())["deliveries"]:
            t = truth.get((p.parent.name, d["start_frame"]))
            if t and t != d["outcome"] and t not in ("wicket", "no_ball"):
                bad.append((d["outcome_conf"], p.parent.name, d, t))
    bad.sort(key=lambda x: -x[0])
    notes = {(r["match_id"], int(r["start_s"])): r["why"] for r in csv.DictReader(open(ROOT / "eval/failure_notes.csv"))}
    out = ROOT / "eval/failure_cases"
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Failure cases", "", "| image | match | truth | predicted | confidence | why |", "|---|---|---|---|---|---|"]
    for k, (conf, m, d, t) in enumerate(bad[: a.n], 1):
        cap, tiles = cv2.VideoCapture(str(a.data / "raw" / f"{m}.mp4")), []
        for f in np.linspace(d["start_frame"] + 10, d["end_frame"] - 10, 4).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, im = cap.read()
            tiles.append(cv2.resize(im, (480, 270)) if ok else np.zeros((270, 480, 3), np.uint8))
        name = f"{k:02d}_{t}_as_{d['outcome']}.jpg"
        cv2.imwrite(str(out / name), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
        lines.append(f"| [{name}]({name}) | {m} at {d['start_s']:.0f} s | {t} | {d['outcome']} | {conf:.2f} | "
                     f"{notes.get((m, round(d['start_s'])), 'TODO')} |")
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print(f"{len(bad)} errors on verified test deliveries, {min(len(bad), a.n)} exported")


if __name__ == "__main__":
    main()
