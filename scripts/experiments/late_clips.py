#!/usr/bin/env python
"""Clips for umpire signals shown late: 6 frames of the bowler's-end shot as usual, then 10 frames from 10 to 18 s after the start
(not past the next ball). Balls whose next ball starts before 13 s get none. One packed JPEG per phase: <match>_<id>_l<k>.jpg.
Experiment: results in docs/DEVLOG.md (13 Dec, 22:00).   late_clips.py LABELS.csv RAW_DIR WEAK_DIR OUT WORKERS"""
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from cricketcv.activity.video_model import mask_resize, read_frames

L, RAW, WEAK, OUT, N = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5])


def seg(a, b, n, ph):
    e = np.linspace(a, b, n + 1)
    return (e[:-1] + (e[1:] - e[:-1]) * ph).astype(int)


def one(job):
    rows, box = job
    for r, nxt in rows:
        s, fe = int(r["start_frame"]), int(r["fpv_end"])
        fps = (int(r["end_frame"]) - s) / (float(r["end_s"]) - float(r["start_s"]))
        end = min(s + 18 * fps, nxt if nxt else 1e12)
        if end < s + 13 * fps:
            continue
        idx = [np.concatenate([seg(s, fe, 6, p), seg(s + 10 * fps, end, 10, p)]) for p in (.25, .75)]
        try:
            u = np.unique(np.concatenate(idx))
            c = mask_resize(read_frames(RAW / f"{r['match_id']}.mp4", u), box)
        except Exception as e:  # a ball at the very end of the video
            print("skip", r["match_id"], r["delivery_id"], e, flush=True)
            continue
        for k, i in enumerate(idx):
            x = c[np.searchsorted(u, i)]
            cv2.imwrite(str(OUT / f"{r['match_id']}_{int(r['delivery_id']):04d}_l{k}.jpg"), x.reshape(-1, x.shape[2], 3)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    by = {}
    for r in csv.DictReader(open(L)):
        by.setdefault(r["match_id"], []).append(r)
    jobs = []
    for m, R in by.items():
        R.sort(key=lambda r: int(r["start_frame"]))
        box = next((tuple(int(v) for v in x["scorebug_box"].split(",")) for x in csv.DictReader(open(WEAK / f"{m}.csv")) if x.get("scorebug_box")), None)
        P = [(r, int(n["start_frame"]) if n else None) for r, n in zip(R, R[1:] + [None]) if r["split"].startswith("val")]
        jobs += [(P[i:i + 12], box) for i in range(0, len(P), 12)]
    with Pool(N) as p:
        for i, _ in enumerate(p.imap_unordered(one, jobs)):
            if i % 30 == 0:
                print(i, len(jobs), flush=True)
    print("LATE DONE", flush=True)
