#!/usr/bin/env python
"""Weak event labels for every delivery window of a match video.

Steps (per video):
  1. Segment (pass 1 of the pipeline): shots, views, delivery windows   -> $DATA/seg/<match>.json  (cached)
  2. Locate the score bug automatically and OCR it at the start of each window (state BEFORE the ball).
  3. Delta labels from consecutive OCR states: dBalls == 0 & dRuns >= 1 -> wide/no-ball; dRuns 4/6 -> four/six.
  4. If the match has a Cricsheet id: align windows to Cricsheet deliveries -> exact extras/boundary labels.
  5. Write $DATA/weak_labels/<match>.csv (one row per window) for human verification.

python scripts/autolabel_events.py --match eng_pak_t20i [--data $DATA] [--cricsheet $DATA/public/cricsheet]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cricketcv.config import load_config  # noqa: E402
from cricketcv.io.video import probe  # noqa: E402
from cricketcv.segmentation import cricsheet as cs  # noqa: E402
from cricketcv.segmentation.scorebug import ScoreBugOCR, locate_scorebug  # noqa: E402
from cricketcv.segmentation.shots import Shot  # noqa: E402
from cricketcv.segmentation.windows import Window  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def read_frame(cap, idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read()
    return f if ok else None


def segment_cached(video: Path, seg_path: Path, cfg):
    if seg_path.exists():
        j = json.loads(seg_path.read_text())
        return [Shot(**s) for s in j["shots"]], [Window(**w) for w in j["windows"]], j
    from cricketcv.pipeline import segment

    info = probe(video)
    shots, wins, stats = segment(str(video), cfg, info)
    j = {"video": str(video), "fps": info.fps, "n_frames": info.n_frames, "width": info.width,
         "height": info.height, "stats": stats, "shots": [s.to_dict() for s in shots],
         "windows": [w.to_dict() for w in wins]}
    seg_path.parent.mkdir(parents=True, exist_ok=True)
    seg_path.write_text(json.dumps(j))
    return shots, wins, j


def delta_label(prev, cur):
    """Label of the delivery between OCR state `prev` (before it) and `cur` (before the next one)."""
    if prev is None or cur is None:
        return "", ""
    dr, dw = cur[0] - prev[0], cur[1] - prev[1]
    db = None if (cur[2] is None or prev[2] is None) else cur[2] - prev[2]
    if dr < 0 or dw < 0 or (db is not None and not (0 <= db <= 1)):
        return "", "inconsistent"
    if dw == 1:
        return "wicket", f"dr={dr} dw={dw} db={db}"
    if db == 0 and dr >= 1:
        return "wide_or_noball", f"dr={dr} db=0"
    if db == 1 and dr == 6:
        return "boundary_six", "dr=6"
    if db == 1 and dr == 4:
        return "boundary_four", "dr=4"
    if db == 1:
        return "normal_or_legbye", f"dr={dr}"
    return "", f"dr={dr} db={db}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--cricsheet", type=Path)
    ap.add_argument("--config", default=str(ROOT / "configs" / "infer.yaml"))
    ap.add_argument("--no-ocr", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    src = {r["match_id"]: r for r in csv.DictReader(open(ROOT / "data" / "sources.csv"))}[a.match]
    video = a.data / "raw" / f"{a.match}.mp4"
    shots, wins, seg = segment_cached(video, a.data / "seg" / f"{a.match}.json", cfg)
    print(f"{a.match}: {len(shots)} shots, {len(wins)} windows, views={seg['stats'].get('views')}", flush=True)

    cap = cv2.VideoCapture(str(video))
    n = seg["n_frames"]
    sample = [read_frame(cap, int(i)) for i in np.linspace(0, n - 1, 200)]
    sample = [f for f in sample if f is not None]
    bug = locate_scorebug(sample)
    print("scorebug:", bug, flush=True)
    states = [None] * len(wins)
    raws = [""] * len(wins)
    if bug is not None and not a.no_ocr:
        ocr = ScoreBugOCR(gpu=not a.cpu, model_dir=None)
        x1, y1, x2, y2 = bug.as_tuple()
        for k, w in enumerate(wins):
            reads = []
            # several frames inside the FPV run-up (score bug shows the state before this ball)
            for f in np.linspace(w.start + 2, max(w.start + 3, w.fpv_end - 5), 4).astype(int):
                fr = read_frame(cap, int(f))
                if fr is None:
                    continue
                st = ocr.read(fr[y1:y2, x1:x2])
                if st is not None:
                    reads.append(st)
            if reads:
                key, cnt = Counter(r.key() for r in reads).most_common(1)[0]
                if cnt >= 2 or len(reads) == 1:
                    states[k] = key
                raws[k] = reads[0].raw
    # Cricsheet alignment
    cs_labels = [""] * len(wins)
    cs_ref = [""] * len(wins)
    cs_id = src.get("cricsheet_id") or ""
    cands = [c for c in (src.get("cricsheet_candidates") or "").split(";") if c] if not cs_id else [cs_id]
    if cands and a.cricsheet:
        # Several plausible Cricsheet matches (same teams/season): the true one is the one whose pre-delivery
        # (runs, wkts, balls) states agree with what we OCR'd off the broadcast.
        scored = []
        for cid in cands:
            path = next(a.cricsheet.rglob(f"{cid}.json"), None)
            if path is None:
                continue
            _, dels = cs.load_match(path)
            idx = cs.align(states, dels)
            scored.append((sum(i is not None for i in idx), cid, dels, idx))
        scored.sort(key=lambda x: -x[0])
        if scored:
            print("cricsheet candidates (aligned windows):", [(n, c) for n, c, _, _ in scored], flush=True)
            n1, cid, dels, idx = scored[0]
            n2 = scored[1][0] if len(scored) > 1 else 0
            ok = (n1 >= 1) if cs_id else (n1 >= 8 and n1 >= 1.5 * n2)
            if ok:
                for k, i in enumerate(idx):
                    if i is not None:
                        d = dels[i]
                        cs_labels[k] = d.label
                        cs_ref[k] = f"{cid} inn{d.innings + 1} {d.over}.{d.ball_in_over}"
                print(f"cricsheet {cid} aligned {n1}/{len(idx)}", flush=True)
            else:
                print(f"cricsheet: no confident match (best {n1}, runner-up {n2})", flush=True)
    out = a.data / "weak_labels" / f"{a.match}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fps = seg["fps"]
    with open(out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["match_id", "split", "delivery_id", "start_frame", "end_frame", "fpv_end", "start_s", "end_s",
                     "ocr_raw", "ocr_runs", "ocr_wkts", "ocr_balls", "delta_label", "delta_note", "cricsheet_label",
                     "cricsheet_ref", "weak_label", "scorebug_box"])
        for k, w in enumerate(wins):
            nxt = states[k + 1] if k + 1 < len(wins) else None
            dl, note = delta_label(states[k], nxt)
            weak = cs_labels[k] or {"wide_or_noball": "wide", "normal_or_legbye": "normal"}.get(dl, dl)
            st = states[k] or ("", "", "")
            wr.writerow([a.match, src["split"], w.delivery_id, w.start, w.end, w.fpv_end, round(w.start / fps, 2),
                         round(w.end / fps, 2), raws[k], *st, dl, note, cs_labels[k], cs_ref[k], weak,
                         "" if bug is None else "%d,%d,%d,%d" % bug.as_tuple()])
    print("wrote", out, Counter(r for r in cs_labels if r) or "(no cricsheet)", flush=True)


if __name__ == "__main__":
    main()
