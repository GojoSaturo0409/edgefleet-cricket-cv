#!/usr/bin/env python
"""Separate leg-bye test in matches that no model was trained on (split legbye_test).

Every leg bye of 16 West Indies matches, each paired with the nearest ball of the same innings that went for one run off the bat
(both lists come from Cricsheet). The time of each ball was found automatically by a vision model that could read the
scoreboard; a person then checked the 55 leg byes. Rules, fixed before any score was seen:
  * truth is the Cricsheet outcome, confirmed in the video: "leg_bye" = positive, "bat" = negative. "bye", "unsure" and "not_in_video" are left out and counted;
  * the full pipeline runs on its own delivery window for the ball. A ball with no window counts as not found;
  * reported: recall, false-alarm rate on the look-alike balls and their ranges (Wilson 95%), with and without the second stage.
Nothing is chosen on this set, and it is never pooled with the main test.

run   (GPU, one match):  eval_legbye_set.py run --csv leg_byes.csv --match 1433376 --data $D --out $O [overrides of configs/infer.yaml]
score (CPU):             eval_legbye_set.py score --csv leg_byes.csv --out $O --report eval/leg_bye_test.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def find_window(wins: list[tuple[int, float, float]], start: float, tol: float = 3.0) -> int | None:
    """Delivery id whose bowler's-end part [s, e] holds the start time (+-tol seconds); the closest start wins."""
    c = [(abs(s - start), d) for d, s, e in wins if s - tol <= start <= e]
    return min(c)[1] if c else None


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if not n:
        return [0.0, 1.0]
    p, d = k / n, 1 + z * z / n
    m, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((m - h) / d, 3), round((m + h) / d, 3)]


def run(a) -> None:
    import numpy as np

    from cricketcv import OUTCOMES
    from cricketcv.config import load_config
    from cricketcv.io.video import probe
    from cricketcv.pipeline import analyse, classify_windows
    from cricketcv.segmentation.shots import Shot
    from cricketcv.segmentation.windows import Window

    rows = [r for r in csv.DictReader(open(a.csv)) if r["cricsheet_id"] == a.match and r["start_s"]]
    m = f"lb_{a.match}"
    j = json.loads((a.data / "seg" / f"{m}.json").read_text())
    shots, wins = [Shot(**s) for s in j["shots"]], sorted((Window(**w) for w in j["windows"]), key=lambda w: w.start)
    nxt = {w.delivery_id: n.start for w, n in zip(wins, wins[1:])}
    spans = [(w.delivery_id, w.start / j["fps"], w.fpv_end / j["fps"]) for w in wins]
    ids = [find_window(spans, float(r["start_s"])) for r in rows]
    cfg = load_config(str(ROOT / "configs/infer.yaml"), a.overrides)
    video = str(a.data / "raw" / f"{m}.mp4")
    info, use = probe(video), [w for w in wins if w.delivery_id in set(ids)]
    cache = a.data / "pose_cache" / f"{m}.pkl"   # the models under test only change what happens after this
    if cache.exists():
        pose = pickle.loads(cache.read_bytes())
    else:
        cfg.detection.seek_gaps = True
        _, pose, _ = analyse(video, cfg, info, shots, use)
        cache.parent.mkdir(exist_ok=True)
        cache.write_bytes(pickle.dumps(pose))
    D = {d["delivery_id"]: d for d in classify_windows(cfg, info, use, pose, nxt)}
    out = []
    for r, i in zip(rows, ids):
        o = {k: r[k] for k in ("cricsheet_id", "innings", "ball", "expected", "seen")} | {"delivery_id": i}
        if i is not None:
            d = D[i]
            main_p = [d["stream_probs"]["video"][x] for x in OUTCOMES]
            # without the second stage a ball that reached it was "normal"
            o |= {"pred": d["outcome"], "pred_main": OUTCOMES[int(np.argmax(main_p))] if "leg_bye_stage" in d["stream_probs"] else d["outcome"],
                  "p_second": d["stream_probs"].get("leg_bye_stage"), "p_main": round(float(np.array(main_p)[OUTCOMES.index("leg_bye")]), 4)}
        out.append(o)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{m}.json").write_text(json.dumps(out, indent=1))
    print(m, len(rows), "balls,", sum(i is not None for i in ids), "with a window")


def score(a) -> None:
    R = [r for f in sorted(a.out.glob("lb_*.json")) for r in json.loads(f.read_text())]
    listed = list(csv.DictReader(open(a.csv)))
    rep = {"listed": len(listed), "timed": len(R), "seen": dict(Counter(r["seen"] for r in R)),
           "left_out": sum(r["seen"] not in ("leg_bye", "bat") for r in R)}
    P, N = [r for r in R if r["seen"] == "leg_bye"], [r for r in R if r["seen"] == "bat"]
    rep |= {"leg_byes": len(P), "look_alikes": len(N), "window_found": {"leg_byes": sum(r["delivery_id"] is not None for r in P),
                                                                     "look_alikes": sum(r["delivery_id"] is not None for r in N)}}
    for name, k in (("with_stage", "pred"), ("main_model_only", "pred_main")):
        tp, fp = sum(r.get(k) == "leg_bye" for r in P), sum(r.get(k) == "leg_bye" for r in N)
        rep[name] = {"found": tp, "recall": round(tp / max(len(P), 1), 3), "recall_95": wilson(tp, len(P)),
                     "false_alarms": fp, "false_alarm_rate": round(fp / max(len(N), 1), 3), "false_alarm_95": wilson(fp, len(N)),
                     "called_on_leg_byes": dict(Counter(r.get(k, "no window") for r in P))}
    a.report.parent.mkdir(exist_ok=True)
    a.report.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("run", "score"):
        q = sub.add_parser(c)
        q.add_argument("--csv", type=Path, required=True)
        q.add_argument("--out", type=Path, required=True)
        if c == "run":
            q.add_argument("--match", required=True)
            q.add_argument("--data", type=Path, required=True)
            q.add_argument("overrides", nargs="*")
        else:
            q.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    (run if a.cmd == "run" else score)(a)


if __name__ == "__main__":
    main()
