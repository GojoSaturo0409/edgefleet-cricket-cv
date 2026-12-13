#!/usr/bin/env python
"""Replace $RUNS/{video,pose}/main by another training round if that round is better on VALIDATION (test is never read).

Score = mean over seeds of the macro-F1 on the val windows both rounds predicted, with the current val labels.
The mean gain must be at least --min-gain (about the spread between round-1 seeds): a tie keeps the current round.
Guardrail: the mean F1 of normal, wide, four and six may not drop by more than --max-drop (leg_bye, 14 val clips, is too noisy).
Each stream is decided on its own; the replaced round is kept as <stream>/before_<new>. Result: $RUNS/promotion.json
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cricketcv import OUTCOMES  # noqa: E402


def load(d: Path) -> list[dict]:
    return [{(r["match_id"], r["delivery_id"]): int(np.argmax([float(r[f"p_{o}"]) for o in OUTCOMES]))
             for r in csv.DictReader(open(p))} for p in sorted(d.glob("seed*/pred_val.csv"))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--new", default="r2")
    ap.add_argument("--min-gain", type=float, default=0.02)
    ap.add_argument("--max-drop", type=float, default=0.02)
    a = ap.parse_args()
    y = {(r["match_id"], r["delivery_id"]): OUTCOMES.index(r["label"]) for r in csv.DictReader(open(a.labels))
         if r["split"] == "val" and r["label"] in OUTCOMES}
    res = {}
    for s in ("video", "pose"):
        old, new = load(a.runs / s / "main"), load(a.runs / s / a.new)
        if len(old) != 3 or len(new) != 3:
            res[s] = {"promoted": False, "why": f"seeds finished: main {len(old)}, {a.new} {len(new)}"}
            continue
        K = sorted(set(y).intersection(*old, *new))
        t = [y[k] for k in K]
        f = np.array([[f1_score(t, [p[k] for k in K], average=None, labels=range(len(OUTCOMES)), zero_division=0) for p in P]
                      for P in (old, new)])  # round x seed x class
        macro, cls = f.mean(2), f.mean(1)
        hurt = [o for o, d in zip(OUTCOMES, cls[0] - cls[1]) if o != "leg_bye" and d > a.max_drop]
        up = bool(macro[1].mean() - macro[0].mean() >= a.min_gain and not hurt)
        res[s] = {"promoted": up, "n_val": len(K), "main": macro[0].tolist(), a.new: macro[1].tolist(), "dropped_too_much": hurt,
                  "per_class": {o: {"main": float(cls[0][i]), a.new: float(cls[1][i])} for i, o in enumerate(OUTCOMES)}}
        if up:
            (a.runs / s / "main").rename(a.runs / s / f"before_{a.new}")
            (a.runs / s / a.new).rename(a.runs / s / "main")
    (a.runs / "promotion.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
