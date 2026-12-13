#!/usr/bin/env python
"""Last choice of the leg-bye second look, on val + the second validation set (docs/DEVLOG.md, 13 Dec 18:45 and 19:25). Test is never read.

The main decision is the shipped one for every candidate (mean of the three main models x umpire signal^0.5), so candidates differ only in
which "normal" balls become leg byes. Their threshold is chosen leaving one match out; the shipped system keeps its fixed threshold.
A candidate replaces it if macro-F1 rises with a 95% interval above zero (paired bootstrap over matches) and no class loses more than 0.02.

python scripts/final_choice_val2.py --runs $RUNS --labels windows_all.csv --labels2 val2.csv --out system.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cricketcv import OUTCOMES  # noqa: E402
from select_legbye import GRID, LB, f1s, load  # noqa: E402
from select_system import fuse  # noqa: E402

W, T0 = 0.5, 0.5
LOOKS = ("r2x", "r7", "r3x", "r2x+r7", "r10", "r7@4", "r10@4", "r7+r10@4")   # @4: highest of four shifted clips


def flip(base, score, t):
    q = base.copy()
    q[(q == 0) & (score > t)] = LB
    return q


def pick(base, score, y, m) -> float:
    return max(GRID, key=lambda t: (round(float(f1s(y[m], flip(base[m], score[m], t)).mean()), 6), t))


def main() -> None:
    ap = argparse.ArgumentParser()
    for x in ("runs", "labels", "labels2", "out"):
        ap.add_argument(f"--{x}", type=Path, required=True)
    a = ap.parse_args()
    Y = {}
    for p, split in ((a.labels, "val"), (a.labels2, None)):
        for r in csv.DictReader(open(p)):
            if r["label"] in OUTCOMES and r["label_source"] != "unlabelled" and split in (None, r["split"]):
                Y[r["match_id"], r["delivery_id"]] = OUTCOMES.index(r["label"])

    def preds(kind, r):
        S = sorted((a.runs / kind / r).glob("seed*/pred_val2.csv"))
        if len(S) != 3:
            return None
        return [load(p.with_name("pred_val.csv")) | load(p) for p in S]

    raw = {"main": preds("video", "main"), "pose": preds("pose", "main")} | {r: preds("video", r) for r in {x for k in LOOKS for x in k.split("@")[0].split("+")}}
    raw = {k: v for k, v in raw.items() if v}
    K = [k for k in Y if all(k in p for v in raw.values() for p in v)]
    y, g = np.array([Y[k] for k in K]), np.array([k[0] for k in K])
    P = {r: np.array([[p[k] for k in K] for p in v]).mean(0) for r, v in raw.items()}
    new = np.char.startswith(g.astype(str), "cpl_")
    base = fuse(P["main"], P["pose"], W).argmax(1)
    score = {}
    for look in LOOKS:
        R = look.split("@")[0].split("+")
        if not all(r in P for r in R):
            continue
        if "@" not in look:
            score[look] = np.mean([P[r][:, LB] for r in R], 0)
        elif all(len(sorted((a.runs / "video" / r).glob("seed*/pred_phase_p3.csv"))) == 3 for r in R):
            F = [[[load(s) for s in sorted((a.runs / "video" / r).glob(f"seed*/pred_phase_p{i}.csv"))] for r in R] for i in range(4)]
            score[look] = np.max([np.mean([[p[k][LB] for k in K] for m in f for p in m], 0) for f in F], 0)
    M, rng = np.unique(g), np.random.default_rng(0)
    draws = [np.concatenate([np.flatnonzero(g == m) for m in rng.choice(M, len(M))]) for _ in range(2000)]
    print(f"{len(y)} balls, {len(M)} matches, leg byes: val {((y == LB) & ~new).sum()}, new {((y == LB) & new).sum()}; not ready: {[k for k in LOOKS if k not in score]}")
    q0, rows = flip(base, score["r2x"], T0), []

    def row(name, q, t):
        f = f1s(y, q)
        d = np.array([f1s(y[i], q[i]).mean() - f1s(y[i], q0[i]).mean() for i in draws])
        lo, hi = np.percentile(d, [2.5, 97.5])
        s = score.get(name)
        r = {"main": "main", "look": name, "pose_weight": W, "threshold": t, "macro_f1": round(float(f.mean()), 4), "accuracy": round(float((q == y).mean()), 4),
             "per_class": dict(zip(OUTCOMES, f.round(3).tolist())), "macro_f1_val": round(float(f1s(y[~new], q[~new]).mean()), 4),
             "macro_f1_new": round(float(f1s(y[new], q[new]).mean()), 4), "leg_byes_found": int(((q == LB) & (y == LB)).sum()), "leg_bye_calls": int((q == LB).sum()),
             "leg_bye_ap": None if s is None else round(float(average_precision_score(y == LB, s)), 3), "gain": round(float(f.mean() - f1s(y, q0).mean()), 4),
             "gain_95": [round(float(lo), 4), round(float(hi), 4)], "replaces": bool(lo > 0 and (f1s(y, q0) - f).max() <= 0.02)}
        rows.append(r)
        print(r)

    row("none", base, 1.0)
    row("r2x", q0, T0)
    for k, s in score.items():
        if k == "r2x":
            continue
        q = base.copy()
        for m in M:
            te = g == m
            q[te] = flip(base[te], s[te], pick(base, s, y, ~te))
        row(k, q, pick(base, s, y, np.ones(len(y), bool)))
    win = [r for r in rows if r["replaces"] and r["look"] not in ("none", "r2x")]
    best = max(win, key=lambda r: r["macro_f1"]) if win else rows[1]
    print("CHOSEN", best["look"], best["threshold"])
    a.out.write_text(json.dumps({"rule": "docs/DEVLOG.md, 13 Dec 18:45", "balls": len(y), "matches": len(M), "leg_byes": int((y == LB).sum()),
                                 "candidates": rows, "chosen": best}, indent=2))


if __name__ == "__main__":
    main()
