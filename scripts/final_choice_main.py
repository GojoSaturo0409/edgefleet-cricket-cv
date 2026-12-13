#!/usr/bin/env python
"""Should the later video models also vote in the main decision? Candidates and rule: docs/DEVLOG.md, 13 Dec 22:12. Test is never read.

Every candidate: mean of model groups x umpire signal^0.5, optional factor on "normal", then the shipped second look (r7, four shifted clips).
Thresholds and factors are chosen leaving one match out; the interval is a paired bootstrap over matches.

python scripts/final_choice_main.py --runs $RUNS --labels windows_all.csv --labels2 val2.csv --out final_choice_main.json [--r12 DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cricketcv import OUTCOMES  # noqa: E402
from select_legbye import LB, f1s, load  # noqa: E402
from select_system import fuse  # noqa: E402

GROUPS = {"main": ["main"], "main+r7": ["main", "r7"], "main+r3x+r7": ["main", "r3x", "r7"], "main+r7+r10": ["main", "r7", "r10"],
          "main+r12": ["main", "r12"], "main+r7+r12": ["main", "r7", "r12"]}
FACTORS = (0.35, 0.5, 0.7, 1.0, 1.4, 2.0)
THRESHOLDS = np.round(np.arange(0.2, 1.01, 0.05), 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    for x in ("runs", "labels", "labels2", "out"):
        ap.add_argument(f"--{x}", type=Path, required=True)
    ap.add_argument("--r12", type=Path)
    a = ap.parse_args()
    Y = {}
    for p, split in ((a.labels, "val"), (a.labels2, None)):
        for r in csv.DictReader(open(p)):
            if r["label"] in OUTCOMES and r["label_source"] != "unlabelled" and split in (None, r["split"]):
                Y[r["match_id"], r["delivery_id"]] = OUTCOMES.index(r["label"])
    one = lambda kind, r: [load(p.with_name("pred_val.csv")) | load(p) for p in sorted((a.runs / kind / r).glob("seed*/pred_val2.csv"))]  # noqa: E731
    four = lambda r: [load(p) for p in sorted((a.runs / "video" / r).glob("seed*/pred_phase_p?.csv"))]  # noqa: E731
    raw = {"main": one("video", "main"), "pose": one("pose", "main"), "r3x": one("video", "r3x"), "r7": four("r7"), "r10": four("r10")}
    look = [[load(p) for p in sorted((a.runs / "video" / "r7").glob(f"seed*/pred_phase_p{i}.csv"))] for i in range(4)]
    K = [k for k in Y if all(k in p for v in raw.values() for p in v)]
    P = {r: np.mean([[p[k] for k in K] for p in v], 0) for r, v in raw.items()}
    if a.r12:  # cross-fitted: a CPL match is scored only by models that did not train on it
        F = [load(p) for p in sorted(a.r12.glob("f*/seed*/pred_held_p?.csv"))]
        P["r12"] = np.array([np.mean([p[k] for p in F if k in p], 0) for k in K])
    y, g = np.array([Y[k] for k in K]), np.array([k[0] for k in K])
    second = np.max([np.mean([[p[k][LB] for k in K] for p in v], 0) for v in look], 0)
    new, M = np.char.startswith(g.astype(str), "cpl_"), np.unique(g)
    rng = np.random.default_rng(0)
    draws = np.array([np.bincount(rng.integers(0, len(M), len(M)), minlength=len(M)) for _ in range(2000)])   # how often each match is drawn

    def counts(q):
        """Per match and class: true positives, labels + calls. F1 of any set of matches follows from sums of these."""
        return np.array([[[((y == c) & (q == c) & (g == m)).sum(), ((y == c) & (g == m)).sum() + ((q == c) & (g == m)).sum()] for c in range(5)] for m in M], float)

    def macro(n):
        return (2 * n[..., 0] / np.maximum(n[..., 1], 1)).mean(-1)

    def decide(p, factor, t):
        q = (p * np.array([factor, 1, 1, 1, 1])).argmax(1)
        q[(q == 0) & (second > t)] = LB
        return q

    print(f"{len(y)} balls, {len(M)} matches")
    q0, rows = None, []
    for name, G in GROUPS.items():
        if not all(x in P for x in G):
            continue
        p = fuse(np.mean([P[x] for x in G], 0), P["pose"], 0.5)
        for tuned in (False, True):
            grid = [(f, t) for f in (FACTORS if tuned else (1.0,)) for t in THRESHOLDS]
            Q = [decide(p, *c) for c in grid]
            N = np.array([counts(q) for q in Q])
            best = lambda m: int(np.argmax(macro(N[:, m].sum(1)).round(6)))  # noqa: E731
            if q0 is None:  # the shipped system, as it is
                q0 = q = decide(p, 1.0, 0.5)
                c = (1.0, 0.5)
            else:
                q = q0.copy()
                for m in M:
                    q[g == m] = Q[best(M != m)][g == m]
                c = grid[best(np.ones(len(M), bool))]
            f, f0 = f1s(y, q), f1s(y, q0)
            d = macro(np.einsum("dm,mck->dck", draws, counts(q))) - macro(np.einsum("dm,mck->dck", draws, counts(q0)))
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append({"groups": G, "normal_factor": c[0], "tuned_factor": tuned, "threshold": float(c[1]), "macro_f1": round(float(f.mean()), 4),
                         "accuracy": round(float((q == y).mean()), 4), "per_class": dict(zip(OUTCOMES, f.round(3).tolist())),
                         "macro_f1_val": round(float(f1s(y[~new], q[~new]).mean()), 4), "macro_f1_new": round(float(f1s(y[new], q[new]).mean()), 4),
                         "leg_byes_found": int(((q == LB) & (y == LB)).sum()), "leg_bye_calls": int((q == LB).sum()), "gain": round(float(f.mean() - f0.mean()), 4),
                         "gain_95": [round(float(lo), 4), round(float(hi), 4)], "replaces": bool(lo > 0 and (f0 - f).max() <= 0.02)})
            print(json.dumps(rows[-1]))
    win = [r for r in rows if r["replaces"]]
    best = max(win, key=lambda r: r["macro_f1"]) if win else rows[0]
    print("CHOSEN", best["groups"], best["normal_factor"], best["threshold"])
    a.out.write_text(json.dumps({"rule": "docs/DEVLOG.md, 13 Dec 22:12", "balls": len(y), "matches": len(M), "candidates": rows, "chosen": best}, indent=2))


if __name__ == "__main__":
    main()
