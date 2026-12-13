#!/usr/bin/env python
"""Late choice of the outcome system on VALIDATION (docs/DEVLOG.md, 13 Dec 16:05). Test is never read.

System = mean of the three seeds of a main round x (mean of the three umpire-signal seeds)^w, then the leg-bye second look by the mean
of another round above a threshold. Round pairs, w and threshold are compared leave-one-match-out: w and threshold come from the other
matches only. Reference: the type of system shipped at 16:30 (one main seed x pose^0.1 + look by r2x), averaged over its seeds.
A system passes if macro-F1 rises by >= 0.02, wide, four and six each drop by <= 0.02, and accuracy rises in >= 3 of the 5 matches.

python scripts/select_system.py --runs $RUNS --labels $DATA/labels/windows_all.csv --out $ROOT/models/system.json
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
from select_legbye import GRID, LB, f1s, load  # noqa: E402

WEIGHTS = (0.0, 0.1, 0.25, 0.35, 0.5, 0.7, 1.0)


def fuse(video: np.ndarray, pose: np.ndarray, w: float) -> np.ndarray:
    p = (video + 1e-4) * (pose + 1e-4) ** w   # = activity.outcome.weighted_lr
    return p / p.sum(1, keepdims=True)


def predict(video, pose, second, w, t) -> np.ndarray:
    q = fuse(video, pose, w).argmax(1)
    q[(q == 0) & (second[:, LB] > t)] = LB
    return q


def choose(video, pose, second, y, m, weights) -> tuple[float, float]:
    """Best macro-F1 on the rows m; ties: higher threshold, then lower weight."""
    return max(((w, t) for w in weights for t in GRID),
               key=lambda c: (round(f1s(y[m], predict(video[m], pose[m], second[m], *c)).mean(), 6), c[1], -c[0]))


def nested(video, pose, second, y, g, weights) -> np.ndarray:
    q = np.zeros(len(y), int)
    for match in np.unique(g):
        te = g == match
        q[te] = predict(video[te], pose[te], second[te], *choose(video, pose, second, y, ~te, weights))
    return q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--rounds", nargs="+", default=["main", "r2", "r2x", "r3x", "r3s", "r4x", "r5", "r7", "r8"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    Y = {(r["match_id"], r["delivery_id"]): OUTCOMES.index(r["label"]) for r in csv.DictReader(open(a.labels))
         if r["split"] == "val" and r["label"] in OUTCOMES and r["label_source"] != "unlabelled"}
    files = {k: sorted((a.runs / "video" / k).glob("seed*/pred_val.csv")) for k in a.rounds}
    P = {k: [load(p) for p in f] for k, f in files.items() if len(f) == 3}
    G = [load(p) for p in sorted((a.runs / "pose/main").glob("seed*/pred_val.csv"))]
    keys = [k for k in Y if all(k in p for v in [*P.values(), G] for p in v)]
    y, g = np.array([Y[k] for k in keys]), np.array([k[0] for k in keys])
    P = {r: np.array([[p[k] for k in keys] for p in v]) for r, v in P.items()}
    pose = np.array([[p[k] for k in keys] for p in G]).mean(0)
    print(f"{len(y)} val deliveries, rounds {list(P)}, not ready: {[r for r in a.rounds if r not in P]}")
    acc = lambda q: np.array([np.mean(q[g == m] == y[g == m]) for m in np.unique(g)])  # noqa: E731
    ref = [nested(v, pose, P["r2x"].mean(0), y, g, (0.1,)) for v in P["main"]]
    f0, a0 = np.mean([f1s(y, q) for q in ref], 0), np.mean([acc(q) for q in ref], 0)
    rows = []
    for m in P:
        if m in ("r5", "r8"):   # trained as a second look only
            continue
        for s in P:
            if s == "main":
                continue
            q = nested(P[m].mean(0), pose, P[s].mean(0), y, g, WEIGHTS)
            f, wins = f1s(y, q), int((acc(q) > a0 + 1e-9).sum())
            w, t = choose(P[m].mean(0), pose, P[s].mean(0), y, np.ones(len(y), bool), WEIGHTS)
            rows.append({"main": m, "look": s, "macro_f1": round(float(f.mean()), 4), "accuracy": round(float(np.mean(q == y)), 4),
                         "per_class": dict(zip(OUTCOMES, f.round(3).tolist())), "matches_won": wins, "pose_weight": w, "threshold": t,
                         "passes": bool(f.mean() >= f0.mean() + 0.02 and (f[[1, 3, 4]] >= f0[[1, 3, 4]] - 0.02).all() and wins >= 3)})
    rows.sort(key=lambda r: -r["macro_f1"])
    best = next((r for r in rows if r["passes"]), None)
    a.out.write_text(json.dumps({"reference": {"macro_f1": round(float(f0.mean()), 4), "per_class": dict(zip(OUTCOMES, f0.round(3).tolist()))},
                                 "chosen": best, "candidates": rows}, indent=2))
    print("reference", round(f0.mean(), 3), f0.round(2))
    for r in rows:
        print(r["macro_f1"], r["main"], "+", r["look"], list(r["per_class"].values()), f"w={r['pose_weight']} t={r['threshold']} won {r['matches_won']}/5",
              "PASS" if r["passes"] else "")


if __name__ == "__main__":
    main()
