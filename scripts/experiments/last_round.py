#!/usr/bin/env python
"""Last leg-bye round: compare the candidates of docs/DEVLOG.md (13 Dec, 21:58) with the shipped system on the validation balls.

Threshold chosen leave-one-match-out, interval from a paired bootstrap over matches.
last_round.py BALLS.csv R12_DIR LATE_DIR    BALLS.csv: one row per ball with label, main call and the four r7 scores
R12_DIR/f<k>/seed<s>/pred_held_p<0-3>.csv   LATE_DIR/seed<s>/pred_late_l<0-1>.csv"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

O = ["normal", "wide", "leg_bye", "boundary_four", "boundary_six"]
L = list(csv.DictReader(open(sys.argv[1])))
R12, LATE = Path(sys.argv[2]), Path(sys.argv[3])
key = [(r["match"], int(r["id"])) for r in L]
y, m = (np.array([O.index(r[c]) for r in L]) for c in ("label", "main"))
g = np.array([r["match"] for r in L])
G = sorted(set(g))
T = np.round(np.arange(.1, 1.01, .05), 2)


def load(files):
    """Mean leg-bye probability per ball over all the files that hold it."""
    d = defaultdict(list)
    for f in files:
        for r in csv.DictReader(open(f)):
            d[r["match_id"], int(r["delivery_id"])].append(float(r["p_leg_bye"]))
    return np.array([np.mean(d[k]) if k in d else np.nan for k in key])


def f1(y, p):
    return np.array([2 * ((y == c) & (p == c)).sum() / max(1, (y == c).sum() + (p == c).sum()) for c in range(5)])


def call(s, t, four):
    p = m.copy()
    p[((m == 0) | (four & (m == 3))) & (s > t)] = 2
    return p


def lomo(s, four):
    P = [call(s, t, four) for t in T]
    out = m.copy()
    for h in G:
        k = g != h
        out[~k] = P[int(np.argmax([f1(y[k], p[k]).mean() for p in P]))][~k]
    return out, T[int(np.argmax([f1(y, p).mean() for p in P]))]


r7 = np.array([[float(r[f"r7_{i}"]) for i in range(4)] for r in L]).max(1)
C = {"r7@4": r7}
if len(list(R12.glob("f*/seed*/pred_held_p*.csv"))) >= 16:
    q = np.array([load(sorted(R12.glob(f"f*/seed*/pred_held_p{i}.csv"))) for i in range(4)])
    assert not np.isnan(q).any(), f"{np.isnan(q).any(0).sum()} balls without an r12 score"
    C |= {"r12@4": q.max(0), "r7@4 + r12@4": (r7 + q.max(0)) / 2}
if len(list(LATE.glob("seed*/pred_late_l*.csv"))) >= 6:
    late = np.array([load(sorted(LATE.glob(f"seed*/pred_late_l{i}.csv"))) for i in range(2)])
    print("balls with a late clip:", (~np.isnan(late[0])).sum())
    C["r7@4 with late"] = np.maximum(r7, np.nan_to_num(late).max(0))
base = call(r7, .5, False)
B0 = f1(y, base)
rng = np.random.default_rng(0)
B = [np.concatenate([np.flatnonzero(g == h) for h in rng.choice(G, len(G))]) for _ in range(2000)]
print(f"shipped: macro-F1 {B0.mean():.4f}, leg bye F1 {B0[2]:.3f}, {((y == 2) & (base == 2)).sum()} found of {(y == 2).sum()}, {(base == 2).sum()} calls")
for n, s in C.items():
    for four in (False, True):
        if n == "r7@4" and not four:
            continue
        p, t = lomo(s, four)
        F = f1(y, p)
        d = [f1(y[b], p[b]).mean() - f1(y[b], base[b]).mean() for b in B]
        lo, hi = np.percentile(d, [2.5, 97.5])
        ok = lo > 0 and (F - B0).min() >= -.02
        print(f"{n:16s}{'normal+four' if four else 'normal':12s} macro-F1 {F.mean():.4f} leg bye F1 {F[2]:.3f} found {((y == 2) & (p == 2)).sum()} of {(p == 2).sum()} calls, "
              f"gain {F.mean() - B0.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] threshold {t} {'PASSES' if ok else 'does not pass'}")
