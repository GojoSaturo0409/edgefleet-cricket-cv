#!/usr/bin/env python
"""Choose the leg-bye second stage on VALIDATION (test is never read for the choice) -> <out>/{meta.json, seed*/, pred_test.csv}.

The main model decides first. A delivery it calls normal becomes leg_bye if the second stage (mean of the candidate's seeds)
gives leg_bye more than a threshold; nothing else can change (cricketcv.activity.outcome.leg_bye_stage).
Candidates are training rounds under $RUNS/video. Score: macro-F1 on val with the threshold chosen leave-one-match-out,
averaged over the three main seeds. Rule, fixed before the longer-clip rounds were trained: the best candidate ships only
if macro-F1 rises by >= 0.02 and normal F1 drops by <= 0.02. Otherwise <out> is removed and the stage is off.

python scripts/select_legbye.py --runs $RUNS --labels $DATA/labels/windows_all.csv --candidates r2 r2x --out $ROOT/models/leg_bye
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cricketcv import OUTCOMES  # noqa: E402
from cricketcv.activity.outcome import leg_bye_stage  # noqa: E402

GRID = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 1.0)   # 1.0 = never flips
LB = OUTCOMES.index("leg_bye")
FIELDS = [f"p_{o}" for o in OUTCOMES]


def load(p: Path) -> dict:
    return {(r["match_id"], r["delivery_id"]): np.array([float(r[f]) for f in FIELDS]) for r in csv.DictReader(open(p))}


def f1s(y, q):
    return f1_score(y, q, average=None, labels=range(len(OUTCOMES)), zero_division=0)


def apply(base: np.ndarray, second: np.ndarray, t: float) -> np.ndarray:
    return np.array([int(np.argmax(leg_bye_stage(p, s, t))) for p, s in zip(base, second)])


def pick(bases, second, y, m) -> float:
    """Threshold with the best mean macro-F1 over the main seeds; ties go to the highest (fewest flips)."""
    return max(GRID, key=lambda t: (round(float(np.mean([f1s(y[m], apply(b[m], second[m], t)).mean() for b in bases])), 6), t))


def evaluate(bases, second, y, g) -> dict:
    qs = [np.zeros(len(y), int) for _ in bases]
    for match in np.unique(g):
        te = g == match
        t = pick(bases, second, y, ~te)
        for q, b in zip(qs, bases):
            q[te] = apply(b[te], second[te], t)
    f = np.mean([f1s(y, q) for q in qs], 0)
    f0 = np.mean([f1s(y, b.argmax(1)) for b in bases], 0)
    return {"macro_f1_before": float(f0.mean()), "macro_f1": float(f.mean()),
            "per_class_before": dict(zip(OUTCOMES, f0.round(4).tolist())), "per_class": dict(zip(OUTCOMES, f.round(4).tolist())),
            "leg_byes_found_mean": float(np.mean([((q == LB) & (y == LB)).sum() for q in qs])),
            "leg_bye_calls_mean": float(np.mean([(q == LB).sum() for q in qs])), "leg_byes": int((y == LB).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--pose-weight", type=float, default=0.1, help="fusion exponent of the umpire stream (fusion_selection.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--min-gain", type=float, default=0.02)
    ap.add_argument("--max-drop", type=float, default=0.02)
    a = ap.parse_args()
    Y = {(r["match_id"], r["delivery_id"]): OUTCOMES.index(r["label"]) for r in csv.DictReader(open(a.labels))
         if r["split"] == "val" and r["label"] in OUTCOMES and r.get("label_source") != "unlabelled"}
    seeds = lambda d: sorted(p.parent for p in d.glob("seed*/pred_val.csv"))  # noqa: E731
    V = [load(d / "pred_val.csv") for d in seeds(a.runs / "video/main")]
    P = [load(d / "pred_val.csv") for d in seeds(a.runs / "pose/main")]
    res, best = {}, None
    for c in a.candidates:
        S = seeds(a.runs / "video" / c)
        if len(S) < 3:
            res[c] = {"skipped": f"{len(S)} of 3 seeds finished"}
            continue
        C = [load(d / "pred_val.csv") for d in S]
        K = sorted(set(Y).intersection(*V, *P, *C))
        y, g = np.array([Y[k] for k in K]), np.array([k[0] for k in K])
        bases = [np.stack([v[k] * p[k] ** a.pose_weight for k in K]) for v, p in zip(V, P)]
        bases = [b / b.sum(1, keepdims=True) for b in bases]
        second = np.mean([[p[k][LB] for k in K] for p in C], 0)
        r = {"n_val": len(K), **evaluate(bases, second, y, g), "threshold": pick(bases, second, y, np.ones(len(y), bool))}
        r["passes"] = bool(r["macro_f1"] - r["macro_f1_before"] >= a.min_gain and r["threshold"] < 1
                           and r["per_class_before"]["normal"] - r["per_class"]["normal"] <= a.max_drop)
        res[c] = r
        if r["passes"] and (best is None or r["macro_f1"] > res[best]["macro_f1"]):
            best = c
    out = {"chosen": best, "rule": f"gain >= {a.min_gain}, normal drop <= {a.max_drop}", "candidates": res}
    if a.report:
        a.report.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    shutil.rmtree(a.out, ignore_errors=True)
    if best is None:
        return
    import torch
    from safetensors.torch import load_file, save_file

    a.out.mkdir(parents=True)
    S = seeds(a.runs / "video" / best)
    for d in S:
        (a.out / d.name).mkdir()
        for f in ("config.json", "meta.json"):
            shutil.copy(d / f, a.out / d.name / f)
        w = {k: (v.to(torch.float16) if v.is_floating_point() else v).contiguous() for k, v in load_file(d / "model.safetensors").items()}
        save_file(w, a.out / d.name / "model.safetensors", metadata={"format": "pt"})
    (a.out / "meta.json").write_text(json.dumps({"round": best, "threshold": res[best]["threshold"], "extend_clip": best.endswith("x"),
                                                 "val": res[best]}, indent=2))
    T = [load(d / "pred_test.csv") for d in S]
    with open(a.out / "pred_test.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["match_id", "delivery_id", "label", *FIELDS])
        for k in sorted(set.intersection(*map(set, T))):
            w.writerow([*k, "", *np.mean([t[k] for t in T], 0).round(5)])


if __name__ == "__main__":
    main()
