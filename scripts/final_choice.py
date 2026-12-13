"""Paired bootstrap over val matches: does a candidate beat the default system (docs/DEVLOG.md, 13 Dec 18:29)?"""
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
from select_legbye import f1s, load  # noqa: E402
from select_system import WEIGHTS, nested  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    for x in ("runs", "labels", "system", "out"):
        ap.add_argument(f"--{x}", type=Path, required=True)
    ap.add_argument("--default", nargs=2, default=["main", "r2x"])
    a = ap.parse_args()
    S = json.loads(a.system.read_text())
    Y = {(r["match_id"], r["delivery_id"]): OUTCOMES.index(r["label"]) for r in csv.DictReader(open(a.labels))
         if r["split"] == "val" and r["label"] in OUTCOMES and r["label_source"] != "unlabelled"}
    rounds = sorted({c[k] for c in S["candidates"] for k in ("main", "look")})
    P = {k: [load(p) for p in sorted((a.runs / "video" / k).glob("seed*/pred_val.csv"))] for k in rounds}
    G = [load(p) for p in sorted((a.runs / "pose/main").glob("seed*/pred_val.csv"))]
    K = [k for k in Y if all(k in p for v in [*P.values(), G] for p in v)]
    y, g = np.array([Y[k] for k in K]), np.array([k[0] for k in K])
    P = {r: np.array([[p[k] for k in K] for p in v]).mean(0) for r, v in P.items()}
    pose = np.array([[p[k] for k in K] for p in G]).mean(0)
    q0 = nested(P[a.default[0]], pose, P[a.default[1]], y, g, WEIGHTS)
    M, rng, rep = np.unique(g), np.random.default_rng(0), []
    draws = [np.concatenate([np.flatnonzero(g == m) for m in rng.choice(M, len(M))]) for _ in range(2000)]
    for c in S["candidates"]:
        if not c["passes"] or [c["main"], c["look"]] == a.default:
            continue
        q = nested(P[c["main"]], pose, P[c["look"]], y, g, WEIGHTS)
        d = np.array([f1s(y[i], q[i]).mean() - f1s(y[i], q0[i]).mean() for i in draws])
        lo, hi = np.percentile(d, [2.5, 97.5])
        rep.append({"main": c["main"], "look": c["look"], "macro_f1": c["macro_f1"], "gain": round(float(f1s(y, q).mean() - f1s(y, q0).mean()), 4),
                    "gain_95": [round(float(lo), 4), round(float(hi), 4)], "replaces_default": bool(lo > 0)})
        print(rep[-1])
    win = next((r for r in rep if r["replaces_default"]), None)
    pick = [win["main"], win["look"]] if win else a.default
    S["default"], S["bootstrap"] = a.default, rep
    S["chosen"] = next(c for c in S["candidates"] if [c["main"], c["look"]] == pick)
    print("CHOSEN", S["chosen"])
    a.out.write_text(json.dumps(S, indent=2))


if __name__ == "__main__":
    main()
