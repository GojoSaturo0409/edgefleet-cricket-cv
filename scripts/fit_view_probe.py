#!/usr/bin/env python
"""Fit the DINOv2 view probe on data/labels/views.csv from cached frame features.

views.csv was made by clustering DINOv2 features of 7,800 frames (300 per train/val match), naming each cluster from
contact sheets, then labelling frames near the decision boundary one by one (label_source = cluster | frame). The
labelling was done by a vision-language model, not a human annotator. Test matches are not used.
View `fpv` = wide bowler's-end view; `replay` = tight zoom on the batter from the same end.

python scripts/fit_view_probe.py --features $DATA/view_embed.npz --out $WEIGHTS/view_probe.pt
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cricketcv import VIEWS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    split = {r["match_id"]: r["split"] for r in csv.DictReader(open(ROOT / "data/sources.csv"))}
    z = np.load(a.features, allow_pickle=True)
    at = {(m, int(f)): i for i, (m, f) in enumerate(zip(z["m"], z["fi"]))}
    rows = [r for r in csv.DictReader(open(ROOT / "data/labels/views.csv")) if (r["match_id"], int(r["frame"])) in at]
    X = z["X"][[at[r["match_id"], int(r["frame"])] for r in rows]].astype(np.float32)
    y = np.array([VIEWS.index(r["view"]) for r in rows])
    sp = np.array([split[r["match_id"]] for r in rows])
    w = np.array([3.0 if r["label_source"] == "frame" else 1.0 for r in rows])
    assert "test" not in sp
    tr, va = sp == "train", sp == "val"
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Z = (X - mu) / sd
    best = None
    for C in (0.0003, 0.001, 0.003, 0.01, 0.03):
        c = LogisticRegression(C=C, max_iter=3000).fit(Z[tr], y[tr], sample_weight=w[tr])
        p = c.predict(Z[va])
        f = f1_score(y[va], p, average="macro")
        print(f"C={C}: val macro-F1 {f:.3f}  fpv F1 {f1_score(y[va] == 0, p == 0):.3f}")
        if best is None or f > best[0]:
            best = (f, C, c, p)
    f, C, c, p = best
    rep = classification_report(y[va], p, labels=range(len(VIEWS)), target_names=VIEWS, output_dict=True, zero_division=0)
    print(classification_report(y[va], p, labels=range(len(VIEWS)), target_names=VIEWS, zero_division=0))
    torch.save({"W": c.coef_.astype(np.float32), "b": c.intercept_.astype(np.float32), "mu": mu, "sd": sd,
                "views": VIEWS, "backbone": "facebook/dinov2-small", "C": C}, a.out)
    (ROOT / "eval").mkdir(exist_ok=True)
    (ROOT / "eval/view_probe_metrics.json").write_text(json.dumps(
        {"C": C, "val_macro_f1": f, "labels": "model-assisted cluster labels, not human", "n_train": int(tr.sum()),
         "n_val": int(va.sum()), "report": rep}, indent=2))


if __name__ == "__main__":
    main()
