#!/usr/bin/env python
"""Second-generation role labels for the detector's train and val images (test images are never touched).

The first labels came from pitch geometry alone. On 60% of the images no pitch was found and every person became
"other"; elsewhere the bowler often became "umpire". Here a small classifier is fitted on hand-marked people
(data/labels/role_boxes_model.csv: marked by a vision-language model from contact sheets, 'unsure' where a role cannot be told):
DINOv2 features of the person crop + where the person stands relative to the others -> logistic regression.
It is scored leave-one-match-out on train and on the marked val images, then relabels all train and val images, with one
striker, one non-striker, one wicketkeeper and at most two umpires per image. Hand marks override it on their images.
The old labels are kept in labels_v1/.

python scripts/relabel_roles.py --data $DATA
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cricketcv import ROLES  # noqa: E402
from cricketcv.roles.assign import assign_frame  # noqa: E402
from cricketcv.segmentation.view_probe import DinoFeatures  # noqa: E402


def layout(b: np.ndarray) -> np.ndarray:
    """Position of each person (normalised cx cy w h boxes) in the frame and relative to the other people."""
    cx, foot, w, h = b[:, 0], b[:, 1] + b[:, 3] / 2, b[:, 2], b[:, 3]
    big = h >= 0.4 * np.partition(h, -min(3, len(h)))[-min(3, len(h))]   # ignores spectators and far fielders
    mx, lo, hi = np.median(cx[big]), foot[big].min(), foot[big].max()
    out = []
    for i in range(len(b)):
        o = np.arange(len(b)) != i
        near = np.abs(cx[o] - cx[i]) + np.abs(foot[o] - foot[i]) if o.any() else np.array([2.0])
        j = np.flatnonzero(o)[near.argmin()] if o.any() else i
        out.append([cx[i], foot[i], w[i], h[i], w[i] / h[i], abs(cx[i] - mx), cx[i] - mx,
                    (foot[i] - lo) / max(hi - lo, 0.05), h[i] / h.max(), foot[i] >= 0.99, foot[i] - h[i] <= 0.01,
                    big.sum(), len(b), (foot[o & big] > foot[i]).sum(), (foot[o & big] < foot[i]).sum(),
                    cx[j] - cx[i], foot[j] - foot[i], h[j] / h[i]])
    return np.asarray(out, float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    a = ap.parse_args()
    P = a.data / "persons"
    old = P / "labels_v1"
    if not old.exists():
        shutil.copytree(P / "labels", old)
    hand = defaultdict(dict)
    for r in csv.DictReader(open(ROOT / "data/labels/role_boxes_model.csv")):
        hand[r["image"]][int(r["box"])] = r["role"]
    cache = P / "role_feats.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        X, keys = z["X"], [tuple(k) for k in z["keys"]]
    else:
        dino, X, keys = DinoFeatures(), [], []
        for s in ("train", "val"):
            for f in sorted((old / s).glob("*.txt")):
                b = np.array([list(map(float, x.split())) for x in f.read_text().splitlines() if x.strip()])
                if not len(b):
                    continue
                im = cv2.imread(str(P / "images" / s / f"{f.stem}.jpg"))
                H, W = im.shape[:2]
                crops = []
                for cx, cy, w, h in b[:, 1:]:
                    r = 0.6 * max(w * W, h * H)          # square crop with some context around the person
                    x1, y1 = int(max(cx * W - r, 0)), int(max(cy * H - r, 0))
                    crops.append(im[y1:max(int(cy * H + r), y1 + 2), x1:max(int(cx * W + r), x1 + 2)])
                fe = np.concatenate([dino(crops[k:k + 64]) for k in range(0, len(crops), 64)])
                X.append(np.concatenate([fe, layout(b[:, 1:])], 1))
                keys += [(s, f.stem, str(i)) for i in range(len(b))]
        X = np.concatenate(X)
        np.savez(cache, X=X, keys=np.array(keys))
    y = np.array([ROLES.index(v) if (v := hand.get(k[1], {}).get(int(k[2]))) in ROLES else -1 for k in keys])
    split = np.array([k[0] for k in keys])
    match = np.array([k[1].rsplit("_", 1)[0] for k in keys])
    img = np.array([k[1] for k in keys])
    v1 = {}
    for s, n in {(k[0], k[1]) for k in keys}:
        v1[n] = [int(x.split()[0]) for x in (old / s / f"{n}.txt").read_text().splitlines() if x.strip()]
    y_old = np.array([v1[k[1]][int(k[2])] for k in keys])

    def assign(prob: np.ndarray, who: np.ndarray) -> np.ndarray:
        out = np.zeros(len(prob), int)
        for n in np.unique(who):
            m = who == n
            out[m] = assign_frame(prob[m])[0]
        return out

    def fit(m: np.ndarray, c: float):
        return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, class_weight="balanced")).fit(X[m], y[m])

    tr, has = split == "train", y >= 0
    marked = np.isin(img, list(hand))
    best = (0.0, None, None)
    for c in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 1e-1):
        pr = np.zeros(len(y), int)
        for g in np.unique(match[tr]):
            te = marked & (match == g)
            pr[te] = assign(fit(tr & has & (match != g), c).predict_proba(X[te]), img[te])
        f = f1_score(y[tr & has], pr[tr & has], average="macro")
        print(f"C={c}: leave-one-match-out macro-F1 {f:.3f}", flush=True)
        if f > best[0]:
            best = (f, c, pr)
    f, c, pr = best
    print(f"old geometry labels on the same train boxes: {f1_score(y[tr & has], y_old[tr & has], average='macro'):.3f}")
    model = fit(tr & has, c)
    va = marked & ~tr
    p_val = np.zeros(len(y), int)
    p_val[va] = assign(model.predict_proba(X[va]), img[va])
    va &= has
    rep = {"C": c, "n_train_boxes": int((tr & has).sum()), "n_val_boxes": int(va.sum()), "lomo_macro_f1": f,
           "val_macro_f1": f1_score(y[va], p_val[va], average="macro"),
           "val_macro_f1_old_labels": f1_score(y[va], y_old[va], average="macro")}
    print(json.dumps(rep, indent=2))
    print("VAL, new labels\n", classification_report(y[va], p_val[va], target_names=ROLES, digits=3))
    print("VAL, old labels\n", classification_report(y[va], y_old[va], target_names=ROLES, digits=3))

    prob = model.predict_proba(X)
    prob[has] = 1e-4                                    # hand marks win (val marks label val images only)
    prob[has, y[has]] = 1.0
    new = assign(prob, img)
    new[has] = y[has]
    lab = defaultdict(list)
    for k, r in zip(keys, new):
        lab[k[0], k[1]].append(int(r))
    for (s, n), rs in lab.items():
        rows = [x.split() for x in (old / s / f"{n}.txt").read_text().splitlines() if x.strip()]
        (P / "labels" / s / f"{n}.txt").write_text("".join(f"{r} {' '.join(x[1:])}\n" for r, x in zip(rs, rows)))
    for c_ in (P / "labels").glob("*.cache"):
        c_.unlink()
    for s in ("train", "val"):
        m = split == s
        print(s, "old", dict(zip(ROLES, np.bincount(y_old[m], minlength=5).tolist())),
              "new", dict(zip(ROLES, np.bincount(new[m], minlength=5).tolist())))
    (P / "relabel_report.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
