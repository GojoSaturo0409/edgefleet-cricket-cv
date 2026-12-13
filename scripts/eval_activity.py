#!/usr/bin/env python
"""Fusion selection and training (on VAL) + activity evaluation (on TEST) + ablation table.

Inputs: per-window prediction CSVs from train_video.py (pred_{val,test}.csv, one dir per seed / variant) and
train_pose.py (pred_{val,test}.csv incl. rule-baseline columns).

Outputs (eval/):
  activity_metrics.json        5-class + 3-class metrics of the final fused model on test (+ ECE)
  activity_ablation.csv        C1, C2-rules, C2-learned, fused (+ unmasked C1 if given), mean ± std over seeds
  confusion_5class.png / confusion_3class.png
  fusion_selection.json        leave-one-match-out scores on val of every fusion rule, and the one chosen
  weights/fusion.joblib        the chosen rule (may be "video only" if the umpire stream does not help on val)

python scripts/eval_activity.py --video $RUNS/video/seed{0,1,2} --pose $RUNS/pose/seed{0,1,2} \
    [--video-unmasked $RUNS/video_unmasked/seed0] --out eval/
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cricketcv import OUTCOMES  # noqa: E402
from cricketcv.activity.outcome import LogFusion, leg_bye_stage, to_three_class, weighted_lr  # noqa: E402

# Fusion rules compared on val, simplest first (a later one must be strictly better to be chosen). The plain logistic
# regression is unweighted: class_weight="balanced" turned 11 val leg byes into ~120 leg-bye predictions.
RULES = {"video only": 0.0, "video x pose^0.1": 0.1, "video x pose^0.25": 0.25, "video x pose^0.5": 0.5,
         "logistic regression": None}
THREE = ["normal", "wide", "leg_bye", "boundary"]


def load(path: Path, prefix: str = "p_") -> dict:
    out = {}
    for r in csv.DictReader(open(path)):
        out[(r["match_id"], r["delivery_id"])] = (r["label"], np.array([float(r[f"{prefix}{o}"]) for o in OUTCOMES]))
    return out


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    e = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def metrics(probs: np.ndarray, labels: list[str]) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

    y = np.array([OUTCOMES.index(l) for l in labels])
    pred = probs.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(len(OUTCOMES)), zero_division=0)
    y3 = [THREE.index(to_three_class(OUTCOMES[i])) for i in y]
    p3 = [THREE.index(to_three_class(OUTCOMES[i])) for i in pred]
    P3, R3, F3, S3 = precision_recall_fscore_support(y3, p3, labels=range(4), zero_division=0)
    return {
        "n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=range(len(OUTCOMES)), zero_division=0)),
        "per_class": {o: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, o in enumerate(OUTCOMES)},
        "confusion": confusion_matrix(y, pred, labels=range(len(OUTCOMES))).tolist(),
        "ece": ece(probs, y),
        "three_class": {"macro_f1": float(np.mean(F3)), "accuracy": float(np.mean(np.array(y3) == np.array(p3))),
                        "per_class": {c: {"precision": float(P3[i]), "recall": float(R3[i]), "f1": float(F3[i]),
                                          "support": int(S3[i])} for i, c in enumerate(THREE)},
                        "confusion": confusion_matrix(y3, p3, labels=range(4)).tolist()},
    }


def fit_rule(w: float | None, X: np.ndarray, y: np.ndarray) -> LogFusion:
    from sklearn.linear_model import LogisticRegression

    return LogFusion(weighted_lr(w) if w is not None else
                     LogisticRegression(C=1.0, max_iter=3000).fit(np.log(X + 1e-4), y))


def val_scores(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    """Macro-F1 on val of each fusion rule, leave-one-match-out."""
    from sklearn.metrics import f1_score

    out = {}
    for name, w in RULES.items():
        pred = np.zeros(len(y), int)
        for g in np.unique(groups):
            m = groups == g
            pred[m] = fit_rule(w, X[~m], y[~m]).predict_proba(X[m]).argmax(1)
        out[name] = float(f1_score(y, pred, average="macro", labels=range(len(OUTCOMES)), zero_division=0))
    return out


def plot_cm(cm, names, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    norm = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", nargs="*", type=Path, default=[])
    ap.add_argument("--pose", nargs="*", type=Path, default=[])
    ap.add_argument("--video-unmasked", nargs="*", type=Path, default=[])
    ap.add_argument("--out", type=Path, default=Path("eval"))
    ap.add_argument("--fusion-out", type=Path, default=Path("weights/fusion.joblib"))
    ap.add_argument("--truth", type=Path, help="label table (build_labels.py); TEST is scored only on its "
                    "label_source=human rows, with those labels")
    ap.add_argument("--weak-test", action="store_true", help="provisional run: --truth supplies the human VAL labels "
                    "(fusion choice), TEST is still scored on weak labels")
    ap.add_argument("--leg-bye", type=Path, help="second-stage directory from select_legbye.py (meta.json + pred_test.csv)")
    a = ap.parse_args()
    truth, val_fix, kept = None, {}, None
    if a.truth:
        T = list(csv.DictReader(open(a.truth)))
        truth = {(r["match_id"], r["delivery_id"]): r["label"] for r in T
                 if r["split"] == "test" and r["label_source"] == "human" and r["label"] in OUTCOMES}
        hv = {(r["match_id"], r["delivery_id"]): r["label"] for r in T
              if r["split"] == "val" and r["label_source"] == "human"}
        val_fix = {k: v for k, v in hv.items() if v in OUTCOMES}
        kept = {(r["match_id"], r["delivery_id"]) for r in T if r["split"] == "val"}
        print(f"person-checked windows: test {len(truth)}, val {len(hv)}")
        if a.weak_test:
            truth = None
        elif not truth:
            sys.exit("no person-checked test windows in --truth")
    a.out.mkdir(parents=True, exist_ok=True)
    rows, final = [], None
    n_seeds = max(len(a.video), len(a.pose), 1)
    per_variant: dict[str, list[dict]] = {}
    fus = []   # per seed: val X, y, match ids; test X; test labels
    for k in range(n_seeds):
        V = {s: load(a.video[k] / f"pred_{s}.csv") for s in ("val", "test")} if k < len(a.video) else None
        P = {s: load(a.pose[k] / f"pred_{s}.csv") for s in ("val", "test")} if k < len(a.pose) else None
        R = {s: load(a.pose[k] / f"pred_{s}.csv", "rule_") for s in ("val", "test")} if P else None
        # Common test keys
        keys = {s: sorted(set.intersection(*[set(d[s]) for d in (V, P) if d])) for s in ("val", "test")}
        if truth is not None:
            keys["test"] = [kk for kk in keys["test"] if kk in truth]
        if a.weak_test and a.truth:   # unlabelled windows only carry predictions
            scored = {(r["match_id"], r["delivery_id"]) for r in T if r["label_source"] != "unlabelled"}
            keys["test"] = [kk for kk in keys["test"] if kk in scored]
        if kept is not None:
            # drop val windows a reviewer rejected (absent from the table) or moved out of the 5 classes
            keys["val"] = [kk for kk in keys["val"] if kk in kept and (kk not in hv or kk in val_fix)]
        lab = {s: [(V or P)[s][kk][0] for kk in keys[s]] for s in keys}
        lab["val"] = [val_fix.get(kk, l) for kk, l in zip(keys["val"], lab["val"])]
        if truth is not None:
            lab["test"] = [truth[kk] for kk in keys["test"]]
        variants = {}
        if V:
            variants["C1 video"] = np.stack([V["test"][kk][1] for kk in keys["test"]])
        if R:
            variants["C2 pose rules"] = np.stack([R["test"][kk][1] for kk in keys["test"]])
        if P:
            variants["C2 pose learned"] = np.stack([P["test"][kk][1] for kk in keys["test"]])
        if V and P:
            Xv = np.concatenate([np.stack([V["val"][kk][1] for kk in keys["val"]]),
                                 np.stack([P["val"][kk][1] for kk in keys["val"]])], 1)
            yv = np.array([OUTCOMES.index(l) for l in lab["val"]])
            Xt = np.concatenate([variants["C1 video"], variants["C2 pose learned"]], 1)
            fus.append((Xv, yv, np.array([kk[0] for kk in keys["val"]]), Xt, lab["test"], keys["test"]))
        if k < len(a.video_unmasked):
            U = load(a.video_unmasked[k] / "pred_test.csv")
            ku = [kk for kk in keys["test"] if kk in U]
            if ku:
                variants["C1 video, score bug NOT masked"] = (np.stack([U[kk][1] for kk in ku]),
                                                                    [truth[kk] if truth else U[kk][0] for kk in ku])
        for name, v in variants.items():
            probs, labels = (v if isinstance(v, tuple) else (v, lab["test"]))
            per_variant.setdefault(name, []).append(metrics(probs, labels))
        if k == 0:
            best_name = list(variants)[0]
            final = (best_name, metrics(variants[best_name] if not isinstance(variants[best_name], tuple)
                                        else variants[best_name][0], lab["test"]))
    if fus:
        import joblib

        per_seed = [val_scores(X, y, g) for X, y, g, *_ in fus]
        cv = {n: float(np.mean([s[n] for s in per_seed])) for n in RULES}
        chosen = max(cv, key=cv.get)   # ties: the first, i.e. the simplest
        (a.out / "fusion_selection.json").write_text(json.dumps(
            {"chosen": chosen, "val_macro_f1_leave_one_match_out": cv, "seeds": len(fus)}, indent=2))
        print("fusion:", chosen, {n: round(v, 3) for n, v in cv.items()}, flush=True)
        second = None
        if a.leg_bye and (a.leg_bye / "meta.json").exists():
            T2 = json.loads((a.leg_bye / "meta.json").read_text())["threshold"]
            second = {kk: p[OUTCOMES.index("leg_bye")] for kk, (_, p) in load(a.leg_bye / "pred_test.csv").items()}
        for k, (X, y, _, Xt, lt, kt) in enumerate(fus):
            for n, w in RULES.items():
                if n == "video only":
                    continue   # = the C1 row
                m = metrics(fit_rule(w, X, y).predict_proba(Xt), lt)
                per_variant.setdefault(f"C1+C2 {n}", []).append(m)
                if k == 0 and n == chosen:
                    final = (f"C1+C2 {n}", m)
            if second is not None:
                base = fit_rule(RULES[chosen], X, y).predict_proba(Xt)
                m = metrics(np.stack([leg_bye_stage(p, second[kk], T2) for p, kk in zip(base, kt)]), lt)
                per_variant.setdefault("final: chosen fusion + leg-bye stage", []).append(m)
                if k == 0:
                    final = (f"C1+C2 {chosen} + leg-bye stage", m)
        a.fusion_out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(fit_rule(RULES[chosen], *fus[0][:2]), a.fusion_out)
    for name, ms in per_variant.items():
        f5 = [m["macro_f1"] for m in ms]
        f3 = [m["three_class"]["macro_f1"] for m in ms]
        rows.append({"variant": name, "seeds": len(ms), "macro_f1_5": f"{np.mean(f5):.3f} ± {np.std(f5):.3f}",
                     "macro_f1_3": f"{np.mean(f3):.3f} ± {np.std(f3):.3f}",
                     "accuracy": f"{np.mean([m['accuracy'] for m in ms]):.3f}",
                     "ece": f"{np.mean([m['ece'] for m in ms]):.3f}", "n_test": ms[0]["n"]})
    with open(a.out / "activity_ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if final:
        name, m = final
        (a.out / "activity_metrics.json").write_text(json.dumps({"model": name, "split": "test",
             "test_labels": "person-checked, model suggestions shown" if truth is not None else "PROVISIONAL: weak labels, do not report", **m}, indent=2))
        plot_cm(m["confusion"], OUTCOMES, a.out / "confusion_5class.png", f"{name} — test (5-class)")
        plot_cm(m["three_class"]["confusion"], THREE, a.out / "confusion_3class.png", f"{name} — test (3-class)")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
