#!/usr/bin/env python
"""Publish the system chosen by select_system.py and score it on TEST. Run once, after the choice is fixed.

Writes <models>/{videomae_outcome/seed*, pose_gru/seed*, leg_bye_final/seed*, fusion_final.joblib} and, in --out,
activity_metrics.json, the confusion matrices and two extra rows of activity_ablation.csv.

python scripts/ship_system.py --runs $RUNS --system $ROOT/models/system.json --truth $DATA/labels/windows.csv --models $ROOT/models --out eval
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cricketcv import OUTCOMES  # noqa: E402
from cricketcv.activity.outcome import LogFusion, leg_bye_stage, weighted_lr  # noqa: E402
from eval_activity import THREE, metrics, plot_cm  # noqa: E402
from select_legbye import LB, load  # noqa: E402


def copy_half(src: list[Path], dst: Path, meta: dict) -> None:
    name = {d: f"seed{i}" for i, d in enumerate(src)}   # two rounds can be averaged
    import torch
    from safetensors.torch import load_file, save_file

    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    for d in src:
        (dst / name[d]).mkdir()
        for f in ("config.json", "meta.json"):
            shutil.copy(d / f, dst / name[d] / f)
        w = {k: (v.to(torch.float16) if v.is_floating_point() else v).contiguous() for k, v in load_file(d / "model.safetensors").items()}
        save_file(w, dst / name[d] / "model.safetensors", metadata={"format": "pt"})
    (dst / "meta.json").write_text(json.dumps(meta, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    for x in ("runs", "system", "truth", "models", "out"):
        ap.add_argument(f"--{x}", type=Path, required=True)
    a = ap.parse_args()
    c = json.loads(a.system.read_text())["chosen"]
    if not c:
        sys.exit("no candidate passed the rule: keep the current system")
    import joblib

    seeds = lambda kind, r: sorted(p.parent for p in (a.runs / kind / r).glob("seed*/pred_test.csv"))  # noqa: E731
    V, G = seeds("video", c["main"]), seeds("pose", "main")
    S = [d for r in c["look"].split("@")[0].split("+") for d in seeds("video", r)]
    assert len(V) == len(G) == 3 and len(S) in (3, 6)
    copy_half(V, a.models / "videomae_outcome", {"round": c["main"], "extend_clip": c["main"][-1] in "xs7"})
    copy_half(S, a.models / "leg_bye_final", {"round": c["look"], "threshold": c["threshold"], "corrects": c.get("corrects", ["normal"]), "extend_clip": c["look"] != "r2", **({"phases": [0.125, 0.375, 0.625, 0.875]} if "@4" in c["look"] else {}),
                                                  "max_s": 12.0, "votes": bool(c.get("look_votes")), "val": c})
    W = seeds("video", c["vote"]) if c.get("vote") else []   # another group of models in the main decision
    if W:
        assert len(W) == 3
        copy_half(W, a.models / "videomae_vote", {"round": c["vote"], "extend_clip": c["vote"][-1] in "xs7"})
    shutil.rmtree(a.models / "pose_gru", ignore_errors=True)
    for d in G:
        (a.models / "pose_gru" / d.name).mkdir(parents=True)
        for f in ("pose_gru.pt", "meta.json"):
            shutil.copy(d / f, a.models / "pose_gru" / d.name / f)
    fusion = LogFusion(weighted_lr(c["pose_weight"], c.get("normal_factor", 1.0)))
    joblib.dump(fusion, a.models / "fusion_final.joblib")

    truth = {(r["match_id"], r["delivery_id"]): r["label"] for r in csv.DictReader(open(a.truth))
             if r["split"] == "test" and r["label_source"] == "human" and r["label"] in OUTCOMES}
    P = [[load(d / "pred_test.csv") for d in x] for x in (V, G, W) if x]
    # second look: one clip per ball, or four shifted clips (@4, pred_testphase_p*.csv from phase_clips.py + predict_clips.py)
    L = [[load(d / f"pred_testphase_p{i}.csv") for d in S] for i in range(4)] if "@4" in c["look"] else [[load(d / "pred_test.csv") for d in S]]
    K = sorted(set(truth).intersection(*(p for x in P + L for p in x)))
    print(f"{len(K)} of {len(truth)} person-checked test deliveries")
    lab = [truth[k] for k in K]
    v, g, *rest = (np.array([[p[k] for k in K] for p in x]).mean(0) for x in P)
    s = np.max([np.mean([[p[k][LB] for k in K] for p in x], 0) for x in L], 0)
    vote = [v, *rest] + ([np.mean([[p[k] for k in K] for x in L for p in x], 0)] if c.get("look_votes") else [])
    avg = fusion.predict_proba(np.concatenate([np.mean(vote, 0), g], 1))
    look = lambda b: np.stack([leg_bye_stage(p, q, c["threshold"], tuple(c.get("corrects", ["normal"]))) for p, q in zip(b, s)])  # noqa: E731
    rows = {"averaged models x umpire signal": avg, "shipped: averaged models + leg-bye stage": look(avg)}
    with open(a.out / "activity_ablation.csv", "a", newline="") as f:
        for n, p in rows.items():
            m = metrics(p, lab)
            csv.writer(f).writerow([n, 1, f"{m['macro_f1']:.3f}", f"{m['three_class']['macro_f1']:.3f}", f"{m['accuracy']:.3f}", f"{m['ece']:.3f}", m["n"]])
            print(n, round(m["macro_f1"], 4), {o: round(x["f1"], 3) for o, x in m["per_class"].items()}, "acc", round(m["accuracy"], 4),
                  "| 3-class", round(m["three_class"]["macro_f1"], 4), round(m["three_class"]["accuracy"], 4), "ece", round(m["ece"], 4))
    name = f"mean of {3 * len(vote)} models ({' + '.join([c['main']] + [c[x] for x in ('vote', 'look') if c.get(x) and (x == 'vote' or c.get('look_votes'))])}) x umpire signal^{c['pose_weight']} + leg-bye stage ({c['look']})"
    (a.out / "activity_metrics.json").write_text(json.dumps({"model": name, "split": "test",
        "test_labels": "person-checked, model suggestions shown", **m}, indent=2))
    plot_cm(m["confusion"], OUTCOMES, a.out / "confusion_5class.png", "shipped system, test (5-class)")
    plot_cm(m["three_class"]["confusion"], THREE, a.out / "confusion_3class.png", "shipped system, test (3-class)")
    shutil.copy(a.system, a.out / "system_selection.json")


if __name__ == "__main__":
    main()
