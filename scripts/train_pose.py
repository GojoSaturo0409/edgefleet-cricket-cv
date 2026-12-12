#!/usr/bin/env python
"""Learned umpire-signal classifier (C2-learned): BiGRU + temporal max-pool over normalised keypoint sequences.

Gesture classes = pose_rules.GESTURES. Window outcome labels map to gestures (normal -> none, four -> four, ...).
Stage 1 (optional): pretrain on SNOW single images (length-1 sequences: six / wide / no_ball / out / none).
Stage 2: fine-tune on our window sequences (split by match). Max-pooling over time makes it multiple-instance:
the window label only says a signal happens *somewhere* in the follow-up.

python scripts/train_pose.py --data $DATA --labels $DATA/labels/windows.csv --out $RUNS/pose/seed0 seed=0
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omegaconf import OmegaConf  # noqa: E402

from cricketcv import OUTCOMES  # noqa: E402
from cricketcv.activity.pose_rules import GESTURES, classify_sequence  # noqa: E402
from cricketcv.activity.outcome import gesture_to_outcome_probs  # noqa: E402
from cricketcv.activity.pose_model import D_IN, build_model, feats  # noqa: E402
from cricketcv.config import seed_everything  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT2G = {"normal": "none", "wide": "wide", "leg_bye": "leg_bye", "boundary_four": "four", "boundary_six": "six"}
DEFAULTS = dict(seed=0, hidden=128, layers=2, dropout=0.3, epochs=60, pre_epochs=30, lr=2e-3, batch=32,
                max_len=96, patience=12, aug_noise=0.03,
                pose_stride=3)  # = extract_pose_sequences --stride = configs/infer.yaml activity.pose_stride


def pad(batch, max_len):
    import torch

    T = min(max(len(x) for x, _ in batch), max_len)
    X = np.zeros((len(batch), T, batch[0][0].shape[1]), np.float32)
    M = np.zeros((len(batch), T), bool)
    for i, (x, _) in enumerate(batch):
        x = x[:T]
        X[i, :len(x)] = x
        M[i, :len(x)] = True
    return torch.tensor(X), torch.tensor(M), torch.tensor([y for _, y in batch])


def class_weights(cnt: Counter):
    """Inverse-square-root frequency, mean 1 over the classes present; exactly 0 for absent ones. An absent class must
    not get a weight: with label smoothing its (large) weight alone would push every prediction towards it."""
    import torch

    w = torch.tensor([cnt[k] ** -0.5 if cnt.get(k) else 0.0 for k in range(len(GESTURES))])
    return w / w.sum() * (w > 0).sum()


def run_epochs(model, train, val, cfg, epochs, device, out_path):
    import torch

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-2)
    cnt = Counter(y for _, y in train)
    w = class_weights(cnt).to(device)
    crit = torch.nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    best, bad = -1, 0
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(len(train))
        for b in range(0, len(perm), cfg.batch):
            batch = [train[i] for i in perm[b:b + cfg.batch]]
            batch = [(x + np.random.normal(0, cfg.aug_noise, x.shape).astype(np.float32), y) for x, y in batch]
            X, M, Y = pad(batch, cfg.max_len)
            loss = crit(model(X.to(device), M.to(device)), Y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        f1 = score(model, val, cfg, device)[0] if val else 0.0
        if f1 > best:
            best, bad = f1, 0
            torch.save(model.state_dict(), out_path)
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(torch.load(out_path))
    return best


def predict(model, data, cfg, device):
    import torch

    model.eval()
    P = []
    with torch.no_grad():
        for b in range(0, len(data), 64):
            X, M, _ = pad(data[b:b + 64], cfg.max_len)
            P.append(torch.softmax(model(X.to(device), M.to(device)), -1).cpu().numpy())
    return np.concatenate(P) if P else np.zeros((0, len(GESTURES)))


def score(model, data, cfg, device):
    from sklearn.metrics import f1_score

    P = predict(model, data, cfg, device)
    y = [d[1] for d in data]
    return f1_score(y, P.argmax(1), average="macro", zero_division=0), P


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = OmegaConf.merge(OmegaConf.create(DEFAULTS), OmegaConf.from_dotlist(a.overrides))
    seed_everything(cfg.seed)
    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    split = {r["match_id"]: r["split"] for r in csv.DictReader(open(ROOT / "data" / "sources.csv"))}
    rows = {s: [] for s in ("train", "val", "test")}
    for p in a.labels:
        for r in csv.DictReader(open(p)):
            lab = r.get("label") or r.get("verified_label") or r.get("weak_label")
            f = a.data / "pose_seq" / f"{r['match_id']}_{int(r['delivery_id']):04d}.npz"
            if lab not in OUT2G or not f.exists():
                continue
            kp = np.load(f)["kp"]
            if len(kp) == 0:
                kp = np.zeros((1, 17, 3), np.float32)
            rows[split[r["match_id"]]].append((feats(kp), GESTURES.index(OUT2G[lab]), r, kp))
    data = {s: [(x, y) for x, y, _, _ in v] for s, v in rows.items()}
    print({s: dict(Counter(GESTURES[y] for _, y in v)) for s, v in data.items()}, flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    fps_cache: dict[str, float] = {}

    def seq_fps(match: str) -> float:  # keypoints are sampled every `pose_stride` frames of the broadcast
        if match not in fps_cache:
            sp = a.data / "seg" / f"{match}.json"
            fps = json.loads(sp.read_text())["fps"] if sp.exists() else 25.0
            fps_cache[match] = fps / cfg.pose_stride
        return fps_cache[match]
    d_in = D_IN
    model = build_model(cfg, d_in).to(device)
    res = {}
    snow = sorted((a.data / "pose_seq_snow").glob("*.npz"))
    if snow and cfg.pre_epochs:
        pre = [(feats(np.load(f)["kp"]), GESTURES.index(str(np.load(f)["label"]))) for f in snow]
        tr = [p for p, f in zip(pre, snow) if f.name.startswith("train")]
        te = [p for p, f in zip(pre, snow) if f.name.startswith("test")]
        res["snow_pretrain_test_macro_f1"] = run_epochs(model, tr, te, cfg, cfg.pre_epochs, device,
                                                        a.out / "pre.pt")
        print("SNOW pretrain:", res, flush=True)
    res["val_macro_f1_gesture"] = run_epochs(model, data["train"], data["val"], cfg, cfg.epochs, device,
                                             a.out / "pose_gru.pt")
    # Outputs per window: learned probs (mapped to OUTCOMES) and the rule baseline, for fusion & ablation.
    for s in ("val", "test"):
        P = predict(model, data[s], cfg, device)
        with open(a.out / f"pred_{s}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["match_id", "delivery_id", "label", *[f"p_{o}" for o in OUTCOMES],
                        *[f"rule_{o}" for o in OUTCOMES]])
            for (x, y, r, kp), p in zip(rows[s], P):
                po = gesture_to_outcome_probs(p)
                seq = [k if np.any(k) else None for k in kp]
                gp, _ = classify_sequence(seq, fps=seq_fps(r["match_id"]))
                pr = gesture_to_outcome_probs(gp)
                w.writerow([r["match_id"], r["delivery_id"], r.get("label") or r.get("verified_label") or
                            r.get("weak_label"), *np.round(po, 5), *np.round(pr, 5)])
    (a.out / "meta.json").write_text(json.dumps({"cfg": OmegaConf.to_container(cfg), "results": res,
                                                 "gestures": GESTURES, "d_in": d_in}, indent=2))
    print(res, flush=True)


if __name__ == "__main__":
    main()
