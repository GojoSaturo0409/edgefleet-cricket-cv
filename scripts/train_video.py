#!/usr/bin/env python
"""Fine-tune VideoMAE-B (Kinetics-400) on delivery windows -> {normal, wide, leg_bye, boundary_four, boundary_six}.

Labels: CSV(s) with match_id, delivery_id, start_frame, end_frame, fpv_end, label (verified if available, else weak).
Splits come from data/sources.csv (by match). Clips are cached as uint8 .npy (score bug masked) in --cache.

  python scripts/train_video.py --labels $DATA/labels/windows.csv --data $DATA --out $RUNS/video/seed0 seed=0
  python scripts/train_video.py ... freeze_backbone=true      # frozen-feature fallback (linear/MLP head only)
  python scripts/train_video.py ... mask_scorebug=false       # leakage ablation

Writes best checkpoint (by val macro-F1), meta.json, and val/test predictions (probs per window) as CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omegaconf import OmegaConf  # noqa: E402

from cricketcv import OUTCOMES  # noqa: E402
from cricketcv.activity.video_model import load_frames, mask_resize, read_frames, sample_indices, to_tensor  # noqa: E402
from cricketcv.config import seed_everything  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = dict(seed=0, backbone="MCG-NJU/videomae-base-finetuned-kinetics", n_fpv=6, n_follow=10, size=224,
                epochs=20, batch=4, accum=4, lr=5e-5, head_lr=1e-3, layer_decay=0.75, weight_decay=0.05,
                label_smoothing=0.1, focal=0.0, warmup_epochs=2, mask_scorebug=True, freeze_backbone=False, workers=6,
                train_jitter_clips=3, patience=6, grad_ckpt=True, cache_only=False,
                epoch_samples=5000)  # windows drawn per epoch (class-balanced), at most the whole train set


def read_labels(paths: list[str]) -> list[dict]:
    split = {r["match_id"]: r["split"] for r in csv.DictReader(open(ROOT / "data" / "sources.csv"))}
    rows = []
    for p in paths:
        for r in csv.DictReader(open(p)):
            lab = r.get("label") or r.get("verified_label") or r.get("weak_label")
            if lab not in OUTCOMES:
                continue  # wicket / no_ball / not_delivery / unlabeled are excluded from the 5-class task
            r["label"] = lab
            r["split"] = split[r["match_id"]].replace("val2", "val")   # the second validation set is labelled in files of its own
            r["split"] = r.get("use_as") or r["split"]   # cross-fitting (crossfit_labels.py): half of val2 trains, the other half scores
            rows.append(r)
    return rows


class WindowDataset:
    def __init__(self, rows, data: Path, cache: Path, cfg, train: bool, boxes: dict):
        self.rows, self.data, self.cache, self.cfg, self.train, self.boxes = rows, data, cache, cfg, train, boxes
        self.cache.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.rows)

    def path(self, r, variant: int, masked: bool) -> Path:
        return self.cache / f"{r['match_id']}_{int(r['delivery_id']):04d}_{'m' if masked else 'u'}{variant}.npy"

    def indices(self, r, variant: int) -> np.ndarray:
        rng = np.random.default_rng(zlib.crc32(f"{r['match_id']}:{r['delivery_id']}:{variant}".encode())) if variant else None
        return sample_indices(int(r["start_frame"]), int(r["fpv_end"]), int(r["end_frame"]), self.cfg.n_fpv,
                              self.cfg.n_follow, rng)

    @staticmethod
    def save(f: Path, c: np.ndarray) -> None:
        tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npy")  # atomic: concurrent seed jobs share the cache
        np.save(tmp, c)
        os.replace(tmp, f)

    def cache_window(self, r, variants) -> None:
        """Decode a window once and store all its variants, with and without the score-bug mask."""
        todo = [v for v in variants if not (self.path(r, v, True).exists() and self.path(r, v, False).exists())]
        if not todo:
            return
        idx = {v: self.indices(r, v) for v in todo}
        uniq = np.unique(np.concatenate(list(idx.values())))
        frames = read_frames(self.data / "raw" / f"{r['match_id']}.mp4", uniq)
        for masked in (True, False):
            small = mask_resize(frames, self.boxes.get(r["match_id"]) if masked else None, self.cfg.size)
            for v in todo:
                if not self.path(r, v, masked).exists():
                    self.save(self.path(r, v, masked), small[np.searchsorted(uniq, idx[v])])

    def clip(self, r, variant: int) -> np.ndarray:
        f = self.path(r, variant, bool(self.cfg.mask_scorebug))
        for g in (f, self.path(r, 0, bool(self.cfg.mask_scorebug))):   # packed by scripts/pack_clips.py for slow disks
            if g.with_suffix(".jpg").exists():
                im = cv2.imread(str(g.with_suffix(".jpg")))[:, :, ::-1]
                return im.reshape(-1, self.cfg.size, self.cfg.size, 3).copy()
        if f.exists():
            return np.load(f)
        idx = self.indices(r, variant)
        box = self.boxes.get(r["match_id"]) if self.cfg.mask_scorebug else None
        c = load_frames(self.data / "raw" / f"{r['match_id']}.mp4", idx, box, self.cfg.size)
        self.save(f, c)
        return c

    def __getitem__(self, i):
        import torch

        r = self.rows[i]
        variant = int(np.random.randint(0, self.cfg.train_jitter_clips + 1)) if self.train else 0
        c = self.clip(r, variant)
        x = to_tensor(c)
        if self.train:  # spatial aug: random resized crop (mild) + colour jitter, same for all frames
            s = np.random.uniform(0.85, 1.0)
            H = x.shape[-1]
            h = int(H * s)
            y0, x0 = np.random.randint(0, H - h + 1, 2)
            x = torch.nn.functional.interpolate(x[:, :, y0:y0 + h, x0:x0 + h], size=(H, H), mode="bilinear",
                                                align_corners=False)
            x = x * np.random.uniform(0.85, 1.15) + np.random.uniform(-0.15, 0.15)
        return x, OUTCOMES.index(r["label"])


_DS: dict = {}


def _cache_one(job):
    s, i, vs = job
    try:
        _DS[s].cache_window(_DS[s].rows[i], vs)
    except Exception as e:  # one unreadable window must not kill the pre-pass
        print(f"cache fail {_DS[s].rows[i]['match_id']}:{_DS[s].rows[i]['delivery_id']}: {e}", flush=True)


def _cache_many(chunk):
    for job in chunk:
        _cache_one(job)


def layer_groups(model, cfg):
    """Layer-wise LR decay for the ViT encoder; head gets head_lr."""
    n_layers = model.config.num_hidden_layers
    groups = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("classifier") or name.startswith("fc_norm"):
            lr, depth = cfg.head_lr, None
        elif ".layer." in name:
            depth = int(name.split(".layer.")[1].split(".")[0]) + 1
            lr = cfg.lr * cfg.layer_decay ** (n_layers - depth)
        else:
            lr = cfg.lr * cfg.layer_decay ** (n_layers + 1)
        wd = 0.0 if p.ndim == 1 or "bias" in name else cfg.weight_decay
        groups.append({"params": [p], "lr": lr, "weight_decay": wd})
    return groups


def evaluate(model, loader, device):
    import torch

    model.eval()
    P, Y = [], []
    with torch.no_grad():
        for x, y in loader:
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(pixel_values=x.to(device)).logits.float()
            P.append(logits.cpu())
            Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def macro_f1(logits, y):
    from sklearn.metrics import f1_score

    return f1_score(y, logits.argmax(1), average="macro", labels=list(range(len(OUTCOMES))), zero_division=0)


def fit_temperature(logits, y):
    import torch

    t = torch.ones(1, requires_grad=True)
    L, Y = torch.tensor(logits), torch.tensor(y)
    opt = torch.optim.LBFGS([t], lr=0.05, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(L / t.clamp(min=0.05), Y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(t.clamp(min=0.05))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = OmegaConf.merge(OmegaConf.create(DEFAULTS), OmegaConf.from_dotlist(a.overrides))
    seed_everything(cfg.seed)
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from transformers import VideoMAEForVideoClassification

    rows = read_labels(a.labels)
    by = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    print({s: (len(v), dict(Counter(r["label"] for r in v))) for s, v in by.items()}, flush=True)
    boxes = {}
    for f in (a.data / "weak_labels").glob("*.csv"):
        for r in csv.DictReader(open(f)):
            if r.get("scorebug_box"):
                boxes[r["match_id"]] = tuple(int(v) for v in r["scorebug_box"].split(","))
                break
    cache = a.cache or a.data / "clip_cache"
    ds = {s: WindowDataset(by[s], a.data, cache, cfg, s == "train", boxes) for s in by}
    if cfg.cache_only:  # pre-pass: decode every clip variant once, in parallel, then exit
        from multiprocessing import Pool

        global _DS
        _DS = ds
        jobs = [(s, i, range(cfg.train_jitter_clips + 1) if s == "train" else [0]) for s in by
                for i in range(len(by[s]))]
        t0 = time.time()
        chunks = [jobs[i:i + 16] for i in range(0, len(jobs), 16)]  # neighbours: same match
        with Pool(cfg.workers, maxtasksperchild=4) as pool:  # recycled workers return decord's memory
            it = pool.imap_unordered(_cache_many, chunks)  # chunksize=1: only then does the iterator have a timeout
            for k in range(len(chunks)):
                # Pool waits forever for a worker the OOM killer took: the timeout turns that into a failed job
                # (retried by the autopilot; finished clips are kept)
                it.next(timeout=1200)
                if k % 10 == 0:
                    print(f"cached {min(16 * (k + 1), len(jobs))}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
        print(f"cache done: {len(jobs)} windows in {time.time() - t0:.0f}s", flush=True)
        return
    counts = Counter(r["label"] for r in by["train"])
    w_cls = {k: 1.0 / counts[k] for k in counts}
    sampler = WeightedRandomSampler([w_cls[r["label"]] for r in by["train"]], num_samples=min(len(by["train"]), cfg.epoch_samples),
                                    replacement=True)
    dl = DataLoader(ds["train"], cfg.batch, sampler=sampler, num_workers=cfg.workers, drop_last=True,
                    persistent_workers=True)
    dlv = DataLoader(ds["val"], cfg.batch * 2, num_workers=cfg.workers)
    dlt = DataLoader(ds["test"], cfg.batch * 2, num_workers=cfg.workers)

    device = "cuda:0"
    model = VideoMAEForVideoClassification.from_pretrained(
        cfg.backbone, num_labels=len(OUTCOMES), ignore_mismatched_sizes=True,
        id2label=dict(enumerate(OUTCOMES)), label2id={o: i for i, o in enumerate(OUTCOMES)})
    if cfg.grad_ckpt and not cfg.freeze_backbone:
        model.gradient_checkpointing_enable()
    if cfg.freeze_backbone:
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith("classifier") or n.startswith("fc_norm")
    model.to(device)
    opt = torch.optim.AdamW(layer_groups(model, cfg))
    base_lrs = [g["lr"] for g in opt.param_groups]
    steps_per_epoch = max(1, len(dl) // cfg.accum)
    total, warm = cfg.epochs * steps_per_epoch, cfg.warmup_epochs * steps_per_epoch
    # Class-balanced sampling already handles imbalance; keep CE unweighted + label smoothing.
    ce = torch.nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing, reduction="none")

    def crit(z, t):   # focal=gamma > 0: focal loss, clips the model already gets right count less
        w = (1 - torch.softmax(z, -1).gather(1, t[:, None])[:, 0]) ** cfg.focal if cfg.focal else 1.0
        return (w * ce(z, t)).mean()

    scaler = torch.cuda.amp.GradScaler()
    a.out.mkdir(parents=True, exist_ok=True)
    best, bad, step, hist = -1.0, 0, 0, []
    for ep in range(cfg.epochs):
        model.train()
        t0, tl = time.time(), 0.0
        for it, (x, y) in enumerate(dl):
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(pixel_values=x.to(device)).logits.float(), y.to(device)) / cfg.accum
            scaler.scale(loss).backward()
            tl += loss.item() * cfg.accum
            if (it + 1) % cfg.accum == 0:
                f = step / max(1, warm) if step < warm else 0.5 * (1 + np.cos(np.pi * (step - warm) / max(1, total - warm)))
                for g, lr in zip(opt.param_groups, base_lrs):
                    g["lr"] = lr * f
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1
        lv, yv = evaluate(model, dlv, device)
        f1 = macro_f1(lv, yv)
        hist.append({"epoch": ep, "train_loss": tl / max(1, len(dl)), "val_macro_f1": f1, "s": time.time() - t0})
        print(hist[-1], flush=True)
        if f1 > best:
            best, bad = f1, 0
            model.save_pretrained(a.out)
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model = VideoMAEForVideoClassification.from_pretrained(a.out).to(device)
    lv, yv = evaluate(model, dlv, device)
    T = fit_temperature(lv, yv)  # calibration on VAL only
    meta = {"labels": OUTCOMES, "n_fpv": cfg.n_fpv, "n_follow": cfg.n_follow, "size": cfg.size,
            "mask_scorebug": bool(cfg.mask_scorebug), "temperature": T, "best_val_macro_f1": best,
            "cfg": OmegaConf.to_container(cfg), "history": hist}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2))
    for s, loader in (("val", dlv), ("test", dlt)):
        lg, y = evaluate(model, loader, device)
        p = torch.softmax(torch.tensor(lg) / T, -1).numpy()
        with open(a.out / f"pred_{s}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["match_id", "delivery_id", "label", *[f"p_{o}" for o in OUTCOMES]])
            for r, pi in zip(by[s], p):
                w.writerow([r["match_id"], r["delivery_id"], r["label"], *np.round(pi, 5)])
        print(s, "macro-F1", macro_f1(lg, y), flush=True)


if __name__ == "__main__":
    main()
