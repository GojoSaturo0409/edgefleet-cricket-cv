"""Learned umpire-signal classifier (C2-learned): features, network and inference wrapper.

Shared by scripts/train_pose.py and the pipeline so both always build the same features and network.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cricketcv.activity.pose_rules import GESTURES

D_IN = 17 * 3 + 4


def feats(kp: np.ndarray) -> np.ndarray:
    """(T,17,3) -> (T, 17*3 + 4): xy, conf, + simple angles (wrist heights vs shoulders)."""
    xy = kp[..., :2]
    extra = np.stack([xy[:, 9, 1] - xy[:, 5, 1], xy[:, 10, 1] - xy[:, 6, 1],
                      np.abs(xy[:, 9, 0] - xy[:, 10, 0]), xy[:, 13, 1] - xy[:, 14, 1]], -1)
    return np.concatenate([kp.reshape(len(kp), -1), extra], -1).astype(np.float32)


def build_model(cfg, d_in: int = D_IN):
    import torch.nn as nn
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(d_in, cfg.hidden), nn.ReLU(), nn.Dropout(cfg.dropout))
            self.gru = nn.GRU(cfg.hidden, cfg.hidden, cfg.layers, batch_first=True, bidirectional=True,
                              dropout=cfg.dropout)
            self.head = nn.Linear(2 * cfg.hidden, len(GESTURES))

        def forward(self, x, mask):
            # Packed: otherwise the backward pass also runs over the padding, and a window's scores depend on how long
            # the other windows in its batch are (inference has no padding at all).
            h = pack_padded_sequence(self.inp(x), mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
            h, _ = pad_packed_sequence(self.gru(h)[0], batch_first=True, total_length=x.shape[1])
            h = h.masked_fill(~mask[..., None], -1e4)
            return self.head(h.max(1).values)
    return Net()


class PoseEnsemble:
    """Mean gesture probabilities of several checkpoints (directory with one per seed*/)."""

    def __init__(self, d: str | Path, device: str = "cuda:0"):
        self.models = [PoseGestureModel(s, device) for s in sorted(Path(d).glob("seed*"))]

    def __call__(self, seq: list) -> np.ndarray:
        return np.mean([m(seq) for m in self.models], 0)


def load_pose_model(d: str | Path, device: str = "cuda:0") -> PoseGestureModel | PoseEnsemble:
    return PoseEnsemble(d, device) if any(Path(d).glob("seed*")) else PoseGestureModel(d, device)


class PoseGestureModel:
    """Directory with pose_gru.pt + meta.json (written by scripts/train_pose.py)."""

    def __init__(self, ckpt_dir: str | Path, device: str = "cuda:0"):
        import torch
        from omegaconf import OmegaConf

        d = Path(ckpt_dir)
        meta = json.loads((d / "meta.json").read_text())
        assert meta["gestures"] == list(GESTURES) and meta["d_in"] == D_IN, "pose checkpoint does not match the code"
        self.cfg, self.device = OmegaConf.create(meta["cfg"]), device
        self.model = build_model(self.cfg).to(device).eval()
        self.model.load_state_dict(torch.load(d / "pose_gru.pt", map_location=device, weights_only=True))

    def __call__(self, seq: list) -> np.ndarray:
        """seq: normalised (17,3) keypoints or None per sampled frame -> probabilities over GESTURES."""
        import torch

        kp = np.stack([np.zeros((17, 3)) if k is None else k for k in seq]) if len(seq) else np.zeros((1, 17, 3))
        x = torch.from_numpy(feats(kp.astype(np.float32))[: self.cfg.max_len])[None].to(self.device)
        with torch.no_grad():
            m = torch.ones(x.shape[:2], dtype=torch.bool, device=self.device)
            return torch.softmax(self.model(x, m), -1)[0].cpu().numpy()
