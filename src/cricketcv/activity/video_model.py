"""C1: video model over a delivery window (VideoMAE-B fine-tuned), with score-bug masking.

Frame sampling (TSN-style, two segments): `n_fpv` frames spread over the FPV shot (run-up, release, shot) and
`n_follow` frames over the follow-up shots (ball to the rope, umpire signal). Total = VideoMAE's 16 frames.
The score-bug region (located automatically per video) is blacked out BEFORE resizing, in training and inference.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from cricketcv import OUTCOMES

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def sample_indices(start: int, fpv_end: int, end: int, n_fpv: int = 6, n_follow: int = 10,
                   rng: np.random.Generator | None = None, phase: float = 0.5) -> np.ndarray:
    """Segment-based sampling; with `rng`, a random offset inside each segment (temporal jitter), else the point at `phase` (0-1)."""
    def seg(a: int, b: int, n: int) -> np.ndarray:
        b = max(b, a + 1)
        edges = np.linspace(a, b, n + 1)
        if rng is None:
            return (edges[:-1] + (edges[1:] - edges[:-1]) * phase).astype(int)
        return np.array([int(rng.uniform(lo, max(lo + 1e-3, hi))) for lo, hi in zip(edges[:-1], edges[1:])])
    fpv_end = min(max(fpv_end, start + 1), end)
    if end - fpv_end < n_follow:  # no follow-up footage: spread everything over the window
        return seg(start, end, n_fpv + n_follow)
    return np.concatenate([seg(start, fpv_end, n_fpv), seg(fpv_end, end, n_follow)])


# last opened (path, decord reader, calls): opening indexes the whole file, seconds on a full match. decord's memory grows
# with every seek, so the reader is reopened after READER_CALLS reads.
_READER: tuple = (None, None, 0)
READER_CALLS = 10  # 40 reached 13 GB on a 3.7 h, 50 fps match


def close_reader() -> None:
    """Drop the cached reader and its memory (call when done with a video)."""
    global _READER
    _READER = (None, None, 0)


def read_frames(video: str | Path, idx: np.ndarray) -> np.ndarray:
    """-> uint8 (T, H, W, 3) RGB at the source resolution."""
    global _READER
    try:
        import decord

        if _READER[0] != str(video) or _READER[2] >= READER_CALLS:
            _READER = (None, None, 0)
            _READER = (str(video), decord.VideoReader(str(video), num_threads=2), 0)
        vr = _READER[1]
        _READER = (*_READER[:2], _READER[2] + 1)
        idx = np.clip(idx, 0, len(vr) - 1)
        frames = vr.get_batch(list(idx)).asnumpy()  # RGB
    except Exception:
        cap = cv2.VideoCapture(str(video))
        frames = []
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB) if ok else (frames[-1] if frames else None))
        frames = np.stack(frames)
    return frames


def mask_resize(frames: np.ndarray, box: tuple[int, int, int, int] | None, size: int = 224) -> np.ndarray:
    """-> uint8 (T, size, size, 3), score bug masked, full frame squashed to a square (keeps the whole field)."""
    out = np.empty((len(frames), size, size, 3), np.uint8)
    for k, f in enumerate(frames):
        if box is not None:
            x1, y1, x2, y2 = box
            f = f.copy()
            f[y1:y2, x1:x2] = 0
        out[k] = cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA)
    return out


def load_frames(video: str | Path, idx: np.ndarray, box: tuple[int, int, int, int] | None, size: int = 224
                ) -> np.ndarray:
    return mask_resize(read_frames(video, idx), box, size)


class ClipStore:
    """Model clips of one video: a clip used by several models is decoded once, and upcoming clips are decoded ahead in
    `workers` processes. Same frames as load_frames."""

    def __init__(self, workers: int = 1, keep: int = 4):
        self.workers, self.keep = workers, keep
        self.recent: dict = {}
        self.ahead: dict = {}
        self.pool = None

    @staticmethod
    def key(video, idx, box, size) -> tuple:
        return str(video), tuple(int(i) for i in idx), box, size

    def prefetch(self, clips: list[tuple]) -> None:
        """clips: (video, idx, box, size) in the order they will be needed."""
        if self.workers <= 1 or len(clips) < 2 * self.workers:
            return
        import multiprocessing as mp

        self.pool = mp.get_context("spawn").Pool(self.workers)   # CUDA is in use here: no fork
        for c in clips:
            k = self.key(*c)
            if k not in self.ahead:
                self.ahead[k] = self.pool.apply_async(load_frames, c)

    def get(self, video, idx, box, size) -> np.ndarray:
        k = self.key(video, idx, box, size)
        if k not in self.recent:
            job = self.ahead.pop(k, None)
            self.recent[k] = load_frames(video, idx, box, size) if job is None else job.get(timeout=600)
            while len(self.recent) > self.keep:
                self.recent.pop(next(iter(self.recent)))
        return self.recent[k]

    def close(self) -> None:
        if self.pool:
            self.pool.terminate()
            self.pool.join()
        self.pool, self.recent, self.ahead = None, {}, {}
        close_reader()


def to_tensor(clip: np.ndarray):
    """uint8 (T,H,W,3) -> float tensor (T,3,H,W) normalised (VideoMAE expects (B,T,C,H,W))."""
    import torch

    x = (clip.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


def clip_end(start: int, end: int, next_start: int | None, fps: float, max_s: float = 12.0) -> int:
    """End of the model clip of a window. A window stops at the next bowler's-end shot even if that shot is too close to
    start a new window; the clip then runs on to the next window (at most max_s)."""
    if next_start is None:
        return end
    new = max(end, min(start + int(round(max_s * fps)), next_start))
    return new if new - end > 0.2 * fps else end


class VideoEnsemble:
    """Mean probabilities of several checkpoints (directory: meta.json {extend_clip} + one VideoMAE checkpoint per seed*/) on
    the same clip."""

    def __init__(self, d: str | Path, device: str = "cuda:0"):
        meta = Path(d) / "meta.json"
        self.extend_clip = meta.exists() and bool(json.loads(meta.read_text())["extend_clip"])
        self.models = [VideoOutcomeModel(s, device) for s in sorted(Path(d).glob("seed*"))]
        self._box_cache, self.clips = {}, ClipStore()

    @property
    def clips(self) -> ClipStore:
        return self.models[0].clips

    @clips.setter
    def clips(self, store: ClipStore) -> None:
        for m in self.models:
            m.clips, m._box_cache = store, self._box_cache

    def clip(self, *window) -> tuple:
        return self.models[0].clip(*window)

    def predict(self, *window) -> np.ndarray:
        return np.mean([m.predict(*window) for m in self.models], 0)


def load_video_model(d: str | Path, device: str = "cuda:0") -> VideoOutcomeModel | VideoEnsemble:
    return VideoEnsemble(d, device) if any(Path(d).glob("seed*")) else VideoOutcomeModel(d, device)


class LegByeModel:
    """Second-stage models (directory: meta.json {threshold, extend_clip, max_s, phases} + one VideoMAE checkpoint per seed*/).

    With phases = [...] the models see the ball once per phase, each time with all frames shifted a little, and the highest mean
    probability counts: a knee tap lasts about a second and can fall between the frames of a single clip."""

    def __init__(self, d: str | Path, device: str = "cuda:0"):
        self.meta = json.loads((Path(d) / "meta.json").read_text())
        self.models = [VideoOutcomeModel(s, device) for s in sorted(Path(d).glob("seed*"))]
        for m in self.models[1:]:
            m._box_cache = self.models[0]._box_cache
        self.threshold = float(self.meta["threshold"])

    def end(self, start: int, end: int, next_start: int | None, fps: float) -> int:
        return clip_end(start, end, next_start, fps, self.meta.get("max_s", 12.0)) if self.meta["extend_clip"] else end

    def look(self, video: str, start: int, end: int, fpv_end: int, next_start: int | None, fps: float) -> tuple[float, np.ndarray]:
        """-> leg-bye probability (highest over the phases), probabilities of all classes (mean over the phases)."""
        end = self.end(start, end, next_start, fps)
        p = np.array([np.mean([m.predict(video, start, end, fpv_end, ph) for m in self.models], 0) for ph in self.phases])
        return float(p[:, OUTCOMES.index("leg_bye")].max()), p.mean(0)

    @property
    def votes(self) -> bool:
        """Whether these models also take part in the main decision."""
        return bool(self.meta.get("votes", False))

    @property
    def corrects(self) -> tuple[str, ...]:
        """Calls of the main models that the second look may change to leg bye."""
        return tuple(self.meta.get("corrects", ["normal"]))

    @property
    def phases(self) -> list[float]:
        return self.meta.get("phases", [0.5])


class VideoOutcomeModel:
    """Inference wrapper: directory with a HF VideoMAE checkpoint + meta.json (labels, sampling, size)."""

    def __init__(self, ckpt_dir: str | Path, device: str = "cuda:0"):
        import torch
        from transformers import VideoMAEForVideoClassification

        self.dir = Path(ckpt_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.model = VideoMAEForVideoClassification.from_pretrained(self.dir).to(device).eval()
        if device != "cpu":
            self.model.half()
        self.device = device
        self.temperature = float(self.meta.get("temperature", 1.0))
        self._box_cache: dict[str, tuple | None] = {}
        self.clips = ClipStore()
        self.torch = torch

    def scorebug(self, video: str) -> tuple | None:
        if video not in self._box_cache:
            from cricketcv.segmentation.scorebug import locate_scorebug

            cap = cv2.VideoCapture(video)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fr = []
            for i in np.linspace(0, n - 1, 120).astype(int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, f = cap.read()
                if ok:
                    fr.append(f)
            b = locate_scorebug(fr)
            self._box_cache[video] = b.as_tuple() if b else None
        return self._box_cache[video]

    def clip(self, video: str, start: int, end: int, fpv_end: int, phase: float = 0.5) -> tuple:
        """(video, frame indices, score-bug box, size) of a window's model input."""
        m = self.meta
        return (video, sample_indices(start, fpv_end, end, m["n_fpv"], m["n_follow"], phase=phase),
                self.scorebug(video) if m.get("mask_scorebug", True) else None, m["size"])

    def predict(self, video: str, start: int, end: int, fpv_end: int, phase: float = 0.5) -> np.ndarray:
        x = to_tensor(self.clips.get(*self.clip(video, start, end, fpv_end, phase)))[None].to(self.device)
        if self.device != "cpu":
            x = x.half()
        with self.torch.no_grad():
            logits = self.model(pixel_values=x).logits.float()[0] / self.temperature
        p = self.torch.softmax(logits, -1).cpu().numpy()
        # model label order -> OUTCOMES order
        labels = self.meta["labels"]
        return np.array([p[labels.index(o)] if o in labels else 0.0 for o in OUTCOMES])
