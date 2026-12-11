#!/usr/bin/env python
"""THE entrypoint: raw broadcast video -> annotated MP4 + frames.jsonl/csv + events.json.

python scripts/infer.py --video in.mp4 --out out/ [--config configs/infer.yaml] [--start 600 --duration 60] \
    [key=value overrides, e.g. detection.scope=all device=cpu]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cricketcv.config import load_config, seed_everything  # noqa: E402
from cricketcv.io.video import cut_clip  # noqa: E402
from cricketcv.pipeline import run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "infer.yaml"))
    ap.add_argument("--start", type=float, help="seconds; process only a segment (cut first)")
    ap.add_argument("--duration", type=float)
    ap.add_argument("overrides", nargs="*", help="omegaconf dot-list overrides")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    seed_everything(cfg.seed)
    video = a.video
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.start is not None or a.duration is not None:
        video = str(cut_clip(a.video, out / "input_clip.mp4", a.start or 0.0, a.duration or 60.0))
    run(video, out, cfg)


if __name__ == "__main__":
    main()
