#!/usr/bin/env python
"""Fine-tune YOLO11 on the 5 role classes.  python scripts/train_detector.py [--config configs/detector.yaml] [k=v ...]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omegaconf import OmegaConf  # noqa: E402

from cricketcv.config import load_config, seed_everything  # noqa: E402
from cricketcv.detection.detector import resolve_weights  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/detector.yaml")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = OmegaConf.to_container(load_config(a.config, a.overrides), resolve=True)
    seed_everything(cfg["seed"])
    from ultralytics import YOLO

    model = YOLO(resolve_weights(cfg.pop("model")))
    cfg["name"] = str(cfg["name"]).replace(".pt", "")
    model.train(**cfg, exist_ok=True)
    m = model.val(data=cfg["data"], split="test", imgsz=cfg["imgsz"], batch=cfg["batch"], plots=True,
                  project=cfg["project"], name=cfg["name"] + "_test", exist_ok=True)
    print("TEST mAP50", m.box.map50, "mAP50-95", m.box.map, "per-class mAP50-95", list(m.box.maps))


if __name__ == "__main__":
    main()
