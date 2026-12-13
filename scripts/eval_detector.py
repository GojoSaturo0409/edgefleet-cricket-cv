#!/usr/bin/env python
"""Per-role AP of the fine-tuned detector on hand-corrected TEST images only -> eval/detection_metrics.json.

python scripts/eval_detector.py --data $DATA --weights $ROOT/models/role_detector.pt
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cricketcv import ROLES  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    a = ap.parse_args()
    from ultralytics import YOLO

    root = a.data / "persons"
    ver = set((root / "verified.txt").read_text().split())
    imgs = [p for p in sorted((root / "images/test").glob("*.jpg")) if p.stem in ver]
    if not imgs:
        sys.exit("no hand-corrected test images")
    lst = root / "test_verified.txt"
    lst.write_text("".join(f"{p}\n" for p in imgs))
    (root / "labels/test.cache").unlink(missing_ok=True)  # labels were just corrected
    y = root / "dataset_verified.yaml"
    y.write_text(f"path: {root}\ntrain: images/train\nval: images/val\ntest: {lst}\n"
                 f"names: {json.dumps(dict(enumerate(ROLES)))}\n")
    m = YOLO(a.weights).val(data=str(y), split="test", imgsz=a.imgsz, batch=4, plots=True,
                            project=str(root / "eval"), name="detector", exist_ok=True)
    per = {ROLES[int(c)]: {"ap50": float(m.box.ap50[i]), "ap50_95": float(m.box.ap[i])}
           for i, c in enumerate(m.box.ap_class_index)}
    out = {"images": len(imgs), "labels": "model pre-corrected, then person-reviewed", "map50": float(m.box.map50),
           "map50_95": float(m.box.map), "per_role": per}
    (ROOT / "eval").mkdir(exist_ok=True)
    (ROOT / "eval/detection_metrics.json").write_text(json.dumps(out, indent=2))
    for f in Path(m.save_dir).glob("*PR_curve.png"):
        shutil.copy(f, ROOT / "eval/detector_pr_curve.png")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
