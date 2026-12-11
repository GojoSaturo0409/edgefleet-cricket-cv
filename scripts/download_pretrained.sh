#!/bin/bash
# Fetch the third-party pretrained starting weights (COCO YOLO11, VideoMAE, DINOv2, RTMPose, EasyOCR)
# into the caches pointed to by HF_HOME / ULTRALYTICS_WEIGHTS / EASYOCR_MODULE_PATH.
# Our own fine-tuned weights are fetched by scripts/download_weights.sh instead.
set -euo pipefail
W=${ULTRALYTICS_WEIGHTS:-weights/ultralytics}
mkdir -p "$W"
python - "$W" <<'EOF'
import os, sys, shutil
from pathlib import Path
w = Path(sys.argv[1])
from ultralytics import YOLO
for name in ["yolo11n.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt", "yolo11m-pose.pt", "yolo11x-pose.pt", "yolo11n-cls.pt"]:
    dst = w / name
    if not dst.exists():
        cwd = os.getcwd(); os.chdir(w)
        YOLO(name)  # downloads into cwd
        os.chdir(cwd)
    print("ok", dst)
from huggingface_hub import snapshot_download
for repo in ["MCG-NJU/videomae-base-finetuned-kinetics", "facebook/dinov2-small", "facebook/dinov2-base"]:
    print("ok", snapshot_download(repo))
try:
    import easyocr
    easyocr.Reader(["en"], gpu=False, model_storage_directory=os.environ.get("EASYOCR_MODULE_PATH"))
    print("ok easyocr")
except Exception as e:
    print("easyocr skipped:", e)
try:
    from rtmlib import Body
    Body(mode="balanced", backend="onnxruntime", device="cpu")
    print("ok rtmpose")
except Exception as e:
    print("rtmlib skipped:", e)
EOF
