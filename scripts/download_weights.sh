#!/bin/bash
# Fetch our fine-tuned weights (GitHub Release assets) into weights/.
# Third-party starting weights (COCO YOLO11, VideoMAE K400, ...) are fetched on demand by Ultralytics/HF,
# or all at once with scripts/download_pretrained.sh.
set -euo pipefail
REPO=${REPO_SLUG:-GojoSaturo0409/edgefleet-cricket-cv}
TAG=${WEIGHTS_TAG:-weights-v1}
DEST=${1:-weights}
mkdir -p "$DEST"
BASE="https://github.com/$REPO/releases/download/$TAG"
for f in role_yolo11m.pt pose_gru.pt fusion.joblib view_probe.pt videomae_outcome.tar.gz; do
  if curl -fL --retry 3 -o "$DEST/$f.part" "$BASE/$f"; then mv "$DEST/$f.part" "$DEST/$f"; echo "[ok] $f"
  else rm -f "$DEST/$f.part"; echo "[warn] $f not in release $TAG (pipeline falls back to pretrained/rules)"; fi
done
if [[ -f "$DEST/videomae_outcome.tar.gz" ]]; then
  mkdir -p "$DEST/videomae_outcome" && tar -xzf "$DEST/videomae_outcome.tar.gz" -C "$DEST/videomae_outcome"
fi
