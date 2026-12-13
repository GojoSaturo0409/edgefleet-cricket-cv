#!/bin/bash
# Fetch our fine-tuned weights (GitHub Release assets) into weights/.
# Third-party starting weights (COCO YOLO11, VideoMAE K400, ...) are fetched on demand by Ultralytics/HF,
# or all at once with scripts/download_pretrained.sh.
set -euo pipefail
REPO=${REPO_SLUG:-GojoSaturo0409/edgefleet-cricket-cv}
TAG=${WEIGHTS_TAG:-weights-v3}
DEST=${1:-weights}
mkdir -p "$DEST"
FAILED=0
BASE="https://github.com/$REPO/releases/download/$TAG"
for f in role_detector.pt pose_gru.tar.gz fusion.joblib view_probe.pt videomae_outcome.tar.gz videomae_vote.tar.gz leg_bye.tar.gz; do
  if curl -fL --retry 3 -o "$DEST/$f.part" "$BASE/$f"; then mv "$DEST/$f.part" "$DEST/$f"; echo "[ok] $f"
  else rm -f "$DEST/$f.part"; echo "[error] could not download $f from release $TAG" >&2; FAILED=1; fi
done
for d in videomae_outcome videomae_vote pose_gru leg_bye; do
  if [[ -f "$DEST/$d.tar.gz" ]]; then mkdir -p "$DEST/$d" && tar -xzf "$DEST/$d.tar.gz" -C "$DEST/$d"; fi
done
exit $FAILED   # infer.py needs all of them
