#!/bin/bash
#SBATCH --job-name=cv_evaltrack
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=3000
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
# Tracking metrics on the hand-corrected clips (files named after the clip folder).
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
source "$ROOT/models/selected.env"
P=${PACKS:-$HOME/edgefleet/packs}/tracks_test
for f in data/labels/tracks_raw/*.json; do
  python tools/annotation/make_track_pack.py apply --pack "$P/$(basename "$f" .json)" --gt "$f"
done
python scripts/eval_tracking.py --data "$DATA" --tag coco detection.weights=yolo11m.pt detection.role_classes=false detection.imgsz=1280
python scripts/eval_tracking.py --data "$DATA" --tag finetuned detection.weights="$ROOT/models/role_detector.pt" detection.role_classes=true detection.imgsz="$TUNED_IMGSZ"
python scripts/collect_results.py --data "$DATA" --runs "$RUNS"
