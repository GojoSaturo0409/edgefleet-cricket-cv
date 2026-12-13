#!/bin/bash
#SBATCH --job-name=cv_evalroles
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=3000
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1
# Detector mAP and the role ablation on the hand-corrected test images.
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
source "$ROOT/models/selected.env"
rm -f "$DATA"/persons/{verified.txt,correction_log.json}   # rebuilt from all corrections below
for f in data/labels/role_corrections/*.json; do
  python tools/annotation/make_role_pack.py apply --data "$DATA" --corrections "$f"
done
M=$ROOT/models
python scripts/eval_detector.py --data "$DATA" --weights "$M/role_detector.pt" --imgsz "$TUNED_IMGSZ"
python scripts/eval_roles.py --data "$DATA" --tag coco detection.weights=yolo11m.pt detection.role_classes=false detection.imgsz=1280
python scripts/eval_roles.py --data "$DATA" --tag finetuned detection.weights="$M/role_detector.pt" detection.role_classes=true detection.imgsz="$TUNED_IMGSZ"
python scripts/collect_results.py --data "$DATA" --runs "$RUNS"
