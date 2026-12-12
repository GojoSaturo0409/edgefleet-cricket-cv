#!/bin/bash
#SBATCH --job-name=cv_roles2
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=5000
#SBATCH --time=08:00:00
# Better role labels -> retrain the detector -> old and new detector on the marked val people.
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
O=$HOME/edgefleet/roles2; mkdir -p "$O"
python scripts/relabel_roles.py --data "$DATA"
tar -C "$DATA/persons" -czf "$O/labels.tgz" labels/train labels/val labels_v1 relabel_report.json
OLD=${OLD:-$HOME/edgefleet/release/role_detector.pt}
python scripts/eval_roles.py --data "$DATA" --tag old --marked --dump "$O/val_old.pkl" \
  detection.weights="$OLD" detection.role_classes=true detection.imgsz=960 > "$O/eval_old.log" 2>&1 || tail -5 "$O/eval_old.log"
python scripts/train_detector.py model=yolo11m.pt imgsz=960 batch=10 epochs=60 workers=4 project="$RUNS/detector_r2"
NEW=$RUNS/detector_r2/yolo11m_960/weights/best.pt
cp "$NEW" "$O/role_detector.pt"; tar -C "$RUNS" -czf "$O/run.tgz" detector_r2
python scripts/eval_roles.py --data "$DATA" --tag new --marked --dump "$O/val_new.pkl" \
  detection.weights="$NEW" detection.role_classes=true detection.imgsz=960 > "$O/eval_new.log" 2>&1 || tail -5 "$O/eval_new.log"
cp eval/role_ablation_val.csv "$O/"; cat "$O/role_ablation_val.csv"; echo "ROLES2 DONE"
