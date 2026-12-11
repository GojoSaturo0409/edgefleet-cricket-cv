#!/bin/bash
#SBATCH --job-name=cv_yolo
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3000
#SBATCH --time=16:00:00
#SBATCH --array=0-2
# Sweep as a job array: (model, imgsz) per task. Single config: --array=0
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
CFGS=("model=yolo11m.pt imgsz=1280 batch=6" "model=yolo11l.pt imgsz=1280 batch=4" "model=yolo11m.pt imgsz=960 batch=10")
python scripts/train_detector.py --config configs/detector.yaml ${CFGS[$SLURM_ARRAY_TASK_ID]} ${EXTRA:-}
