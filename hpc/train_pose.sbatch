#!/bin/bash
#SBATCH --job-name=cv_pose
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=3000
#SBATCH --time=04:00:00
# Pose BiGRU (C2-learned), 3 seeds sequentially (small model).
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
python scripts/build_labels.py --data "$DATA" --no-test-human-only --out "$DATA/labels/windows_all.csv" >/dev/null  # newest human val labels
for SEED in 0 1 2; do
  python scripts/train_pose.py --data "$DATA" --labels "$DATA/labels/windows_all.csv" --out "$RUNS/pose/main/seed$SEED" seed=$SEED ${EXTRA:-}
done
