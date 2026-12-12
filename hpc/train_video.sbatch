#!/bin/bash
#SBATCH --job-name=cv_video
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --gres=gpu:1
#SBATCH --array=0-2
#SBATCH --cpus-per-task=3
#SBATCH --mem-per-cpu=5000
#SBATCH --time=20:00:00
# VideoMAE-B fine-tune, one seed per array task (shared clip cache). EXTRA='mask_scorebug=false' + TAG for ablations.
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
SEED=${SLURM_ARRAY_TASK_ID:-0}
python scripts/train_video.py --labels "$DATA/labels/${LABELS:-windows_all}.csv" --data "$DATA" \
  --out "$RUNS/video/${TAG:-main}/seed$SEED" seed=$SEED workers=3 ${EXTRA:-}
