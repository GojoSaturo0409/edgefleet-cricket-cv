#!/bin/bash
#SBATCH --job-name=cv_poseseq
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --gres=gpu:1
#SBATCH --array=0-1
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=3000
#SBATCH --time=12:00:00
# Umpire keypoint sequences for all labelled windows, sharded by match over the array (one GPU each).
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
N=${SLURM_ARRAY_TASK_COUNT:-1}
S=""; [[ ${SLURM_ARRAY_TASK_ID:-0} == 0 ]] && S="--snow $DATA/public/snow"
python scripts/extract_pose_sequences.py --labels "$DATA/labels/windows_all.csv" --data "$DATA" \
  --shard "${SLURM_ARRAY_TASK_ID:-0}/$N" $S
