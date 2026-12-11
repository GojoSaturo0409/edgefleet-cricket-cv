#!/bin/bash
#SBATCH --job-name=cv_dl
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=3000
#SBATCH --time=06:00:00
#SBATCH --array=0-31%6
# One video per array task, CPU only. Submit: hpc/submit.sh hpc/download_videos.sbatch
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
python scripts/download_videos.py --out "$DATA/raw" --index "$SLURM_ARRAY_TASK_ID"
