#!/bin/bash
#SBATCH --job-name=cv_pretrained
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=3000
#SBATCH --time=02:00:00
# Pretrained starting weights into the data node's caches (skips what is already there).
# Submit: hpc/submit.sh hpc/download_pretrained.sbatch
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
bash scripts/download_pretrained.sh
echo "PRETRAINED DONE"
