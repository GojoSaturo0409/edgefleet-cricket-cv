#!/bin/bash
#SBATCH --job-name=cv_gate
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=3000
#SBATCH --time=00:10:00
# Stops the chain (exit 1) if segmentation or weak labels look broken, so nothing trains on them.
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
python scripts/check_labels.py --data "$DATA" ${GATE_ARGS:-}
