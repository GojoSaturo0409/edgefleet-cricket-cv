#!/bin/bash
#SBATCH --job-name=cv_persons
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=3000
#SBATCH --time=06:00:00
# Person/role pre-labels (YOLO11x + geometry) for all segmented matches -> $DATA/persons (YOLO format).
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
python scripts/autolabel_persons.py --data "$DATA" ${ARGS:-}
