#!/bin/bash
#SBATCH --job-name=cv_infer
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3000
#SBATCH --time=12:00:00
# Run the full pipeline on one video (or a segment of it).
# Submit: hpc/submit.sh hpc/infer.sbatch --export=ALL,VIDEO=<path>,OUT=<dir>,ARGS="--start 600 --duration 120"
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
python scripts/infer.py --video "$VIDEO" --out "$OUT" ${ARGS:-}
