#!/bin/bash
#SBATCH --job-name=cv_evalseg
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=3000
#SBATCH --time=00:20:00
# Delivery detection recall/precision against hand-marked releases and review verdicts.
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
python scripts/eval_segmentation.py --data "$DATA"
python scripts/collect_results.py --data "$DATA" --runs "$RUNS"
