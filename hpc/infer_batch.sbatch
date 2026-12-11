#!/bin/bash
#SBATCH --job-name=cv_infer_arr
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3000
#SBATCH --time=24:00:00
#SBATCH --array=0-5
# Batch inference over all TEST-split matches (one per array task) -> $RUNS/infer_test/<match>/
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
MATCH=$(python -c "import csv,sys;r=[x for x in csv.DictReader(open('data/sources.csv')) if x['split']=='test'];print(r[int(sys.argv[1])]['match_id'])" "$SLURM_ARRAY_TASK_ID")
python scripts/infer.py --video "$DATA/raw/$MATCH.mp4" --out "$RUNS/infer_test/${TAG:-latest}/$MATCH" ${ARGS:-}
