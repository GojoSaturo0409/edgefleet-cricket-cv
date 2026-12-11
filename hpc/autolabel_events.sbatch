#!/bin/bash
#SBATCH --job-name=cv_autolabel
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=3000
#SBATCH --time=08:00:00
#SBATCH --array=0-31%4
# Segment + score-bug OCR + Cricsheet alignment for one match per array task.
# Submit: hpc/submit.sh hpc/autolabel_events.sbatch
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
MATCH=$(python -c "import csv,sys;r=list(csv.DictReader(open('data/sources.csv')));print(r[int(sys.argv[1])]['match_id'])" "$SLURM_ARRAY_TASK_ID")
[[ -f "$DATA/raw/$MATCH.mp4" ]] || { echo "no video for $MATCH yet"; exit 1; }
python scripts/autolabel_events.py --match "$MATCH" --data "$DATA" --cricsheet "$DATA/public/cricsheet"
