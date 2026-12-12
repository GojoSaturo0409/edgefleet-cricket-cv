#!/bin/bash
#SBATCH --job-name=cv_r2promote
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4000
#SBATCH --time=00:20:00
# Round 2 replaces round 1 only where its mean VALIDATION score is higher. Always runs, even if round 2 failed.
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
python scripts/promote_round.py --runs "$RUNS" --labels "$DATA/labels/windows_all.csv" --new r2 || echo "promotion failed: round 1 stays"
ST=${EF_STATE:-$HOME/edgefleet/state}
for s in fuse infer1 demos1; do rm -f "$ST/$s".{job,deps,tries,sum}; done
touch "$ST/INFER_GO"   # the test matches are rendered once, with the models that won
echo "PROMOTE DONE"
