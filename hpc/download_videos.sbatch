#!/bin/bash
#SBATCH --job-name=cv_dl
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=2000
#SBATCH --time=12:00:00
# All videos in ONE job (QoS medium caps a user at 20 submitted jobs, so no 32-task array).
# PAR downloads run in parallel; already-downloaded videos are skipped by the script.
# Submit: hpc/submit.sh hpc/download_videos.sbatch   (optionally --export=ALL,IDX="0 5 7")
set -uo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
N=$(($(wc -l < data/sources.csv) - 1))
IDX=${IDX:-$(seq 0 $((N - 1)))}
echo $IDX | tr ' ' '\n' | xargs -P "${PAR:-6}" -I{} bash -c \
  'python scripts/download_videos.py --out "$DATA/raw" --index {} > "$LOGS/dl_{}.log" 2>&1 && echo "ok {}" || echo "FAIL {}"'
ls -la "$DATA/raw" | tail -n +1
echo "DL DONE"
