#!/bin/bash
#SBATCH --job-name=cv_r3prep
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=14
#SBATCH --mem-per-cpu=3000
#SBATCH --time=02:00:00
# Third round = round 2 + the six matches its labelling job never reached, with model clips that run on to the next window.
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
python scripts/resolve_matches.py --data "$DATA" --cricsheet "$DATA/public/cricsheet" | tail -30
python scripts/build_labels.py --data "$DATA" --no-test-human-only --out "$DATA/labels/windows_r3.csv" >/dev/null
python scripts/extend_clips.py --data "$DATA" --labels windows_r3.csv --out windows_r3x.csv --thin-normals
python scripts/train_video.py --labels "$DATA/labels/windows_r3x.csv" --data "$DATA" --cache "$DATA/clip_cache_x" --out "$RUNS/video/_cache" cache_only=true workers=12
echo "ROUND 3 PREP DONE"
