#!/bin/bash
#SBATCH --job-name=cv_clipcache
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=3000
#SBATCH --time=08:00:00
# CPU pre-pass: decode every VideoMAE clip variant (score bug masked) into $DATA/clip_cache once, so the 3 seed
# jobs only read .npy files. EXTRA='mask_scorebug=false' builds the unmasked cache for the leakage ablation.
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
python scripts/train_video.py --labels "$DATA/labels/windows_all.csv" --data "$DATA" --out "$RUNS/video/_cache" \
  cache_only=true workers=12 ${EXTRA:-}
