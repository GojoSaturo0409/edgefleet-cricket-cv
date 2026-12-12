#!/bin/bash
#SBATCH --job-name=cv_packs
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=3000
#SBATCH --time=04:00:00
# Human-review packs -> ~/edgefleet/packs (shared home: scp to a laptop and open the .html files).
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
P=${PACKS:-$HOME/edgefleet/packs}; mkdir -p "$P"
python tools/annotation/make_review_pack.py --data "$DATA" --out "$P/review_test" --split test --only-events --normal-frac 0.25 || echo "FAIL review_test"
python tools/annotation/make_review_pack.py --data "$DATA" --out "$P/review_val" --split val --only-events --normal-frac 0.15 || echo "FAIL review_val"
python tools/annotation/make_delivery_marker.py --data "$DATA" --out "$P/marker_test" --minutes 10 || echo "FAIL marker"
[[ -d "$DATA/persons/images/test" ]] && { python tools/annotation/make_role_pack.py make --data "$DATA" --out "$P/roles_test" --split test --max 300 || echo "FAIL roles"; }
du -sh "$P"/*
echo "PACKS DONE"
