#!/bin/bash
#SBATCH --job-name=cv_relabel
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=3000
#SBATCH --time=00:30:00
# Redo the Cricsheet labels (after a cricsheet_id or alignment change) and make the autopilot retrain on them.
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
B=$DATA/weak_labels_before_realign; [[ -d $B ]] || cp -r "$DATA/weak_labels" "$B"
python scripts/realign_cricsheet.py --data "$DATA" --cricsheet "$DATA/public/cricsheet"
python scripts/build_labels.py --data "$DATA"
python scripts/build_labels.py --data "$DATA" --no-test-human-only --out "$DATA/labels/windows_all.csv"
python scripts/check_labels.py --data "$DATA"
for k in video pose; do [[ -d $RUNS/$k/main && ! -d $RUNS/$k/v1 ]] && mv "$RUNS/$k/main" "$RUNS/$k/v1"; done
[[ -d $RUNS/video/unmasked && ! -d $RUNS/video/v1_unmasked ]] && mv "$RUNS/video/unmasked" "$RUNS/video/v1_unmasked"
ST=${EF_STATE:-$HOME/edgefleet/state}
for s in poseseq posegru clipcache video cacheraw videoraw fuse infer1 demos1; do rm -f "$ST/$s".{job,deps,tries,sum}; done
rm -f "$ST/PAUSE"
echo "RELABEL DONE"
