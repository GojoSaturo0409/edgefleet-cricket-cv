#!/bin/bash
# Workstation side of the autopilot, run by hand (hpc/tick.sbatch keeps the chain going on Ada without it):
#   1. files dropped in ~/Documents/EdgeFleet-labels are copied into data/labels/ and pushed to Ada
#   2. one autopilot tick on Ada (submits whatever is ready)
#   3. results, demos, and the labelling packs for the reviewer are pulled back
L=$HOME/.local/state/edgefleet; mkdir -p "$L"
(( $(date +%s) >= $(date -d '2026-12-13 21:00 +0530' +%s) )) && exit 0
exec 9>"$L/.lock"; flock -n 9 || exit 0
R=$HOME/edgefleet-cricket-cv; H=rahulsingal@ada-gw1; IN=$HOME/Documents/EdgeFleet-labels
export RSYNC_RSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
mkdir -p "$IN"
{
  python3 "$R/tools/annotation/import_labels.py" "$IN" "$R/data/labels"
  timeout 120 rsync -rtO "$R/data/labels/" $H:edgefleet/repo/data/labels/
  timeout 180 ssh -o BatchMode=yes -o ConnectTimeout=20 $H 'find ~/edgefleet/repo/data/labels -type d -exec touch {} +; bash ~/edgefleet/repo/hpc/autopilot.sh' \
    || echo "tick failed: exit $? at $(date)"
  timeout 300 rsync -rtOu $H:edgefleet/repo/eval/ "$R/eval/"
  timeout 300 rsync -rtOu $H:edgefleet/repo/samples/ "$R/samples/"
  timeout 60 rsync -rtOu $H:edgefleet/repo/data/labels/gt_tracks "$R/data/labels/" 2>/dev/null
  for s in packs rolepacks trackpacks demos1; do   # finished packs -> one folder to hand over
    timeout 20 ssh -o BatchMode=yes $H "sacct -X -n -P -j \$(cat ~/edgefleet/state/$s.job 2>/dev/null || echo 0) -o State | grep -q COMPLETED" || continue
    case $s in demos1) src=demos_provisional dst=$HOME/Documents/EdgeFleet-demos-provisional ;;
               *) src=packs dst=$HOME/Documents/EdgeFleet-labelling-pack ;; esac
    mkdir -p "$dst"; timeout 900 rsync -rtO $H:edgefleet/$src/ "$dst/" && echo "pulled $s -> $dst"
  done
} >"$L/last.txt" 2>&1
cat "$L/last.txt" >>"$L/autopilot.log"
