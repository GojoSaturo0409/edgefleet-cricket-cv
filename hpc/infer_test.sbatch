#!/bin/bash
#SBATCH --job-name=cv_infertest
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3000
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --array=0-5
# Full pipeline with all trained models on the six TEST matches (one per array task) -> $RUNS/infer_test/$TAG/<match>.
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
TAG=${TAG:-provisional}; M=$ROOT/models
MATCH=$(python -c "import csv,sys;r=[x['match_id'] for x in sorted(csv.DictReader(open('data/sources.csv')),key=lambda x:-float(x['duration_s'])) if x['split']=='test'];print(r[int(sys.argv[1])])" "${SLURM_ARRAY_TASK_ID:-0}")
[[ -f "$DATA/raw/$MATCH.mp4" || "$ROOT" != *_mock ]] || { echo "mock: $MATCH not in the mock data"; exit 0; }
O=$RUNS/infer_test/$TAG/$MATCH
LB=$M/leg_bye_$TAG; [[ -d $LB ]] || LB=null
source "$M/selected.env"
# Everything the output depends on. Model and fusion choice use val only, so the provisional run is usually identical to
# the final one: then it is hard-linked instead of rendered again (~1 h per match).
source hpc/render_key.sh; KEY=$(render_key "$M" "$TAG" "$LB")
# Matches listed in state/REMOTE_RENDER are rendered on another node (hpc/render_relay.sh): wait for the result while it is
# being worked on, render here if it never starts or takes too long.
if grep -qx "$MATCH" "$HOME/edgefleet/state/REMOTE_RENDER" 2>/dev/null; then
  Q=$RUNS/infer_test/remote; T0=$(date +%s)
  while [[ "$(cat "$Q/$MATCH/.key" 2>/dev/null)" != "$KEY" ]]; do
    LIMIT=900; [[ "$(cat "$Q/claim_$MATCH" 2>/dev/null)" == "$KEY" ]] && LIMIT=5400
    (( $(date +%s) - T0 > LIMIT )) && { echo "no remote result for $MATCH, rendering here"; break; }
    sleep 20
  done
fi
for T in "$TAG" remote safe provisional; do
  P=$RUNS/infer_test/$T/$MATCH
  if [[ -s $P/events.json && "$(cat "$P/.key" 2>/dev/null)" == "$KEY" && -z "${FORCE:-}" ]]; then
    [[ $T == "$TAG" ]] || { rm -rf "$O"; mkdir -p "$(dirname "$O")"; cp -al "$P" "$O"; }
    echo "done already ($T, same models)"; exit 0
  fi
done
rm -rf "$O"   # never write through hard links, never leave a mix of two runs
python scripts/infer.py --video "$DATA/raw/$MATCH.mp4" --out "$O" ${ARGS:-} \
  analysis_cache="$RUNS/infer_test/cache/$MATCH.pkl" \
  detection.weights="$DET_WEIGHTS" detection.role_classes="$DET_ROLES" detection.imgsz="$DET_IMGSZ" \
  activity.gesture=learned activity.gesture_model="$M/pose_gru" \
  activity.video_model="$M/videomae_outcome" activity.vote_model="$([[ -d $M/videomae_vote ]] && echo $M/videomae_vote || echo null)" activity.fusion_model="$M/fusion_$TAG.joblib" \
  activity.leg_bye_model="$LB" render.workers=${SLURM_CPUS_PER_TASK:-8}
echo "$KEY" >"$O/.key"
echo "INFER $MATCH DONE"
