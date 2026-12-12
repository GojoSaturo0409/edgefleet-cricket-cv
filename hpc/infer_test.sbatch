#!/bin/bash
#SBATCH --job-name=cv_infertest
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=6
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
MATCH=$(python -c "import csv,sys;r=[x['match_id'] for x in csv.DictReader(open('data/sources.csv')) if x['split']=='test'];print(r[int(sys.argv[1])])" "${SLURM_ARRAY_TASK_ID:-0}")
[[ -f "$DATA/raw/$MATCH.mp4" || "$ROOT" != *_mock ]] || { echo "mock: $MATCH not in the mock data"; exit 0; }
O=$RUNS/infer_test/$TAG/$MATCH
[[ $TAG != final && -s "$O/events.json" && -z "${FORCE:-}" ]] && { echo "done already"; exit 0; }
source "$M/selected.env"
python scripts/infer.py --video "$DATA/raw/$MATCH.mp4" --out "$O" ${ARGS:-} \
  analysis_cache="$RUNS/infer_test/cache/$MATCH.pkl" \
  detection.weights="$DET_WEIGHTS" detection.role_classes="$DET_ROLES" detection.imgsz="$DET_IMGSZ" \
  activity.gesture=learned activity.gesture_model="$M/pose_gru" \
  activity.video_model="$M/videomae_outcome" activity.fusion_model="$M/fusion_$TAG.joblib"
echo "INFER $MATCH DONE"
