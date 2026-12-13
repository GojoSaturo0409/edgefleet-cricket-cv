#!/bin/bash
#SBATCH --job-name=cv_render
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3000
#SBATCH --time=03:00:00
# Outcomes and rendering of one test match on a second node, from the analysis cache.  MATCH=<id> ID=<id that render_relay.sh shipped>
set -euo pipefail
R=/scratch/rahulsingal/edgefleet; B=/scratch/$USER/edgefleet_cricket; J=$B/job_$SLURM_JOB_ID; M=$R/models_$ID; O=$B/out/$ID/$MATCH
rm -rf "$O"; mkdir -p "$J" "$O"; chmod a+rx /scratch/$USER "$B" "$B/out" "$B/out/$ID" "$O"
export PATH=/scratch/rahulsingal/envs/cricketcv/bin:$PATH PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$HOME/edgefleet_cricket_repo/src WEIGHTS=$R/weights ULTRALYTICS_WEIGHTS=$R/weights/pretrained HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1
export TORCH_HOME=$R/cache/torch YOLO_CONFIG_DIR=$J XDG_CACHE_HOME=$J MPLCONFIGDIR=$J TMPDIR=$J
cd "$HOME/edgefleet_cricket_repo"; source "$M/selected.env"; source hpc/render_key.sh
LB=$M/leg_bye_final; [[ -d $LB ]] || LB=null
KEY=$(render_key "$M" final "$LB"); echo "$KEY" >"$O/.claim"; chmod a+r "$O/.claim"
python scripts/infer.py --video "$R/data/raw/$MATCH.mp4" --out "$O" analysis_cache="$R/runs/infer_test/cache/$MATCH.pkl" \
  detection.weights="$DET_WEIGHTS" detection.role_classes="$DET_ROLES" detection.imgsz="$DET_IMGSZ" \
  activity.gesture=learned activity.gesture_model="$M/pose_gru" activity.video_model="$M/videomae_outcome" activity.vote_model="$M/videomae_vote" \
  activity.fusion_model="$M/fusion_final.joblib" activity.leg_bye_model="$LB" render.workers=${SLURM_CPUS_PER_TASK:-8}
chmod -R a+rX "$O"; echo "$KEY" >"$O/.key"; chmod a+r "$O/.key"; rm -rf "$J"; echo "RENDER $ID $MATCH DONE"
