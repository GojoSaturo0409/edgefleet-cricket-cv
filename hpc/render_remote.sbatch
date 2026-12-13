#!/bin/bash
#SBATCH --job-name=cv_render
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3000
#SBATCH --time=05:00:00
# Outcomes and rendering of one test match on the second node, from hpc/analyse_remote.sbatch's cache. MATCH=<id> TAG=<tag>
set -euo pipefail
R=/scratch/rahulsingal/edgefleet; O=/scratch/$USER/edgefleet_cricket; J=$O/job_$SLURM_JOB_ID; M=$R/models
mkdir -p "$J" "$O/out/$TAG"; chmod 755 "$O/out" "$O/out/$TAG"
export PATH=/scratch/rahulsingal/envs/cricketcv/bin:$PATH PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$R/repo/src WEIGHTS=$R/weights ULTRALYTICS_WEIGHTS=$R/weights/pretrained HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1
export TORCH_HOME=$R/cache/torch YOLO_CONFIG_DIR=$J XDG_CACHE_HOME=$J MPLCONFIGDIR=$J TMPDIR=$J
cd "$R/repo"; source "$M/selected.env"
LB=$M/leg_bye_$TAG; [[ -d $LB ]] || LB=null
python scripts/infer.py --video "$R/data/raw/$MATCH.mp4" --out "$O/out/$TAG/$MATCH" analysis_cache="$O/cache/$MATCH.pkl" \
  detection.weights="$DET_WEIGHTS" detection.role_classes="$DET_ROLES" detection.imgsz="$DET_IMGSZ" \
  activity.gesture=learned activity.gesture_model="$M/pose_gru" activity.video_model="$M/videomae_outcome" \
  activity.fusion_model="$M/fusion_$TAG.joblib" activity.leg_bye_model="$LB"
chmod -R a+rX "$O/out/$TAG/$MATCH"; rm -rf "$J"; echo "RENDER $TAG $MATCH DONE"
