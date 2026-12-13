#!/bin/bash
#SBATCH --job-name=cv_analyse
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=9
#SBATCH --mem=26G
#SBATCH --time=08:00:00
# Passes 1 and 2 (segmentation, detection, tracking, roles, keypoints) of one test match on a second node, from another
# account of the same group. Reads the copy of the data root in /scratch/rahulsingal, writes only to /scratch/$USER.
# The result is an analysis_cache file that hpc/infer_test.sbatch picks up. Submit with MATCH=<match_id>.
set -euo pipefail
R=/scratch/rahulsingal/edgefleet; O=/scratch/$USER/edgefleet_cricket; J=$O/job_$SLURM_JOB_ID
mkdir -p "$O/cache" "$J"; chmod 755 "/scratch/$USER/edgefleet_cricket" "$O/cache"
export PATH=/scratch/rahulsingal/envs/cricketcv/bin:$PATH PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$R/repo/src WEIGHTS=$R/weights ULTRALYTICS_WEIGHTS=$R/weights/pretrained HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1
export TORCH_HOME=$R/cache/torch YOLO_CONFIG_DIR=$J XDG_CACHE_HOME=$J MPLCONFIGDIR=$J TMPDIR=$J
cd "$R/repo"; source "$R/models/selected.env"
python scripts/infer.py --video "$R/data/raw/$MATCH.mp4" --out "$J/out" analysis_only=true analysis_cache="$O/cache/$MATCH.pkl" \
  detection.weights="$DET_WEIGHTS" detection.role_classes="$DET_ROLES" detection.imgsz="$DET_IMGSZ"
chmod 644 "$O/cache/$MATCH.pkl"; rm -rf "$J"; echo "ANALYSE $MATCH DONE"
