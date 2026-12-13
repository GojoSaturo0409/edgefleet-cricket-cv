#!/bin/bash
#SBATCH --job-name=cv_r6b
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2500
#SBATCH --time=02:00:00
# After round6_remote.sbatch, same node: what the second validation set still needs.  D=<its output folder>
# 12 s clips for the main models (only windows that were made longer), umpire keypoints, and every clip packed as a JPEG.
set -euo pipefail; umask 022
export R=/scratch/rahulsingal/edgefleet O=/scratch/$USER/edgefleet_cricket REPO=$HOME/edgefleet_cricket_repo; cd "$REPO"; J=$O/job_$SLURM_JOB_ID; mkdir -p $J $D/clip_cache $D/pack12 $D/packx
export PATH=/scratch/rahulsingal/envs/cricketcv/bin:$PATH PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$REPO/src WEIGHTS=$R/weights ULTRALYTICS_WEIGHTS=$R/weights/pretrained YOLO_CONFIG_DIR=$J MPLCONFIGDIR=$J TMPDIR=$J OMP_NUM_THREADS=2
python - $D/labels <<'P'
import csv, sys
from pathlib import Path
L = Path(sys.argv[1]); a, b = (list(csv.DictReader(open(L / f))) for f in ("r6.csv", "r6x.csv")); e = {(r["match_id"], r["delivery_id"]): r["end_frame"] for r in b}
v = [r | {"split": "val"} for r in a if r["split"] == "val2" and r["label"] and (r["match_id"], r["delivery_id"]) in e]
for name, rows in (("val2_12.csv", v), ("val2_changed.csv", [r for r in v if e[r["match_id"], r["delivery_id"]] != r["end_frame"]])):
    w = csv.DictWriter(open(L / name, "w", newline=""), list(a[0])); w.writeheader(); w.writerows(rows); print(name, len(rows))
P
n=12; for i in $(seq 0 $((n-1))); do CUDA_VISIBLE_DEVICES=$((i % ${GPUS:-2})) python scripts/extract_pose_sequences.py --labels $D/labels/val2_12.csv --data $D --shard $i/$n 2>&1 | grep --line-buffered -v h264 & done
python scripts/train_video.py --labels $D/labels/val2_changed.csv --data $D --cache $D/clip_cache --out $J/_c cache_only=true workers=5
for f in $D/clip_cache_x/cpl_*_m0.npy; do [[ -e $f ]] || break; t=$D/clip_cache/$(basename $f); [[ -e $t ]] || ln -s $f $t; done
python scripts/pack_clips.py --labels $D/labels/val2_12.csv --src $D/clip_cache --out $D/pack12 --workers 5
python scripts/pack_clips.py --labels $D/labels/r6x.csv --src $D/clip_cache_x --out $D/packx --workers 5; echo "PACKED $(date +%T)"
wait; chmod -R a+rX $D; rm -rf $J; echo "R6B DONE $D $(date +%T)"
