#!/bin/bash
#SBATCH --job-name=cv_r6
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2500
#SBATCH --time=04:00:00
# More matches: cpl_* are a second validation set, r6_* are for training. Several jobs on one node share the queue directory Q.
# Download, cut into windows, label from Cricsheet, then cache the model clips.   Q=<dir with one empty file per match> UNTIL=<HH:MM>
set -uo pipefail
export R=/scratch/rahulsingal/edgefleet O=/scratch/$USER/edgefleet_cricket; export D=$O/r6_$SLURM_JOB_ID REPO=$HOME/edgefleet_cricket_repo L=$HOME/edgefleet_cricket_logs
umask 022; mkdir -p $D/{raw,seg,weak_labels,labels,clip_cache_x} $O/cfg; cd "$REPO"
until [[ -f $R/ENV_OK && -f $R/ASSETS_OK ]]; do sleep 3; done
export PATH=/scratch/rahulsingal/envs/cricketcv/bin:$PATH PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$REPO/src WEIGHTS=$R/weights ULTRALYTICS_WEIGHTS=$R/weights/pretrained
export HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TORCH_HOME=$R/cache/torch YOLO_CONFIG_DIR=$O/cfg XDG_CACHE_HOME=$O/cfg MPLCONFIGDIR=$O/cfg TMPDIR=$O/cfg EASYOCR_MODULE_PATH=$O/cfg/easyocr OMP_NUM_THREADS=2
[[ -d $O/cfg/easyocr ]] || cp -r $R/cache/easyocr $O/cfg/easyocr
worker() {
  local f m; sleep $1
  while (( $(date +%s) < $(date -d "$UNTIL 35 minutes ago" +%s) )); do
    f=""; for c in $(ls $Q | grep -v '\.lock$'); do mkdir $Q/$c.lock 2>/dev/null && { f=$c; break; }; done; [[ -n $f ]] || return 0; m=$f
    python scripts/download_videos.py --out $D/raw --match "$m" >$L/r6dl_$m.log 2>&1 || { echo "FAIL download $m"; continue; }
    echo "downloaded $m $(date +%T)"
    python scripts/autolabel_events.py --match "$m" --data $D --cricsheet $R/data/public/cricsheet >$L/r6al_$m.log 2>&1 && echo "labelled $m $(date +%T)" || echo "FAIL label $m"
  done; }
export -f worker
seq 1 $(( SLURM_CPUS_PER_TASK * 2 / 3 )) | timeout $(( $(date -d "$UNTIL" +%s) - $(date +%s) )) xargs -P 40 -I{} bash -c 'worker {}'
set -e
python scripts/resolve_matches.py --data $D --cricsheet $R/data/public/cricsheet | grep -v "no windows"
python scripts/build_labels.py --data $D --out $D/labels/r6.csv >/dev/null
python scripts/extend_clips.py --data $D --labels r6.csv --out r6x.csv --thin-normals
sed -i 's/,val2,/,val,/' $D/labels/r6x.csv   # the clip cache only knows train, val and test
python scripts/train_video.py --labels $D/labels/r6x.csv --data $D --cache $D/clip_cache_x --out $O/cfg/_c6 cache_only=true workers=$(( SLURM_CPUS_PER_TASK * 2 / 3 ))
chmod -R a+rX $D; echo "ROUND 6 PREP DONE $D $(date +%T)"
