#!/bin/bash
#SBATCH --job-name=cv_lbtest
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --cpus-per-task=16
#SBATCH --mem=44G
#SBATCH --gres=gpu:1
#SBATCH --time=05:00:00
# Separate leg-bye test (split legbye_test, never trained on): download and segment the 16 matches. Scored by eval_legbye_set.py. LB_ONLY=<id>: one match.
set -uo pipefail
export R=/scratch/rahulsingal/edgefleet; export O=/scratch/$USER/edgefleet_cricket; export D=$O/legbye_test REPO=$HOME/edgefleet_cricket_repo L=$HOME/edgefleet_cricket_logs J=$O/job_$SLURM_JOB_ID
mkdir -p $D/raw $D/seg $D/weak_labels $J; cd "$REPO"; until [[ -f $R/ASSETS_OK ]]; do sleep 5; done
export PATH=/scratch/rahulsingal/envs/cricketcv/bin:$PATH PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$REPO/src WEIGHTS=$R/weights
export HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TORCH_HOME=$R/cache/torch EASYOCR_MODULE_PATH=$J/easyocr YOLO_CONFIG_DIR=$J XDG_CACHE_HOME=$J MPLCONFIGDIR=$J TMPDIR=$J OMP_NUM_THREADS=2
cp -r $R/cache/easyocr $J/easyocr
one() { local m=$1
  python scripts/download_videos.py --out $D/raw --match "$m" >$L/lbdl_$m.log 2>&1 || { echo "FAIL download $m"; return; }
  python scripts/autolabel_events.py --match "$m" --data $D --cricsheet $R/data/public/cricsheet >$L/lbal_$m.log 2>&1 && echo "labelled $m $(date +%T)" || echo "FAIL label $m"; }
export -f one
python -c "import csv;[print(r['match_id']) for r in csv.DictReader(open('data/sources.csv')) if r['split']=='legbye_test' and '${LB_ONLY:-lb_}' in r['match_id']]" | xargs -P 8 -I{} bash -c 'one {}'
chmod -R a+rX $D; rm -rf $J; echo "LEGBYE TEST SEGMENTED $(date +%T)"
