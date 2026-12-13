#!/bin/bash
#SBATCH --job-name=cv_r4
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=60G
#SBATCH --time=04:00:00
# Fourth round (second node): download more matches, label them from Cricsheet, cache model clips and join them to round 3.
set -uo pipefail
export R=/scratch/rahulsingal/edgefleet O=/scratch/$USER/edgefleet_cricket; export D=$O/r4 REPO=$HOME/edgefleet_cricket_repo L=$HOME/edgefleet_cricket_logs
mkdir -p $D/{raw,seg,weak_labels,labels,clip_cache_x} $O/cfg; cd "$REPO"
until [[ -f $R/ENV_OK ]]; do sleep 5; done
export PATH=/scratch/rahulsingal/envs/cricketcv/bin:$PATH PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$REPO/src WEIGHTS=$R/weights ULTRALYTICS_WEIGHTS=$R/weights/pretrained
export HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 TORCH_HOME=$R/cache/torch YOLO_CONFIG_DIR=$O/cfg XDG_CACHE_HOME=$O/cfg MPLCONFIGDIR=$O/cfg TMPDIR=$O/cfg EASYOCR_MODULE_PATH=$O/cfg/easyocr OMP_NUM_THREADS=2
one() {
  local m=$1
  python scripts/download_videos.py --out $D/raw --match "$m" >$L/r4dl_$m.log 2>&1 || { echo "FAIL download $m"; return; }
  echo "downloaded $m $(date +%T)"
  until [[ -f $R/ASSETS_OK ]]; do sleep 5; done
  [[ -d $O/cfg/easyocr ]] || { mkdir $O/cfg/easyocr.$m; cp -r $R/cache/easyocr/. $O/cfg/easyocr.$m/; mv -n $O/cfg/easyocr.$m $O/cfg/easyocr; }
  python scripts/autolabel_events.py --match "$m" --data $D --cricsheet $R/data/public/cricsheet >$L/r4al_$m.log 2>&1 && echo "labelled $m $(date +%T)" || echo "FAIL label $m"
}
export -f one
python -c "import csv;[print(r['match_id']) for r in csv.DictReader(open('data/sources.csv')) if r['match_id'].startswith('r4_')]" | timeout 5400 xargs -P 15 -I{} bash -c 'one {}'
set -e
python scripts/resolve_matches.py --data $D --cricsheet $R/data/public/cricsheet | grep -v "no windows"
python scripts/build_labels.py --data $D --out $D/labels/r4.csv >/dev/null
python scripts/extend_clips.py --data $D --labels r4.csv --out r4x.csv --thin-normals --only r4_
python scripts/train_video.py --labels $D/labels/r4x.csv --data $D --cache $D/clip_cache_x --out $O/cfg/_c cache_only=true workers=10
until [[ -f $R/CLIPS_OK ]]; do sleep 10; done
# one data folder for training: round 3 + the new matches
T=$O/r4_train; mkdir -p $T/{labels,weak_labels,clip_cache_x}
cp $R/data/weak_labels/*.csv $D/weak_labels/*.csv $T/weak_labels/
python - $R/data/labels/windows_r3x.csv $D/labels/r4x.csv $T/labels/windows_r4x.csv <<'P'
import csv, sys
from collections import Counter
A, B = (list(csv.DictReader(open(p))) for p in sys.argv[1:3])
assert list(A[0]) == list(B[0]) and all(r["split"] == "train" for r in B)
w = csv.DictWriter(open(sys.argv[3], "w", newline=""), fieldnames=list(A[0])); w.writeheader(); w.writerows(A + B)
print("new", dict(Counter(r["label"] for r in B)), "train", dict(Counter(r["label"] for r in A + B if r["split"] == "train")))
P
find $R/data/clip_cache_x $D/clip_cache_x -name '*_m[0-9].npy' -print0 | xargs -0 -n 2000 ln -sf -t $T/clip_cache_x
echo "ROUND 4 PREP DONE $(date +%T)"
