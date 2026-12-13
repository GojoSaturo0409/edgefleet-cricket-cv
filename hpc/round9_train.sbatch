#!/bin/bash
#SBATCH --job-name=cv_r9
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=7
#SBATCH --mem-per-cpu=3000
#SBATCH --time=02:00:00
# Round r9, second look for leg byes: the three r7 models trained on with the r6_* matches added. SEED=0|1|2, same node as the r6 clips.
set -euo pipefail; umask 022
R=/scratch/rahulsingal/edgefleet; T=$R/r9src; W=/scratch/$USER/edgefleet_cricket/r9; J=/scratch/$USER/edgefleet_cricket/job_$SLURM_JOB_ID; Q=$R/q6; mkdir -p $W $J/packed
export PATH=/scratch/rahulsingal/envs/cricketcv/bin:$PATH PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$HOME/edgefleet_cricket_repo/src HF_HUB_OFFLINE=1 HF_HOME=$J/hf MPLCONFIGDIR=$J TMPDIR=$J XDG_CACHE_HOME=$J OMP_NUM_THREADS=1
cd "$HOME/edgefleet_cricket_repo"
for d in $T/packed /scratch/*/edgefleet_cricket/r6_*/packx; do find $d -name '*.jpg' -print0 | xargs -0 -n 2000 ln -sf -t $J/packed; done
if [[ $SEED == 0 ]]; then python scripts/experiments/r9_labels.py $T/models/seed0 $T/labels_r7.csv $J/packed $J/r9.csv /scratch/*/edgefleet_cricket/r6_*/labels/r6x.csv; cp $J/r9.csv $Q/.r9.tmp; mv $Q/.r9.tmp $Q/r9_labels.csv; fi
L=$Q/r9_labels.csv; until [[ -s $L ]]; do sleep 3; done
# the last line of train_video.py scores test on unchecked labels: not shown, not used
python scripts/train_video.py --labels $L --data $T --cache $J/packed --out $W/seed$SEED seed=$SEED workers=5 train_jitter_clips=2 backbone=$T/models/seed$SEED lr=1e-5 head_lr=1e-4 epochs=8 warmup_epochs=1 patience=4 2>&1 | grep --line-buffered -v '^test '
touch $W/seed$SEED/DONE; chmod -R a+rX $W; rm -rf $J; echo "R9 $SEED DONE $(date +%T)"
