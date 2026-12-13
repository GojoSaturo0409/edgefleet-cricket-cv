#!/bin/bash
#SBATCH --job-name=cv_r10
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=3000
#SBATCH --time=01:30:00
# SEED=0|1|2  T=<folder with packed/>  L=<label table>  I=<folder with the r4x models>
# Round r10: the r7 setup with focal loss. Needs the packed clips (r4pk), the r7 label table and the r4x models on the node.
set -euo pipefail; umask 022; R=/scratch/rahulsingal/edgefleet; O=$R/r10; J=$R/job_${SLURM_JOB_ID}; mkdir -p $O $J/packed
export PATH=/scratch/rahulsingal/envs/cricketcv/bin:$PATH PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$HOME/edgefleet/repo/src HF_HUB_OFFLINE=1 HF_HOME=$J/hf MPLCONFIGDIR=$J TMPDIR=$J XDG_CACHE_HOME=$J OMP_NUM_THREADS=1
cd $HOME/edgefleet/repo; find $T/packed -name '*.jpg' -print0 | xargs -0 ln -sf -t $J/packed
python scripts/train_video.py --labels $L --data $T --cache $J/packed --out $O/seed$SEED seed=$SEED workers=3 train_jitter_clips=2 backbone=$I/seed$SEED lr=1e-5 head_lr=1e-4 epochs=8 warmup_epochs=1 patience=4 focal=2.0 label_smoothing=0.0 2>&1 | grep --line-buffered -v '^test '
touch $O/seed$SEED/DONE; rm -rf $J; echo "R10 $SEED DONE $(date +%T)"
