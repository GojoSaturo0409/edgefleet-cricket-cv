#!/bin/bash
#SBATCH --job-name=cv_r4x
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --array=0-2
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=3000
#SBATCH --time=04:00:00
set -e
R=/scratch/rahulsingal/edgefleet; O=/scratch/$USER/edgefleet_cricket; T=/scratch/${SRC_USER:-$USER}/edgefleet_cricket/r4_train; S=$SLURM_ARRAY_TASK_ID; J=$O/job_$SLURM_JOB_ID; mkdir -p $O/r4x $J
export PATH=/scratch/rahulsingal/envs/cricketcv/bin:$PATH PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$HOME/edgefleet_cricket_repo/src HF_HOME=$R/cache/hf HF_HUB_OFFLINE=1 MPLCONFIGDIR=$J TMPDIR=$J XDG_CACHE_HOME=$J
cd $HOME/edgefleet_cricket_repo; python scripts/train_video.py --labels $T/labels/windows_r4x.csv --data $T --cache $T/clip_cache_x --out $O/r4x/seed$S seed=$S workers=4
chmod a+rx /scratch/$USER $O; chmod -R a+rX $O/r4x; touch $O/r4x/seed$S/DONE; rm -rf $J
