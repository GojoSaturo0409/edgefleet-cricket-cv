#!/bin/bash
# Sourced by every sbatch script. Values mirror configs/hpc.yaml.
#
# Storage model on Ada (see configs/hpc.yaml): /share1 is over quota, so all data lives on the
# node-local /scratch of ONE pinned "data node" (DATA_NODE). Every job is submitted with
# --nodelist=$DATA_NODE by hpc/submit.sh. Our QoS caps us at 4 GPUs = one node, so pinning costs
# no parallelism. Code + logs live in $HOME (small, visible from all nodes).
set -euo pipefail

export DATA_NODE=${DATA_NODE:-gnode049}
export REPO=${REPO:-$HOME/edgefleet/repo}
export LOGS=$HOME/edgefleet/logs
export SCR=/scratch/rahulsingal
export ROOT=$SCR/edgefleet                   # data/, weights/, runs/, cache/ live here
export DATA=$ROOT/data
export RUNS=$ROOT/runs
export WEIGHTS=$ROOT/weights
export ENV_DIR=$SCR/envs/cricketcv
export JOB_SCR=$SCR/jobs/${SLURM_JOB_ID:-manual}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}

if [[ "$(hostname -s)" != "$DATA_NODE" && "${ALLOW_OTHER_NODE:-0}" != 1 ]]; then
  echo "[common] WARNING: running on $(hostname -s) but DATA_NODE=$DATA_NODE; data may be missing" >&2
fi

mkdir -p "$JOB_SCR" "$DATA" "$RUNS" "$WEIGHTS" "$ROOT/cache" "$LOGS"

export HF_HOME=$ROOT/cache/hf
export TORCH_HOME=$ROOT/cache/torch
export YOLO_CONFIG_DIR=$ROOT/cache/ultralytics_cfg
export ULTRALYTICS_WEIGHTS=$WEIGHTS/pretrained
export EASYOCR_MODULE_PATH=$ROOT/cache/easyocr
export XDG_CACHE_HOME=$ROOT/cache/xdg
export PIP_CACHE_DIR=$ROOT/cache/pip
export MPLCONFIGDIR=$ROOT/cache/mpl
export WANDB_MODE=offline
export PYTHONNOUSERSITE=1                 # ignore ~/.local site-packages (they shadow env packages)
mkdir -p "$HF_HOME" "$TORCH_HOME" "$YOLO_CONFIG_DIR" "$ULTRALYTICS_WEIGHTS" "$EASYOCR_MODULE_PATH" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"

activate_env() {
  if [[ ! -x "$ENV_DIR/bin/python" ]]; then
    echo "[common] env missing at $ENV_DIR on $(hostname -s): run hpc/submit.sh hpc/env_setup.sbatch" >&2
    return 1
  fi
  # A conda-pack'ed copy (hpc/migrate.sh) ships bin/activate; a directly created prefix env does not.
  if [[ -f "$ENV_DIR/bin/activate" ]]; then
    set +u; source "$ENV_DIR/bin/activate"; set -u
  else
    export PATH=$ENV_DIR/bin:$PATH CONDA_PREFIX=$ENV_DIR
  fi
  export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}
  echo "[common] python=$(command -v python) node=$(hostname -s) gpus=${CUDA_VISIBLE_DEVICES:-none} job=${SLURM_JOB_ID:-}"
}

cleanup_job_scratch() { rm -rf "$JOB_SCR"; }
