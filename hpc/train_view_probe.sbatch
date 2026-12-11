#!/bin/bash
#SBATCH --job-name=cv_viewprobe
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=3000
#SBATCH --time=04:00:00
# DINOv2 linear-probe view classifier on heuristic pseudo-labels (+ human view labels if present).
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
L=""; [[ -f data/labels/views.csv ]] && L="--labels data/labels/views.csv"
python scripts/train_view_probe.py --data "$DATA" --out "$WEIGHTS/view_probe.pt" $L
