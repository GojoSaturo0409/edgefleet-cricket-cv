#!/bin/bash
#SBATCH --job-name=cv_public
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=3000
#SBATCH --time=03:00:00
# Fetch public datasets (SNOW, FPV annotations, Cricsheet, optional Roboflow/CricShot) into $DATA/public
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
bash "$REPO/scripts/download_public_datasets.sh" "$DATA/public" --with-cricketshot
