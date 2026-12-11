#!/bin/bash
# Usage: hpc/submit.sh <script.sbatch> [extra sbatch args...]
# Pins the job to the data node (node-local /scratch holds all data) and keeps us off gnode001-044.
# Override the node with DATA_NODE=gnodeXXX hpc/submit.sh ...
set -euo pipefail
DATA_NODE=${DATA_NODE:-gnode049}
script=$1; shift
mkdir -p "$HOME/edgefleet/logs"
exec sbatch --nodelist="$DATA_NODE" --exclude='gnode[001-012,016-017,020-023,025-038,040-044]' \
  --export=ALL,DATA_NODE="$DATA_NODE" \
  --output="$HOME/edgefleet/logs/%x_%j_%a.out" "$@" "$script"
