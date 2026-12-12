#!/bin/bash
# Usage: hpc/submit.sh <script.sbatch> [extra sbatch args...]
# Pins the job to the data node (node-local /scratch holds all data) and keeps us off gnode001-044.
# Override the node with DATA_NODE=gnodeXXX hpc/submit.sh ...
set -euo pipefail
DATA_NODE=${DATA_NODE:-gnode074}
script=$1; shift
LOGD=${EF_LOGS:-$HOME/edgefleet/logs}
mkdir -p "$LOGD"
exec sbatch --nodelist="$DATA_NODE" --exclude='gnode[001-012,016-017,020-023,025-038,040-044]' \
  --export=ALL,DATA_NODE="$DATA_NODE" \
  --output="$LOGD/%x_%j_%a.out" "$@" "$script"
