#!/bin/bash
# Move the data root (+ packed env) from one node's /scratch to another, if the data node gets congested.
# Usage (from the login node): hpc/migrate.sh gnode049 gnode061
# Runs a tiny job on the destination node that pulls from the source node over ssh.
set -euo pipefail
src=$1; dst=$2
srun -A research -p u22 --qos=medium --nodelist="$dst" -c 4 --mem=12G -t 04:00:00 bash -c "
  set -e
  mkdir -p /scratch/rahulsingal/envs
  rsync -a $src:/scratch/rahulsingal/edgefleet/ /scratch/rahulsingal/edgefleet/
  rsync -a $src:/scratch/rahulsingal/envs/cricketcv.tar.gz /scratch/rahulsingal/envs/
  mkdir -p /scratch/rahulsingal/envs/cricketcv
  tar -xzf /scratch/rahulsingal/envs/cricketcv.tar.gz -C /scratch/rahulsingal/envs/cricketcv
  /scratch/rahulsingal/envs/cricketcv/bin/conda-unpack
"
echo "migrated; now use DATA_NODE=$dst hpc/submit.sh ..."
