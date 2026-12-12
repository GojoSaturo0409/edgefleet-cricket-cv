#!/bin/bash
# Copy the data root (+ packed env) from one node's /scratch to another, e.g. when the data node's GPUs are taken.
# Usage (login node): bash hpc/migrate.sh gnode049 gnode084        then: DATA_NODE=gnode084 hpc/submit.sh ...
# Runs a small job on the destination that pulls from the source over ssh (allowed while we hold a job on the
# source node). Large files go in 6 parallel rsync streams (~58 MB/s each, ssh-bound); re-running is incremental.
# The source copy is left in place (nothing is deleted).
set -euo pipefail
src=$1; dst=$2
srun -A research -p u22 --qos=medium --nodelist="$dst" -n 1 -c 8 --mem=16G -t 04:00:00 -J cv_migrate bash -c "
  set -e
  R=/scratch/rahulsingal
  mkdir -p \$R/edgefleet \$R/envs
  # small stuff + directory tree first (everything except raw videos and the clip cache)
  rsync -a --exclude data/raw --exclude data/clip_cache $src:\$R/edgefleet/ \$R/edgefleet/
  mkdir -p \$R/edgefleet/data/raw
  ssh $src 'cd /scratch/rahulsingal/edgefleet/data/raw && ls | grep -v \"\\.part\$\"' \
    | xargs -P 6 -I{} rsync -a $src:\$R/edgefleet/data/raw/{} \$R/edgefleet/data/raw/{}
  if [[ ! -x \$R/envs/cricketcv/bin/python ]]; then
    rsync -a $src:\$R/envs/cricketcv.tar.gz \$R/envs/
    mkdir -p \$R/envs/cricketcv
    tar -xzf \$R/envs/cricketcv.tar.gz -C \$R/envs/cricketcv
    PATH=\$R/envs/cricketcv/bin:\$PATH \$R/envs/cricketcv/bin/conda-unpack   # its shebang is \"env python\"
  fi
  \$R/envs/cricketcv/bin/python -c 'import torch, ultralytics; print(\"env ok\", torch.__version__)'
  du -sh \$R/edgefleet/data/raw; ls \$R/edgefleet/data/raw | wc -l
"
echo "migrated $src -> $dst; now use DATA_NODE=$dst hpc/submit.sh ..."
