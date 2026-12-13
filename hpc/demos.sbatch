#!/bin/bash
#SBATCH --job-name=cv_demos
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=3000
#SBATCH --time=02:00:00
# Demo videos and matching annotation samples from the test runs. final -> samples/, provisional -> ~/edgefleet/demos_provisional
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
TAG=${TAG:-provisional}
if [[ $TAG == final ]]; then V=samples/videos; N=samples/annotations; else V=${DEMOS:-$HOME/edgefleet/demos_provisional}; N=$V; fi
mkdir -p "$V" "$N"
python scripts/make_demos.py --runs "$RUNS/infer_test/$TAG" --weak-labels "$DATA/weak_labels" --out "$V"
python scripts/make_samples.py --runs "$RUNS/infer_test/$TAG" --demos "$V/demos.json" --out "$N"
if [[ $TAG == final ]]; then
  python scripts/failure_cases.py --data "$DATA" --runs "$RUNS/infer_test/final"
  python scripts/collect_results.py --data "$DATA" --runs "$RUNS"
fi
echo "DEMOS $TAG DONE"
