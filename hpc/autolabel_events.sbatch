#!/bin/bash
#SBATCH --job-name=cv_autolabel
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=3000
#SBATCH --time=24:00:00
# Segment + score-bug OCR + Cricsheet alignment, looping over every match whose video is present
# (one job: QoS medium caps a user at 20 submitted jobs). Done matches are skipped; resubmit
# as more downloads land. MATCHES="a b" restricts the set.  Submit: hpc/submit.sh hpc/autolabel_events.sbatch
set -uo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
MATCHES=${MATCHES:-$(python -c "import csv;print(' '.join(r['match_id'] for r in csv.DictReader(open('data/sources.csv'))))")}
for MATCH in $MATCHES; do
  [[ -f "$DATA/raw/$MATCH.mp4" ]] || { echo "skip $MATCH (no video yet)"; continue; }
  [[ -f "$DATA/weak_labels/$MATCH.csv" ]] && { echo "skip $MATCH (done)"; continue; }
  echo "== $MATCH $(date +%T)"
  python scripts/autolabel_events.py --match "$MATCH" --data "$DATA" --cricsheet "$DATA/public/cricsheet" \
    || echo "FAIL $MATCH"
done
echo "AUTOLABEL DONE"
