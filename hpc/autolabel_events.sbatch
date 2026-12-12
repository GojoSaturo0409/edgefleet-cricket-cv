#!/bin/bash
#SBATCH --job-name=cv_autolabel
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=30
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
one() {
  local MATCH=$1
  [[ -f "$DATA/raw/$MATCH.mp4" ]] || { echo "skip $MATCH (no video yet)"; return; }
  [[ -f "$DATA/weak_labels/$MATCH.csv" && -z "${FORCE:-}" ]] && { echo "skip $MATCH (done)"; return; }
  [[ -n "${STOP_AFTER:-}" && $(date +%s) -gt $(date -d "$STOP_AFTER" +%s) ]] && { echo "skip $MATCH (past $STOP_AFTER)"; return; }
  echo "== start $MATCH $(date +%T)"
  local G; IFS=, read -ra G <<<"${CUDA_VISIBLE_DEVICES:-0}"   # spread matches over the allocated GPUs
  export CUDA_VISIBLE_DEVICES=${G[$(( $(cksum <<<"$MATCH" | cut -d" " -f1) % ${#G[@]} ))]}
  python scripts/autolabel_events.py --match "$MATCH" --data "$DATA" --cricsheet "$DATA/public/cricsheet" \
    > "$LOGS/autolabel_$MATCH.log" 2>&1 && echo "ok $MATCH $(date +%T)" || echo "FAIL $MATCH (see $LOGS/autolabel_$MATCH.log)"
}
export -f one; export FORCE=${FORCE:-}
# pass 1 (ffmpeg decode + histograms) is CPU-bound; OCR shares the one GPU: run PAR matches at once.
echo $MATCHES | tr ' ' '\n' | xargs -P "${PAR:-8}" -I{} bash -c 'one {}'
python scripts/build_labels.py --data "$DATA" || true   # windows.csv: TEST human-only (for metrics)
python scripts/build_labels.py --data "$DATA" --no-test-human-only --out "$DATA/labels/windows_all.csv" || true  # training input; weak TEST rows only yield predictions
echo "AUTOLABEL DONE"
