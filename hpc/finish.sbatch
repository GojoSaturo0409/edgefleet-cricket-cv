#!/bin/bash
#SBATCH --job-name=cv_finish
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1500
#SBATCH --time=07:30:00
# Last day, unattended: waits for the leg-bye rounds, then submits fuse -> render -> demos (TAG=final). If a later round
# finishes before LAST, it does so again; matches whose models did not change are not rendered twice.
#   R2X_JOB=<job id>   LAST=17:15
set -uo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
cd "$REPO"; LAST=$(date -d "2026-12-13 ${LAST:-17:15} +0530" +%s); ST=$HOME/edgefleet/state
clean() { env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH="$PATH" ${SLURM_CONF:+SLURM_CONF="$SLURM_CONF"} "$@"; }
seeds() { ls "$RUNS/video/$1"/seed*/pred_test.csv 2>/dev/null | wc -l; }
active() { clean squeue -h -j "$1" 2>/dev/null | grep -q .; }
chain() {
  local f i d
  f=$(clean TAG=final bash hpc/submit.sh hpc/fuse.sbatch | grep -oE '[0-9]+$')
  i=$(clean TAG=final bash hpc/submit.sh hpc/infer_test.sbatch --dependency=afterok:$f --kill-on-invalid-dep=yes | grep -oE '[0-9]+$')
  d=$(clean TAG=final bash hpc/submit.sh hpc/demos.sbatch --dependency=afterany:$i | grep -oE '[0-9]+$')
  echo "$f $i $d" >"$ST/finish.jobs"; echo "$(date +%T) submitted final chain ($1): fuse $f, render $i, demos $d"
}
until [[ -f $ST/CACHES_READY ]]; do sleep 60; (( $(date +%s) > LAST )) && break; done
echo "$(date +%T) analysis caches: $(ls "$RUNS/infer_test/cache" | wc -l)"
while active "$R2X_JOB" && (( $(date +%s) < LAST )); do sleep 60; done
echo "$(date +%T) r2x seeds $(seeds r2x)"
chain "r2x seeds: $(seeds r2x)"
while (( $(date +%s) < LAST )); do
  if [[ $(seeds r3x) == 3 ]]; then
    # another final run only if validation prefers the new round
    activate_env >/dev/null
    python scripts/select_legbye.py --runs "$RUNS" --labels "$DATA/labels/windows_all.csv" --candidates r2 r2x r3x \
      --out "$ROOT/models/leg_bye_check" --report "$RUNS/leg_bye_selection_check.json" >/dev/null
    if grep -q '"chosen": "r3x"' "$RUNS/leg_bye_selection_check.json"; then
      read -r f i d <"$ST/finish.jobs"; clean scancel "$f" "$i" "$d"; sleep 20
      rm -rf "$RUNS/infer_test/final_before_r3x"; mv "$RUNS/infer_test/final" "$RUNS/infer_test/final_before_r3x" 2>/dev/null
      chain "r3x"
    else echo "$(date +%T) r3x is not better on val: final run stays"; fi
    break
  fi
  sleep 60
done
echo "$(date +%T) FINISH DRIVER DONE"
