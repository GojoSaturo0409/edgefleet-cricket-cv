#!/bin/bash
#SBATCH --job-name=cv_finish4
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=3000
#SBATCH --time=07:00:00
# Round 4 arrives after the main final run. If validation prefers it, score, render and cut demos again; else change nothing.
# The earlier renders are kept in infer_test/final_before_r4x.   LAST: latest start of the second run (IST)
set -uo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"; LAST=$(date -d "2026-12-13 ${LAST:-20:00} +0530" +%s); ST=$HOME/edgefleet/state
clean() { env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH="$PATH" ${SLURM_CONF:+SLURM_CONF="$SLURM_CONF"} "$@"; }
until [[ $(ls "$RUNS"/video/r4x/seed*/pred_test.csv 2>/dev/null | wc -l) == 3 ]]; do
  (( $(date +%s) > LAST )) && { echo "$(date +%T) round 4 not ready in time: final run stays"; exit 0; }
  sleep 30
done
python scripts/select_legbye.py --runs "$RUNS" --labels "$DATA/labels/windows_all.csv" --candidates r2 r2x r3x r4x \
  --out "$ROOT/models/leg_bye_check4" --report "$RUNS/leg_bye_selection_check4.json"
grep -q '"chosen": "r4x"' "$RUNS/leg_bye_selection_check4.json" || { echo "$(date +%T) r4x is not the best on val: final run stays"; exit 0; }
# the first driver must not submit on top of this
while clean squeue -h -u "$USER" -n cv_finish | grep -q .; do sleep 20; done
if [[ -f $ST/finish.jobs ]]; then read -r f i d <"$ST/finish.jobs"; clean scancel "$f" "$i" "$d"; sleep 30; fi
rm -rf "$RUNS/infer_test/final_before_r4x"; mv "$RUNS/infer_test/final" "$RUNS/infer_test/final_before_r4x" 2>/dev/null
f=$(clean TAG=final bash hpc/submit.sh hpc/fuse.sbatch | grep -oE '[0-9]+$')
i=$(clean TAG=final bash hpc/submit.sh hpc/infer_test.sbatch --dependency=afterok:$f --kill-on-invalid-dep=yes | grep -oE '[0-9]+$')
d=$(clean TAG=final bash hpc/submit.sh hpc/demos.sbatch --dependency=afterany:$i | grep -oE '[0-9]+$')
echo "$f $i $d" >"$ST/finish.jobs"; echo "$(date +%T) round 4 chosen: fuse $f, render $i, demos $d"
