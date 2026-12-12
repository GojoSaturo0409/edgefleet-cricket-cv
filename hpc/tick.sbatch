#!/bin/bash
#SBATCH --job-name=cv_tick
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1000
#SBATCH --time=00:30:00
# Keeps the autopilot going without the workstation: books its own next run (10 min later), does one tick, exits.
# Nothing stays running in between. Start: hpc/tick_start.sh   Stop: scancel --name=cv_tick
set -uo pipefail
H=$HOME/edgefleet; export REPO=$H/repo
(( $(date +%s) >= $(date -d '2026-12-13 21:00 +0530' +%s) )) && { echo "past the deadline: chain ends"; exit 0; }
# SLURM_* of this job must not leak into the jobs submitted below
clean() { env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH="$PATH" ${SLURM_CONF:+SLURM_CONF="$SLURM_CONF"} "$@"; }
for _ in $(seq 25); do
  clean squeue -h -u "$USER" -n cv_tick -t PD -o %i | grep -q . && break
  clean sbatch --begin=now+10minutes --output="$H/logs/cv_tick.out" --open-mode=append "$REPO/hpc/tick.sbatch" && break
  sleep 60
done
clean timeout 300 bash "$REPO/hpc/autopilot.sh" 2>&1 | tee "$H/state/last_tick.txt"
