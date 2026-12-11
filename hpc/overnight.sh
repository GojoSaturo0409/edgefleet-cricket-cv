#!/bin/bash
# Submit the unattended M2/M3 chain with SLURM dependencies (run on the Ada login node).
#
#   downloads ─► autolabel_events (seg + OCR + Cricsheet + build_labels) ─┬─► packs (review/marker) ─────────┐
#                                                                         ├─► autolabel_persons ─► detector v0 ├─► packs (roles)
#                                                                         ├─► view probe                       │
#                                                                         ├─► pose sequences (2 shards) ─► pose GRU (3 seeds)
#                                                                         └─► clip cache (CPU) ─► VideoMAE (3 seeds)
# Person pre-labels are FPV-only here: outside FPV the geometry prior cannot tell an umpire from "other", and
# training on "everyone is other" in close-ups would teach the detector the wrong thing (human-labelled later).
# Every stage skips finished work, so the whole script can simply be re-run after a fix.
# Usage: bash hpc/overnight.sh [DEP_JOB_ID]     (DEP = job that must end first, e.g. the download job)
set -euo pipefail
cd "$HOME/edgefleet/repo"
S=hpc/submit.sh
dep() { [[ -n "${1:-}" ]] && echo "--dependency=afterany:$1" || true; }
jid() { awk '{print $NF}'; }

A=$(bash $S hpc/autolabel_events.sbatch $(dep "${1:-}") | jid)
P1=$(bash $S hpc/make_packs.sbatch $(dep "$A") | jid)
B=$(ARGS="--other-per-match 0" bash $S hpc/autolabel_persons.sbatch $(dep "$A") | jid)
V=$(bash $S hpc/train_view_probe.sbatch $(dep "$A") --nice=50 | jid)
D=$(bash $S hpc/extract_pose.sbatch $(dep "$A") | jid)
G=$(bash $S hpc/train_pose.sbatch $(dep "$D") | jid)
C=$(bash $S hpc/cache_clips.sbatch $(dep "$A") | jid)
M=$(bash $S hpc/train_video.sbatch $(dep "$C") | jid)
E=$(EXTRA="epochs=60" bash $S hpc/train_detector.sbatch $(dep "$B") --array=0 | jid)
P2=$(bash $S hpc/make_packs.sbatch $(dep "$B") | jid)
echo "autolabel=$A packs=$P1,$P2 persons=$B viewprobe=$V poseseq=$D posegru=$G clipcache=$C video=$M detector=$E" \
  | tee -a "$HOME/edgefleet/logs/overnight_jobs.txt"
squeue -u "$USER" -o "%.10i %.14j %.8T %.10M %R"
