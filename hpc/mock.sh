#!/bin/bash
# Full rehearsal of the autopilot chain with real SLURM jobs on a throwaway data root. Real data, runs, logs, review
# packs and autopilot state are not touched. Run on the Ada login node.  bash hpc/mock.sh [--status|--dry-run]
export DATA_NODE=${DATA_NODE:-gnode053} MOCK=1 EF_ROOT=/scratch/rahulsingal/edgefleet_mock EF_STATE=$HOME/edgefleet/state_mock
export EF_LOGS=$HOME/edgefleet/logs_mock PACKS=$HOME/edgefleet/packs_mock
mkdir -p "$EF_STATE"; touch "$EF_STATE/GO"
exec bash "$HOME/edgefleet/repo/hpc/autopilot.sh" "$@"
