#!/bin/bash
# Full rehearsal of the autopilot chain with real SLURM jobs on a throwaway data root. Real data, runs, logs, review
# packs and autopilot state are not touched. Run on the Ada login node.  bash hpc/mock.sh [--status|--dry-run]
export DATA_NODE=${DATA_NODE:-gnode053} MOCK=1 EF_ROOT=/scratch/rahulsingal/edgefleet_mock EF_STATE=$HOME/edgefleet/state_mock
export EF_LOGS=$HOME/edgefleet/logs_mock PACKS=$HOME/edgefleet/packs_mock
# own copy of the code (push it with hpc/sync.sh repo_mock): the fake labels and metrics of a rehearsal stay in there
export REPO=$HOME/edgefleet/repo_mock RELEASE=$HOME/edgefleet/release_mock DEMOS=$HOME/edgefleet/demos_mock
mkdir -p "$EF_STATE"; touch "$EF_STATE/GO"
exec bash "$REPO/hpc/autopilot.sh" "$@"
