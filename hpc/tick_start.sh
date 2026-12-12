#!/bin/bash
# Start the self-rescheduling tick on Ada (login node); does nothing if it is already queued.
squeue -h -u "$USER" -n cv_tick -o %i | grep . && { echo "already queued"; exit 0; }
sbatch --output="$HOME/edgefleet/logs/cv_tick.out" --open-mode=append "$HOME/edgefleet/repo/hpc/tick.sbatch"
