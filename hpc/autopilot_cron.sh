#!/bin/bash
# Workstation side of the autopilot: cron runs this every 10 min; it triggers one tick on Ada and logs the result.
L=$HOME/.local/state/edgefleet; mkdir -p "$L"
(( $(date +%s) >= $(date -d '2026-12-13 21:00 +0530' +%s) )) && exit 0
timeout 180 ssh -o BatchMode=yes -o ConnectTimeout=20 rahulsingal@ada-gw1 'bash ~/edgefleet/repo/hpc/autopilot.sh' \
  >"$L/last.txt" 2>&1 || echo "tick failed: exit $? at $(date)" >>"$L/last.txt"
cat "$L/last.txt" >>"$L/autopilot.log"
