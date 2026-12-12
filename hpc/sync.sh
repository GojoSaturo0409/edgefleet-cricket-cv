#!/bin/bash
# Push the working tree to Ada (run on the workstation). -O leaves directory mtimes alone: preserving them makes the
# compute nodes' NFS cache believe a directory is unchanged, and jobs then fail to see newly added files.
set -euo pipefail
cd "$(dirname "$0")/.."
H=rahulsingal@ada-gw1
rsync -rlptO --exclude .git --exclude __pycache__ --exclude .pytest_cache --exclude eval ./ $H:edgefleet/repo/
ssh -o BatchMode=yes $H 'cd ~/edgefleet/repo && find . -type d -not -path "*/__pycache__*" -exec touch {} +'
