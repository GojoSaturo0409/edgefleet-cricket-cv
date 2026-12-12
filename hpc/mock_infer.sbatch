#!/bin/bash
#SBATCH --job-name=cv_mockinfer
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=3000
#SBATCH --time=01:00:00
# End-to-end pipeline on 3 minutes of a mock video; fails if any output is missing or no delivery is found.
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
V=$(ls "$DATA"/raw/*.mp4 | head -1); O=$RUNS/infer
python scripts/infer.py --video "$V" --out "$O" --start 60 --duration 180
ls -la "$O"
python - "$O" <<'P'
import json, sys
from pathlib import Path
o = Path(sys.argv[1])
assert all((o / f).stat().st_size > 0 for f in ("output.mp4", "frames.jsonl", "frames.csv", "events.json"))
ev = json.loads((o / "events.json").read_text())
d = ev["deliveries"] if isinstance(ev, dict) else ev
persons = sum(len(json.loads(l)["persons"]) for l in open(o / "frames.jsonl"))
print("deliveries", len(d), "person boxes", persons)
assert d and persons
P
echo "MOCK INFER DONE"
