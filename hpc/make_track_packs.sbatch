#!/bin/bash
#SBATCH --job-name=cv_trackpk
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=3000
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
# Pre-labelled 12 s clips from three test matches for hand-correcting track IDs -> ~/edgefleet/packs/tracks_test.
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
P=${PACKS:-$HOME/edgefleet/packs}/tracks_test; mkdir -p "$P"
python - "$DATA" <<'P' | while read -r M S; do
import csv, json, sys
from pathlib import Path
n = 0
for r in csv.DictReader(open("data/sources.csv")):
    p = Path(sys.argv[1]) / "seg" / f"{r['match_id']}.json"
    if r["split"] != "test" or r["kind"] != "full_match" or not p.exists() or n == 3:
        continue
    j = json.loads(p.read_text())
    w = [w for w in j["windows"] if w["end"] - w["start"] >= 10 * j["fps"]]   # a full run-up plus follow-up
    if w:
        w = min(w, key=lambda w: abs(w["start"] - 0.45 * j["n_frames"]))
        print(r["match_id"], round(w["start"] / j["fps"], 2))
        n += 1
P
  python tools/annotation/make_track_pack.py make --data "$DATA" --match "$M" --start-s "$S" --out "$P" </dev/null
done
[[ -n "$(ls "$P"/*/track_review.html)" ]] && echo "TRACK PACKS DONE"
