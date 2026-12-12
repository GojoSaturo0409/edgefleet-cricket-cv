#!/bin/bash
#SBATCH --job-name=cv_mockdata
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=3000
#SBATCH --time=00:30:00
# Builds the throwaway mock data root: the same 10 minutes of 3 train, 2 val and 1 test full matches.
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
[[ "$ROOT" == *_mock ]] || { echo "refusing: ROOT=$ROOT is not a mock root"; exit 1; }
mkdir -p "$DATA/raw"; ln -sfn "$MAIN_ROOT/data/public" "$DATA/public"
cd "$REPO"
python - <<'P' | while read -r m; do
import csv, os
want = {"train": 3, "val": 2, "test": 1}
for r in csv.DictReader(open("data/sources.csv")):
    ok = r["kind"] == "full_match" and os.path.exists(f"{os.environ['MAIN_ROOT']}/data/raw/{r['match_id']}.mp4")
    if ok and want[r["split"]] > 0:
        want[r["split"]] -= 1
        print(r["match_id"])
P
  [[ -f "$DATA/raw/$m.mp4" ]] || ffmpeg -nostdin -v error -ss 2400 -t 600 -i "$MAIN_ROOT/data/raw/$m.mp4" -c copy "$DATA/raw/$m.mp4"
  echo "$m $(stat -c %s "$DATA/raw/$m.mp4")"
done
[[ $(ls "$DATA"/raw/*.mp4 | wc -l) == 6 ]] && echo "MOCK DATA DONE"
