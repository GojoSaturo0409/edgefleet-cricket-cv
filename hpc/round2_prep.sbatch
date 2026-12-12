#!/bin/bash
#SBATCH --job-name=cv_r2prep
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=20
#SBATCH --mem-per-cpu=3800
#SBATCH --time=04:00:00
# Second training round: identify the added matches, build their labels, extract keypoints and cache clips.
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
python scripts/resolve_matches.py --data "$DATA" --cricsheet "$DATA/public/cricsheet"
L=$DATA/labels/windows_r2.csv
python scripts/build_labels.py --data "$DATA" --no-test-human-only --out "$L" > /dev/null
# Every event of the added matches, but only 35% of their normal balls: training draws the classes equally often anyway.
python - "$L" <<'P'
import csv, sys, zlib
from collections import Counter
p = sys.argv[1]
R = list(csv.DictReader(open(p)))
keep = [r for r in R if not (r["match_id"].startswith("r2_") and r["label"] == "normal"
                            and zlib.crc32(f"{r['match_id']}:{r['delivery_id']}".encode()) % 100 >= 35)]
with open(p, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(R[0])); w.writeheader(); w.writerows(keep)
print("train windows", {k: v for k, v in Counter(r["label"] for r in keep if r["split"] == "train").items()})
P
IFS=, read -ra G <<<"$CUDA_VISIBLE_DEVICES"; pids=()
for i in 0 1; do
  CUDA_VISIBLE_DEVICES=${G[$i]} python scripts/extract_pose_sequences.py --labels "$L" --data "$DATA" --shard "$i/2" & pids+=($!)
done
python scripts/train_video.py --labels "$L" --data "$DATA" --out "$RUNS/video/_cache" cache_only=true workers=14
for p in "${pids[@]}"; do wait "$p"; done
echo "ROUND 2 PREP DONE"
