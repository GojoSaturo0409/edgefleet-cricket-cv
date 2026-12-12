#!/bin/bash
# Fetch the public datasets used for pretraining / auxiliary supervision. See data/README.md for licences.
# Usage: bash scripts/download_public_datasets.sh <out_dir> [--with-cricketshot]
set -euo pipefail
OUT=${1:?usage: download_public_datasets.sh <out_dir>}
mkdir -p "$OUT"
cd "$OUT"

# 1) SNOW umpire pose dataset (Ravi et al., 2018): Six, No Ball, Out, Wide, No Action + umpire/non-umpire.
if [[ ! -d snow ]]; then
  git clone --depth 1 https://github.com/aaravindravi/A-Dataset-and-Preliminary-Results-for-Umpire-Pose-Detection-Using-SVM-Classification-of-Deep-Feature snow_repo
  mkdir -p snow
  for z in umpire_poses_train umpire_poses_test umpire_non_umpire_train umpire_non_umpire_test; do
    unzip -q -o "snow_repo/data/$z.zip" -d "snow/$z"
  done
  rm -rf snow_repo/.git
fi
echo "[ok] SNOW -> $OUT/snow"

# 2) FPV Shot Detection (Abbas et al.): annotations reference YouTube video ids + frame numbers;
#    frames are rebuilt locally by scripts/rebuild_fpv_dataset.py (images themselves are on IEEE DataPort).
if [[ ! -d fpv_annotations ]]; then
  git clone --depth 1 https://github.com/KumailAbb/FPVShotDetection fpv_annotations
  rm -rf fpv_annotations/.git
fi
echo "[ok] FPV annotations -> $OUT/fpv_annotations"

# 3) Cricsheet ball-by-ball (ODC-BY via cricsheet.org): weak labels for our own footage.
if [[ ! -d cricsheet ]]; then
  mkdir -p cricsheet
  for z in t20s odis tests bbl ntb sat mlc it20s; do
    curl -fsSL -o "cricsheet/${z}_json.zip" "https://cricsheet.org/downloads/${z}_json.zip" || echo "[warn] cricsheet $z missing"
    [[ -f "cricsheet/${z}_json.zip" ]] && unzip -q -o "cricsheet/${z}_json.zip" -d "cricsheet/$z" && rm "cricsheet/${z}_json.zip"
  done
fi
echo "[ok] Cricsheet -> $OUT/cricsheet"

# 4) Roboflow "Cricket Umpire Action Detection" - needs a (free) API key.
if [[ -n "${ROBOFLOW_API_KEY:-}" && ! -d roboflow_umpire ]]; then
  python - <<'EOF'
import os
from roboflow import Roboflow
rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
p = rf.workspace("prabu").project("cricket-umpire-action-detection")
p.version(p.versions()[-1].version).download("yolov8", location="roboflow_umpire")
EOF
else
  echo "[skip] Roboflow umpire set (set ROBOFLOW_API_KEY to fetch)"
fi

# 5) Optional auxiliary: CricShot10-style shot clips from HF (Apache-2.0), used only for 'normal' clips / pretraining.
if [[ "${2:-}" == "--with-cricketshot" && ! -d cricketshot ]]; then
  python -c "from huggingface_hub import hf_hub_download as d; print(d('rokmr/cricket-shot','cricketshot.tar.gz',repo_type='dataset',local_dir='.'))"
  mkdir -p cricketshot && tar -xzf cricketshot.tar.gz -C cricketshot && rm cricketshot.tar.gz
fi
echo "done"
