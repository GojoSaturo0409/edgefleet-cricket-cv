#!/bin/bash
#SBATCH --job-name=cv_env
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3000
#SBATCH --time=02:00:00
# Builds the conda env directly on the data node's /scratch, smoke-tests CUDA and pre-downloads
# all pretrained weights. Submit with: hpc/submit.sh hpc/env_setup.sbatch
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
export CONDA_PKGS_DIRS=$SCR/conda_pkgs
mkdir -p "$CONDA_PKGS_DIRS" "$(dirname "$ENV_DIR")"
CONDA=$HOME/miniconda3/bin/conda

# REBUILD=1 wipes the env; otherwise an existing env is repaired in place (much faster).
if [[ "${REBUILD:-0}" == 1 || ! -x "$ENV_DIR/bin/python" ]]; then
  rm -rf "$ENV_DIR"
  $CONDA create -y -p "$ENV_DIR" -c conda-forge --override-channels python=3.11 pip ffmpeg "nodejs>=20"
fi
PY=$ENV_DIR/bin/python
PIPC=(-c "$REPO/constraints.txt")
# Drop anything a previous unconstrained resolve pulled in (CUDA-13 torch stack, CPU onnxruntime).
$PY -m pip list --format=freeze | grep -E '^(nvidia-|cuda-|onnxruntime=)' | cut -d= -f1 | xargs -r $PY -m pip uninstall -y || true
$PY -m pip install --force-reinstall torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
$PY -m pip install -r "$REPO/requirements.txt" "${PIPC[@]}"
# rtmlib/easyocr may drag in CPU onnxruntime, which shadows the GPU build: keep only the GPU one.
$PY -m pip uninstall -y onnxruntime || true
$PY -m pip install --force-reinstall --no-deps "onnxruntime-gpu>=1.19,<1.21"
$PY -m pip freeze > "$REPO/requirements.lock.txt"

$PY - <<'EOF'
import torch, cv2, ultralytics, transformers, decord, onnxruntime as ort
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("ultralytics", ultralytics.__version__, "transformers", transformers.__version__, "ort", ort.get_available_providers())
x = torch.randn(1024, 1024, device="cuda", dtype=torch.half); print("fp16 matmul ok", (x @ x).shape)
EOF

# Portable copy so the env can be moved to another node quickly (hpc/migrate.sh).
"$ENV_DIR/bin/conda-pack" -p "$ENV_DIR" -o "$SCR/envs/cricketcv.tar.gz" --force --n-threads 8 || true

activate_env
bash "$REPO/scripts/download_pretrained.sh"
echo "ENV DONE"
