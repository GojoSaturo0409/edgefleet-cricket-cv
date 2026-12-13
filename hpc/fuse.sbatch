#!/bin/bash
#SBATCH --job-name=cv_fuse
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=3000
#SBATCH --time=01:00:00
# Publish the trained models to $ROOT/models and fit the video+pose fusion on VAL.
#   TAG=provisional  human val labels if they are in (fusion choice), weak test labels; metrics go to $RUNS/eval_provisional and must not be reported
#   TAG=final        person-checked val and test labels; metrics go to eval/
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
cd "$REPO"
TAG=${TAG:-provisional}; M=$ROOT/models; mkdir -p "$M/pose_gru" "$M/videomae_outcome"; rm -f "$M/READY_$TAG"
python scripts/select_models.py --runs "$RUNS" --out "$M"   # best detector and seeds by validation score
source "$M/selected.env"; VS=($VIDEO_SEEDS); PS=($POSE_SEEDS)
[[ ${#VS[@]} == 3 && ${#PS[@]} == 3 ]] || { echo "expected 3 seeds each"; exit 1; }
cp "$RUNS/pose/main/${PS[0]}"/{pose_gru.pt,meta.json} "$M/pose_gru/"
cp "$RUNS/video/main/${VS[0]}"/{config.json,meta.json,model.safetensors} "$M/videomae_outcome/"
cp "$WEIGHTS/view_probe.pt" "$M/"
T=(); OUT=$RUNS/eval_provisional
if [[ $TAG != final ]] && compgen -G "data/labels/verified/*review_val*.csv" >/dev/null; then
  python scripts/build_labels.py --data "$DATA" --no-test-human-only --out "$DATA/labels/windows_all.csv" >/dev/null
  T=(--truth "$DATA/labels/windows_all.csv" --weak-test)
fi
if [[ $TAG == final ]]; then
  python scripts/build_labels.py --data "$DATA"
  T=(--truth "$DATA/labels/windows.csv"); OUT=eval
  mkdir -p eval; cp "$M/selection.json" eval/model_selection.json
fi
# Second look for leg byes: round and threshold chosen on val (scripts/select_legbye.py); rounds with < 3 finished seeds are skipped
python scripts/select_legbye.py --runs "$RUNS" --labels "$DATA/labels/windows_all.csv" --candidates ${LB_ROUNDS:-r2 r2x r3x r4x} \
  --out "$M/leg_bye_$TAG" --report "$RUNS/leg_bye_selection_$TAG.json"
U=(); [[ -f "$RUNS/video/unmasked/seed0/pred_test.csv" ]] && U=(--video-unmasked "$RUNS/video/unmasked/seed0")
python scripts/eval_activity.py --video "${VS[@]/#/$RUNS/video/main/}" --pose "${PS[@]/#/$RUNS/pose/main/}" \
  --leg-bye "$M/leg_bye_$TAG" "${U[@]}" "${T[@]}" --out "$OUT" --fusion-out "$M/fusion_$TAG.joblib"
# Release assets for GitHub, fetched by scripts/download_weights.sh
R=${RELEASE:-$HOME/edgefleet/release}; mkdir -p "$R"
cp "$M"/{role_detector.pt,view_probe.pt} "$R/"; cp "$M/fusion_$TAG.joblib" "$R/fusion.joblib"
tar -czf "$R/pose_gru.tar.gz" -C "$M/pose_gru" .; tar -czf "$R/videomae_outcome.tar.gz" -C "$M/videomae_outcome" .
if [[ -d $M/leg_bye_$TAG ]]; then tar -czf "$R/leg_bye.tar.gz" -C "$M/leg_bye_$TAG" --exclude=pred_test.csv .; else rm -f "$R/leg_bye.tar.gz"; fi
[[ $TAG == final ]] && cp "$RUNS/leg_bye_selection_$TAG.json" eval/leg_bye_selection.json
[[ $TAG == final ]] && python scripts/collect_results.py --data "$DATA" --runs "$RUNS"
echo "$SLURM_JOB_ID" >"$M/READY_$TAG"   # hpc/render_relay.sh ships the models to the second render node
echo "FUSE $TAG DONE"
