#!/bin/bash
# One "tick" of the unattended M2/M3 chain. Runs on the Ada login node, does a few seconds of work and exits.
# Called every 10 min by a small self-rescheduling SLURM job (hpc/tick.sbatch).
#
# Each tick submits every stage that is not done, chained with SLURM afterok dependencies, so the chain keeps moving
# even if no further tick ever runs. Later ticks resubmit failed stages (MAX_TRIES attempts) and their dependants.
# A stage you scancel yourself is left alone. State: ~/edgefleet/state/{<stage>.job,.deps,.tries}.
#   touch ~/edgefleet/state/GO      allow submissions (do this once delivery segmentation has been checked)
#   touch ~/edgefleet/state/PAUSE   stop submitting; running jobs are not touched
#   rm ~/edgefleet/state/<stage>.*  force one stage to run again
# Usage: bash hpc/autopilot.sh [--dry-run|--status]
set -uo pipefail
MODE=${1:-}
REPO=${REPO:-$HOME/edgefleet/repo}; ST=${EF_STATE:-$HOME/edgefleet/state}; MAX_TRIES=3
export DATA_NODE=${DATA_NODE:-gnode074}
STOP_AT=$(date -d '2026-12-13 20:00 +0530' +%s)      # repo freeze: nothing new is submitted after this
mkdir -p "$ST"; cd "$REPO" || exit 1
exec 9>"$ST/.lock"; flock -n 9 || { echo "another tick is running"; exit 0; }

# stage | depends on (comma-separated) | script | extra sbatch args | environment (;-separated) | files needed (globs in repo)
# Stages with "files needed" wait for hand-made labels, which the workstation pushes (hpc/autopilot_cron.sh), and run
# again when those files change; the *final stages also run again when the stage before them did.
STAGES=(
  "autolabel||autolabel_events||"
  "gate|autolabel|label_gate||"
  "packs|gate|make_packs||"
  "persons|gate|autolabel_persons||ARGS=--other-per-match 0"
  "poseseq|gate|extract_pose||"
  "clipcache|gate|cache_clips||"
  "posegru|poseseq|train_pose||"
  "video|clipcache|train_video||"
  "detector|persons|train_detector|--array=0|EXTRA=epochs=60"
  "detsweep|persons|train_detector|--array=1-2|EXTRA=epochs=60;SOFT=1"
  "rolepacks|persons|make_packs||"
  "trackpacks|gate|make_track_packs||"
  "cacheraw|clipcache|cache_clips||EXTRA=mask_scorebug=false"
  "videoraw|cacheraw|train_video|--array=0|EXTRA=mask_scorebug=false;TAG=unmasked"
  "fuse|video,posegru,detector,detsweep|fuse||TAG=provisional"
  "infer1|fuse|infer_test||TAG=provisional|$ST/INFER_GO"
  "demos1|infer1|demos||TAG=provisional"
  "fusefinal|fuse,videoraw|fuse||TAG=final|data/labels/verified/*review_val*.csv data/labels/verified/*review_test*.csv"
  "inferfinal|fusefinal|infer_test||TAG=final"
  "demosfinal|inferfinal|demos||TAG=final"
  "evalseg|gate|eval_seg|||data/labels/gt_deliveries/*.csv data/labels/verified/*review_test*.csv"
  "evalroles|fuse,rolepacks|eval_roles|||data/labels/role_corrections/*.json"
  "evaltrack|fuse,trackpacks|eval_track|||data/labels/tracks_raw/*.json"
)

if [[ -n ${MOCK:-} ]]; then   # same chain, tiny data, 1-2 epochs (see hpc/mock.sh)
  STAGES=("mockdata||mock_data||" "${STAGES[@]}" "infer|autolabel|mock_infer||" "mocklabels|packs,rolepacks,trackpacks|mock_labels||")
  for i in "${!STAGES[@]}"; do case ${STAGES[$i]} in
    autolabel*) STAGES[$i]="autolabel|mockdata|autolabel_events||" ;;
    gate*)      STAGES[$i]="gate|autolabel|label_gate||GATE_ARGS=--min-matches 6 --min-train-rows ${MOCK_MIN_ROWS:-5} --min-per-hour ${MOCK_MIN_RATE:-20}" ;;
    posegru*)   STAGES[$i]+="EXTRA=epochs=2 pre_epochs=2" ;;
    videoraw*)  STAGES[$i]="${STAGES[$i]/mask_scorebug=false/mask_scorebug=false epochs=1 accum=1}" ;;
    video*)     STAGES[$i]+="EXTRA=epochs=1 accum=1" ;;
    infer1*|inferfinal*) STAGES[$i]="${STAGES[$i]/infer_test||/infer_test|--array=0|}" ;;   # the one mock test match
    det*)       STAGES[$i]="${STAGES[$i]/epochs=60/epochs=1}" ;;
  esac; done
fi

rd() { cat "$ST/$1" 2>/dev/null || true; }
state() {  # none | active | ok | failed | cancelled | unknown
  local j out; j=$(rd "$1.job"); [[ -z $j ]] && { echo none; return; }
  out=$(sacct -X -n -P -j "$j" -o State 2>/dev/null) || { echo unknown; return; }
  if [[ -z $out ]]; then echo unknown
  elif grep -qE '^(PENDING|RUNNING|REQUEUED|COMPLETING|CONFIGURING|RESIZING|SUSPENDED)' <<<"$out"; then echo active
  elif ! grep -qv '^COMPLETED' <<<"$out"; then echo ok
  elif grep -qvE '^(COMPLETED|CANCELLED)' <<<"$out"; then echo failed
  else echo cancelled; fi
}

allow=1; why=""
[[ -f $ST/GO ]] || { allow=0; why="waiting for GO"; }
[[ -f $ST/PAUSE ]] && { allow=0; why="paused"; }
(( $(date +%s) >= STOP_AT )) && { allow=0; why="past the freeze time"; }
[[ $MODE == --status ]] && { allow=0; why="status only"; }
echo "== $(date '+%F %T') node=$DATA_NODE ${why:+($why)}"

declare -A S
for row in "${STAGES[@]}"; do
  IFS='|' read -r name dep script args envs need <<<"$row"
  s=$(state "$name"); tries=$(rd "$name.tries"); tries=${tries:-0}; note=""
  IFS=, read -ra D <<<"$dep"
  deps=""; for x in "${D[@]}"; do deps+="${deps:+:}$(rd "$x.job")"; done
  sum=""; [[ -n $need ]] && sum=$(cat $need 2>/dev/null | md5sum | cut -c1-32)
  submit=0
  # labels changed since the last attempt: start over with fresh tries
  [[ -n $sum && $s =~ ^(ok|failed)$ && "$(rd "$name.sum")" != "$sum" ]] && { s=none; tries=0; }
  [[ $name == *final && $s == ok && "$(rd "$name.deps")" != "$deps" ]] && { s=none; tries=0; }
  case $s in
    none) submit=1 ;;
    failed) if (( tries < MAX_TRIES )); then submit=1; else note="GAVE UP after $tries tries: needs a look"; fi ;;
    # SLURM cancels a stage when its dependency fails: resubmit only if that dependency has since been resubmitted.
    cancelled) if [[ "$(rd "$name.deps")" != "$deps" ]]; then submit=1; else note="cancelled: left alone"; fi ;;
  esac
  d=()
  if (( submit )); then
    wait=""
    for x in "${D[@]}"; do
      case ${S[$x]} in
        ok) ;;
        active) wait+=":$(rd "$x.job")" ;;
        *) submit=0; note="blocked by $x" ;;
      esac
    done
    [[ -n $wait ]] && d=(--dependency="afterok$wait" --kill-on-invalid-dep=yes)
    for g in $need; do compgen -G "$g" >/dev/null || { submit=0; note="waiting for labels: $g"; break; }; done
  fi
  if (( submit && allow )); then
    # QoS medium allows 20 submitted jobs per user; keep 2 free so the tick (hpc/tick.sbatch) can always rebook itself
    arr=$(grep -oE -- '--array=[0-9]+(-[0-9]+)?' <<<"$args $(grep -m1 '^#SBATCH --array' "hpc/$script.sbatch")" | head -1)
    arr=${arr#*=}; n=1; [[ $arr == *-* ]] && n=$(( ${arr#*-} - ${arr%-*} + 1 ))
    used=$(squeue -h -r -u "$USER" -o %j | grep -vc '^cv_tick$')
    if (( used + n > 18 )); then s=unsubmitted; note="queue full ($used jobs + $n > 18), next tick"
    elif [[ $MODE == --dry-run ]]; then s=active; note="would submit ${d[*]:-}"
    else
      out=$( IFS=';'; for e in $envs; do export "$e"; done; unset IFS; bash hpc/submit.sh "hpc/$script.sbatch" "${d[@]}" $args 2>&1 )
      id=$(sed -n 's/^Submitted batch job \([0-9]*\).*/\1/p' <<<"$out")
      if [[ -n $id ]]; then
        echo "$id" >"$ST/$name.job"; echo "$deps" >"$ST/$name.deps"; [[ -n $sum ]] && echo "$sum" >"$ST/$name.sum"
        [[ $s == cancelled ]] || echo $((tries + 1)) >"$ST/$name.tries"
        s=active; note="submitted $id"
      else
        s=unsubmitted
        # QoS medium allows 20 submitted jobs per user: later stages go in as earlier ones finish
        if grep -q 'job submit limit' <<<"$out"; then note="queue full (20-job limit), next tick"; else note="sbatch refused: $(tail -1 <<<"$out")"; fi
      fi
    fi
  fi
  S[$name]=$s
  printf '%-10s %-11s job=%-8s tries=%s %s\n' "$name" "$s" "$(rd "$name.job")" "$(rd "$name.tries")" "$note"
done
