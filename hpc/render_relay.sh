#!/bin/bash
# Runs on the second render node. Ships the final models there whenever hpc/fuse.sbatch publishes new ones, and sends finished
# matches back to the data node. hpc/render_remote.sbatch does the rendering.  RENDER_USERS="user1 user2"
R=/scratch/rahulsingal/edgefleet; S="ssh -o StrictHostKeyChecking=no -o BatchMode=yes"; N=${DATA_NODE:-gnode074}; Q=$R/runs/infer_test/remote
$S $N mkdir -p $Q; last=; END=$(( $(date +%s) + 8*3600 ))
while (( $(date +%s) < END )); do
  id=$($S $N cat $R/models/READY_final 2>/dev/null)
  if [[ -n $id && $id != "$last" && -f $R/RENDER_OK ]]; then
    D=$R/models_$id; mkdir -p $D
    rsync -a -e "$S" $N:$R/models/{fusion_final.joblib,role_detector.pt,view_probe.pt,selected.env,pose_gru,videomae_outcome,videomae_vote} $D/ &&
      { ! $S $N test -d $R/models/leg_bye_final || rsync -a -e "$S" $N:$R/models/leg_bye_final $D/; } &&
      { mkdir -p $R/models; cp $D/role_detector.pt $R/models/; chmod -R a+rX $D $R/models;   # selected.env names this path
        last=$id; echo "SHIPPED $id $(date +%T)"; }
  fi
  for d in $(for u in $RENDER_USERS; do ls -d /scratch/$u/edgefleet_cricket/out/*/*/ 2>/dev/null; done); do
    m=$(basename $d); t=/tmp/relay_${SLURM_JOB_ID}_$(md5sum <<<"$d" | cut -c1-12)
    [[ -f $d/.claim && ! -f $t.c ]] && rsync -a -e "$S" $d/.claim $N:$Q/claim_$m && touch $t.c && echo "started $m $(date +%T)"
    [[ -f $d/.key && ! -f $t.k ]] && $S $N "rm -rf $Q/.in_$m" && rsync -a --exclude .claim -e "$S" $d $N:$Q/.in_$m/ &&
      $S $N "rm -rf $Q/$m; mv $Q/.in_$m $Q/$m" && touch $t.k && echo "SENT $m $(date +%T)"
  done
  sleep 15
done
