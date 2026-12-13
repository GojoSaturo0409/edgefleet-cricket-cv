# render_key MODELS TAG LEG_BYE_DIR|null : everything a rendered match depends on, as one hash. Run from the repo root.
render_key() {
  { cat "$1/fusion_$2.joblib" "$1"/{role_detector.pt,view_probe.pt,selected.env} \
    $(find "$1/pose_gru" -name pose_gru.pt | sort) $(find "$1/videomae_outcome" "$1/videomae_vote" -name model.safetensors 2>/dev/null | sort) $([[ $3 == null ]] || echo "$3"/seed*/model.safetensors "$3/meta.json") \
    configs/infer.yaml configs/tracker_botsort.yaml; echo "${ARGS:-}"; } | md5sum | cut -c1-32
}
