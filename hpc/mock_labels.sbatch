#!/bin/bash
#SBATCH --job-name=cv_mocklabels
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --exclude=gnode[001-012,016-017,020-023,025-038,040-044]
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=3000
#SBATCH --time=00:20:00
# Rehearsal only: INVENTED reviewer files in the formats the labelling pages save, sent through the real importer.
set -euo pipefail
source "$HOME/edgefleet/repo/hpc/common.sh"
activate_env
[[ "$ROOT" == *_mock && "$REPO" == *_mock ]] || { echo "refusing: not a mock root"; exit 1; }
cd "$REPO"
I=$JOB_SCR/inbox; mkdir -p "$I"
python - "$DATA" "$PACKS" "$I" <<'P'
import csv, json, sys
from itertools import cycle
from pathlib import Path
data, packs, out = map(Path, sys.argv[1:])
labs = cycle(["normal", "boundary_four", "wide", "normal", "boundary_six", "leg_bye", "not_delivery"])
R = {"val": [], "test": []}
for f in sorted((data / "weak_labels").glob("*.csv")):
    for r in csv.DictReader(open(f)):
        if r["split"] in R:
            R[r["split"]].append(r)
for s, rows in R.items():
    L = ["match_id,delivery_id,start_frame,end_frame,weak_label,verified_label"]
    L += [",".join([r["match_id"], r["delivery_id"], r["start_frame"], r["end_frame"], r["weak_label"], next(labs)]) for r in rows]
    (out / f"verified_labels_review_{s}.csv").write_text("\n".join(L))
for m in {r["match_id"] for r in R["test"]}:
    t = [float(r["start_s"]) + 1 for r in R["test"] if r["match_id"] == m]
    (out / f"gt_{m}.csv").write_text("\n".join(["match_id,span_start_s,span_end_s,time_s"] + [f"{m},0,600,{x:.2f}" for x in t]))
items = json.loads((packs / "roles_test/items.json").read_text())
(out / "role_corrections_roles_test.json").write_text(json.dumps(
    {i["name"]: {"boxes": i["boxes"], "edits": 0, "seconds": 1} for i in items}))
for p in (packs / "tracks_test").glob("*/prelabels.json"):
    (out / f"{p.parent.name}.json").write_text(json.dumps(json.loads(p.read_text())["frames"]))
P
ls -la "$I"
python tools/annotation/import_labels.py "$I" data/labels
echo "MOCK LABELS DONE"
