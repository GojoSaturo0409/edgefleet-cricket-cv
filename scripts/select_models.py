#!/usr/bin/env python
"""Pick the models the pipeline ships, by VALIDATION score only (test is never read here).

  detector  (detector_r2 = trained on the second-generation role labels, hpc/relabel_roles.sbatch; its val mAP uses new
            labels, so the two sweeps are not comparable by mAP. On the same marked val people, role_ablation_val.csv,
            the new detector has macro-F1 0.88 against 0.47.)
            best val mAP50-95 over the sweep in $RUNS/detector_r2/* if it exists, else $RUNS/detector/* (within 0.005 the default yolo11m_1280 wins). If even
            the best is poor (val mAP50 < 0.3) the pipeline falls back to the COCO detector + pitch geometry.
  video     seed with the best val macro-F1;  pose: same.
Writes <out>/selected.env (sourced by the hpc scripts) and <out>/selection.json (for the report).

python scripts/select_models.py --runs $RUNS --out $ROOT/models
"""
import argparse
import csv
import json
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    det = {}
    sweep = next(d for d in (a.runs / "detector_r2", a.runs / "detector") if any(d.glob("*/weights/best.pt")))
    for d in sorted(sweep.iterdir()):
        if not (d / "weights/best.pt").exists() or not (d / "results.csv").exists():
            continue
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(d / "results.csv"))]
        # the epoch Ultralytics keeps as best.pt: highest 0.1 * mAP50 + 0.9 * mAP50-95
        m = max(((float(r["metrics/mAP50(B)"]), float(r["metrics/mAP50-95(B)"])) for r in rows),
                key=lambda x: 0.1 * x[0] + 0.9 * x[1])
        det[d.name] = {"map50": m[0], "map50_95": m[1], "epochs": len(rows)}
    best = max(det, key=lambda k: det[k]["map50_95"] + (0.005 if k == "yolo11m_1280" else 0))
    tuned = det[best]["map50"] >= 0.3
    size = int(best.rsplit("_", 1)[1])
    seeds = {}
    for kind, f in (("video", lambda m: m["best_val_macro_f1"]),
                    ("pose", lambda m: m["results"]["val_macro_f1_gesture"])):
        sc = {p.parent.name: f(json.loads(p.read_text()))
              for p in sorted((a.runs / kind / "main").glob("seed*/meta.json"))}
        seeds[kind] = dict(sorted(sc.items(), key=lambda x: -x[1]))
    shutil.copy(sweep / best / "weights/best.pt", a.out / "role_detector.pt")
    (a.out / "selected.env").write_text(
        f"DET_WEIGHTS={a.out / 'role_detector.pt' if tuned else 'yolo11m.pt'}\n"
        f"DET_ROLES={'true' if tuned else 'false'}\nDET_IMGSZ={size if tuned else 1280}\nTUNED_IMGSZ={size}\n"
        f"VIDEO_SEEDS=\"{' '.join(seeds['video'])}\"\nPOSE_SEEDS=\"{' '.join(seeds['pose'])}\"\n")
    sel = {"detector": best if tuned else "COCO yolo11m + geometry (fine-tuned below val mAP50 0.3)",
           "detector_sweep": sweep.name, "detector_val": det, "video_val_macro_f1": seeds["video"], "pose_val_macro_f1": seeds["pose"]}
    (a.out / "selection.json").write_text(json.dumps(sel, indent=2))
    print(json.dumps(sel, indent=2))


if __name__ == "__main__":
    main()
