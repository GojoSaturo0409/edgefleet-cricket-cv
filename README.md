# edgefleet-cricket-cv

End-to-end cricket broadcast analysis. Input a raw match video; the pipeline returns:

* **delivery outcomes**: `wide`, `leg_bye`, `boundary_four`, `boundary_six` or `normal`, each with a calibrated confidence;
* **players with roles**: `striker`, `non_striker`, `umpire`, `wicketkeeper` and `other`, each with a box, a track ID and a confidence;
* an **annotated MP4**, per-frame **JSONL/CSV** and a per-delivery **events.json**.

> Research / assessment use only. Raw broadcast footage is **not** redistributed. The repo lists videos by URL
> (`data/sources.csv`) and contains only our labels, derived annotations and short processed demo clips.

<!-- RESULTS: filled from eval/*.json at M5 -->
## Results (test matches only, split by match)

| component | metric | value |
|---|---|---|
| delivery outcome (5-class) | macro-F1 / accuracy / ECE | _pending_ |
| delivery outcome (3-class: wide / leg bye / boundary + normal) | macro-F1 | _pending_ |
| delivery segmentation | recall / precision | _pending_ |
| role detector (YOLO11m fine-tuned) | mAP@50 / mAP@50-95 | _pending_ |
| role refinement (det → +geometry → +temporal) | macro-F1 over roles | _pending_ |
| tracking (BoT-SORT + ReID) | IDF1 / MOTA / ID switches | _pending_ |

Demo videos (all from **test** matches): `samples/videos/demo_wide.mp4`, `demo_legbye.mp4`, `demo_four.mp4`,
`demo_six.mp4` and `demo_full_over.mp4`.

## Quick start

```bash
conda env create -f environment.yml && conda activate cricketcv
bash scripts/download_weights.sh                       # our fine-tuned weights (GitHub release)
bash scripts/download_pretrained.sh                    # third-party starting weights (COCO YOLO11, ...)
python scripts/infer.py --video in.mp4 --out out/      # -> out/{output.mp4, frames.jsonl, frames.csv, events.json}
python scripts/infer.py --video in.mp4 --out out/ --start 600 --duration 120   # a segment only
```

Any config key can be overridden on the command line, e.g. `device=cpu` or `detection.weights=...`. See
`configs/infer.yaml`.

## How it works

```
video ─► [A] shot cuts + view classifier ─► delivery windows (FPV shot + ≤12 s follow-up)
          │
          ├─► [B] YOLO11 role detector ─► BoT-SORT (+ReID, reset per shot) ─► [B3] pitch-geometry prior
          │        × detector probs ─► per-track vote ─► Hungarian (1 striker, 1 non-striker, 1 keeper, ≤2 umpires)
          │
          └─► [C] per window: C1 VideoMAE-B (FPV + follow-up frames, score bug masked)
                              C2 umpire-signal stream (pose keypoints ─► BiGRU / rule baseline)
                              late fusion (logistic regression on val, temperature-calibrated)
                                   ─► [D] renderer + JSONL/CSV/events exporters
```

The outcome is often decided *after* the bowler's-end shot: the umpire signals on a close-up, or the ball
reaches the rope on a wide view. So we classify a **delivery window** rather than a fixed set of frames. The score
bug is used **only to build weak labels**. It is blacked out in every model input, and an ablation shows what
happens if it is not.

## Data

The full card is in [`data/README.md`](data/README.md).

* 32 official-channel videos, about 89 h in total, split **by match** into 21 train, 5 val and 6 test matches.
* **Weak labels** come from two independent sources:
  * the score bug, located automatically and read by EasyOCR, giving run, ball and wicket deltas between deliveries;
  * **Cricsheet** ball-by-ball data, aligned by pre-delivery (runs, wickets, legal balls) state. Where a video's
    metadata is ambiguous, the correct Cricsheet match is chosen by how well its states align with the OCR.
* **Human verification** happens in browser tools under `tools/annotation/`: delivery review, role-box correction,
  track-ID correction and delivery-release marking. Weak-vs-human agreement is reported.
* Test metrics use **human-verified labels only**.

## Repo map

```
configs/        infer.yaml (pipeline), detector.yaml, tracker_botsort.yaml, hpc.yaml
src/cricketcv/  segmentation/ detection/ tracking/ roles/ activity/ viz/ io/ pipeline.py
scripts/        infer.py · download_* · autolabel_* · build_labels.py · match_cricsheet.py · train_* · eval_* · make_demos.py
hpc/            SLURM jobs (Ada, IIIT-H) + overnight.sh dependency chain
tools/annotation/  browser review/correction tools
eval/           metrics JSON/CSV, confusion matrices, failure cases
docs/           technical_report.md, DEVLOG.md, figures/
tests/          pytest for glue code, schemas, metrics
```

## Training and evaluation

All training runs as SLURM jobs on node-local scratch (`hpc/`). To run the whole data and training chain:

```bash
bash hpc/overnight.sh            # autolabel -> packs, persons -> detector, view probe, pose seqs -> pose GRU, VideoMAE x3 seeds
```

Individual steps also run locally, each with a YAML config plus `key=value` overrides and fixed seeds:

```bash
python scripts/autolabel_events.py --match <id> --data $DATA --cricsheet $DATA/public/cricsheet
python scripts/build_labels.py --data $DATA
python scripts/train_detector.py --config configs/detector.yaml model=yolo11m.pt imgsz=1280
python scripts/train_video.py --labels $DATA/labels/windows_all.csv --data $DATA --out runs/video/seed0 seed=0
python scripts/train_pose.py --data $DATA --labels $DATA/labels/windows_all.csv --out runs/pose/seed0 seed=0
python scripts/eval_activity.py --video runs/video/seed{0,1,2} --pose runs/pose/seed{0,1,2} --truth $DATA/labels/windows.csv
python scripts/eval_roles.py --data $DATA --tag finetuned detection.weights=weights/role_detector.pt detection.role_classes=true
python scripts/eval_tracking.py --data $DATA
python scripts/eval_segmentation.py --data $DATA
```

## Acknowledgements and licences

* Footage: official channel uploads, listed in `data/sources.csv`, used for research and assessment only.
* [Cricsheet](https://cricsheet.org) ball-by-ball data (ODC-BY).
* SNOW umpire pose dataset (Ravi et al., 2018).
* FPV Shot Detection annotations (KumailAbb/FPVShotDetection).
* `rokmr/cricket-shot` (Apache-2.0).
* Ultralytics YOLO11 (AGPL-3.0).
* VideoMAE (MCG-NJU).
* DINOv2 (Meta).
* EasyOCR.
* BoT-SORT.

Full references are in `docs/technical_report.md`.
