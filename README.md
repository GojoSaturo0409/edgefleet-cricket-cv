# edgefleet-cricket-cv

End-to-end cricket broadcast analysis. Input a raw match video; the pipeline returns:

* **delivery outcomes**: `wide`, `leg_bye`, `boundary_four`, `boundary_six` or `normal`, each with a calibrated confidence;
* **players with roles**: `striker`, `non_striker`, `umpire`, `wicketkeeper` and `other`, each with a box, a track ID and a confidence;
* an **annotated MP4**, per-frame **JSONL/CSV** and a per-delivery **events.json**.

![Pipeline output: a leg bye, a wide, a four and a six from matches no model was trained on](docs/figures/demo.gif)

> Research / assessment use only. Raw broadcast footage is **not** redistributed. The repo lists videos by URL
> (`data/sources.csv`) and contains only our labels, derived annotations and short processed demo clips.

## Highlights

* **Finds the balls**: 164 of 168 live deliveries in five full test matches (97.6%).
* **Reliable calls**: when it calls a wide, a four or a six on the test matches, it is right 97% of the time (149 of 154). F1 is 0.86, 0.89 and 0.93.
* **Leg byes, the hardest class**: 29 of 55 found in a separate leg-bye test, up from 2 with our first models, with no false alarm on 55 look-alike singles.
* **Knows who is who**: role macro-F1 0.855, against 0.442 for a stock detector with hand-written position rules.
* **Own data**: 58 broadcasts (about 208 h), labelled semi-automatically (94% agreement with a human reviewer) and split by match.

## Results

Measured on 6 test matches that were never used for training or for choosing models. Most test labels were
**suggested by a model and then checked by a person**; they were not labelled blind
([how the labels were made](data/README.md#4-how-the-labels-were-made)).

| component | metric | value |
|---|---|---|
| delivery outcome, 5 classes (406 deliveries) | macro-F1 / accuracy / ECE | 0.790 / 0.899 / 0.041 |
| the same, from the full pipeline's own output (same call on 403 of 406) | macro-F1 / accuracy / ECE | 0.777 / 0.902 / 0.038 |
| delivery outcome, 3 classes (wide / leg bye / boundary) + normal | macro-F1 / accuracy | 0.764 / 0.906 |
| delivery detection, 5 full matches | recall | 164 of 168 (0.976) |
| delivery detection, fast-cut highlights video | recall | 44 of 86 |
| delivery detection, all 6 | precision | 0.816 |
| role detector (YOLO11m, fine-tuned), 300 images | mAP@50 / mAP@50-95 | 0.842 / 0.761 |
| player roles (detector → + track vote and one-per-role assignment), 300 images | macro-F1, 4 named roles | 0.841 → 0.855 |
| tracking (BoT-SORT + ReID), 3 clips | IDF1 / MOTA / ID switches | 0.641 / 0.680 / 30 |

| outcome | precision | recall | F1 | test deliveries |
|---|---|---|---|---|
| normal | 0.88 | 0.98 | 0.92 | 218 |
| wide | 0.96 | 0.77 | 0.86 | 35 |
| **leg bye** | 0.33 | 0.38 | **0.35** | **8** |
| four | 0.97 | 0.82 | 0.89 | 101 |
| six | 0.98 | 0.89 | 0.93 | 44 |

**Limitations**

* **Leg byes are only partly solved**: 3 of 8 found on the test matches, with 6 false alarms (2 and 4 in the full pipeline's output), and 18 of 71 on the larger validation set. Often nothing on screen shows what it was.
* **The test set is small**: the 95% interval of the macro-F1 is 0.72 to 0.85. It also holds more events than a real match, so full-match accuracy would differ.
* **Fast-cut highlights lose about half their deliveries**, and an unfamiliar league scored lower on validation (0.72 against 0.85).
* **The umpire-signal stream adds almost nothing** to the video model (0.716 against 0.714).
* **A stock COCO detector tracks better** (IDF1 0.688, MOTA 0.790), but it has no cricket roles.

The [technical report](docs/technical_report.md) ([PDF](docs/technical_report.pdf)) has the method, ablations and limitations; the [appendix](docs/technical_appendix.md) has every experiment, including
those that did not work.

## Demo videos

All from matches no model was trained on: the six test matches, and for the leg bye the separate leg-bye test. The single-ball clips are balls the pipeline got right, so they show the output, not the typical accuracy.

| video | what it shows | confidence |
|---|---|---|
| [demo_wide.mp4](samples/videos/demo_wide.mp4) | wide, with the umpire's signal | 1.00 |
| [demo_legbye.mp4](samples/videos/demo_legbye.mp4) | leg bye, with the umpire tapping his raised knee | 0.96 |
| [demo_four.mp4](samples/videos/demo_four.mp4) | four; the ball runs to the rope | 0.99 |
| [demo_six.mp4](samples/videos/demo_six.mp4) | six into the crowd | 0.99 |
| [demo_full_over.mp4](samples/videos/demo_full_over.mp4) | five balls in a row: three fours and a dot ball called correctly, one dot ball wrongly called a leg bye (0.54), plus a replay wrongly counted as a ball | |

Sample JSON and CSV output for the four single-ball clips is in [samples/annotations](samples/annotations).
[Ten failure cases](eval/failure_cases/README.md) show where it goes wrong.

## Quick start

```bash
conda env create -f environment.yml && conda activate cricketcv
bash scripts/download_weights.sh                       # our trained weights (GitHub release) -> weights/
python scripts/infer.py --video in.mp4 --out out/      # -> out/{output.mp4, frames.jsonl, frames.csv, events.json}
python scripts/infer.py --video in.mp4 --out out/ --start 600 --duration 120   # a segment only
```

* Needs a CUDA 12 GPU; add `device=cpu` to run without one, much more slowly. On an RTX 2080 Ti it ran at 0.4 to 1.6
  times real-time speed on the six test videos, so a 3-hour match takes about 2 to 4 hours.
* If our weights are missing, the run stops and says so. The pose and DINOv2 models download themselves on first use.
* Any key in `configs/infer.yaml` can be overridden on the command line, e.g. `render.enabled=false`.

## How it works

```
video ─► [A] shot cuts + view classifier ─► delivery windows (FPV shot + ≤12 s follow-up)
          │
          ├─► [B] YOLO11 role detector ─► BoT-SORT (+ReID, reset per shot) ─► [B3] per-track role vote
          │        ─► Hungarian assignment (1 striker, 1 non-striker, 1 keeper, ≤2 umpires)
          │
          └─► [C] per window: C1 nine VideoMAE-B models (FPV + follow-up frames, score bug masked)
                              C2 umpire-signal stream (pose keypoints ─► BiGRU / rule baseline)
                              late fusion (rule chosen on val by leave-one-match-out)
                              second look at "normal" balls for leg byes (3 of the nine models, four shifted clips per ball)
                                   ─► [D] renderer + JSONL/CSV/events exporters
```

The outcome is often decided *after* the bowler's-end shot: the umpire signals on a close-up, or the ball
reaches the rope on a wide view. So we classify a **delivery window** rather than a fixed set of frames. The score
bug is used **only to build weak labels** and is blacked out in the outcome models' input. A model trained without
the blackout did no better (0.695, one seed, against 0.714), so reading the score is not what drives the results.

We also built a pitch-geometry prior for the roles. The stock detector needs it, because it only knows "person". With our
fine-tuned detector it **lowers** role F1 (0.882 → 0.788 on validation, 0.841 → 0.707 on test), so it is off by default.

## Data

The full card, including exactly who or what made each label, is in [`data/README.md`](data/README.md).

* **58 videos from official channels**, about 208 h, split **by match**: 47 train, 5 validation, 6 test. 26 of the train
  videos were added in a second round.
* **Training labels are automatic.** The score bug is read with EasyOCR and aligned to
  [Cricsheet](https://cricsheet.org) ball-by-ball records. A reviewer agreed with 324 of 345 such labels on validation (94%).
* **Validation and test labels were reviewed by a person**: 399 and 523 clips. On test, model suggestions were shown for
  462 clips and 459 of them were kept, so the remaining error rate is not known.
* **Role boxes, track IDs and delivery marks** on test were pre-labelled by a model and then checked by a person.

## Repo map

```
configs/        infer.yaml (pipeline), detector.yaml, tracker_botsort.yaml, hpc.yaml
src/cricketcv/  segmentation/ detection/ tracking/ roles/ activity/ viz/ io/ pipeline.py
scripts/        infer.py · download_* · autolabel_* · build_labels.py · match_cricsheet.py · train_* · eval_* · make_demos.py
hpc/            SLURM jobs (Ada, IIIT-H) + autopilot.sh: self-restarting job chain
tools/annotation/  browser review/correction tools
eval/           metrics JSON/CSV, confusion matrices, failure cases
docs/           technical_report.md, DEVLOG.md, figures/
tests/          pytest for glue code, schemas, metrics
```

## Training and evaluation

All training runs as SLURM jobs on node-local scratch (`hpc/`). To run the whole data and training chain:

```bash
bash hpc/tick_start.sh           # autolabel -> packs, persons -> detector, view probe, pose seqs -> pose GRU, VideoMAE x3 seeds
```

Individual steps also run locally, each with a YAML config plus `key=value` overrides and fixed seeds:

```bash
python scripts/autolabel_events.py --match <id> --data $DATA --cricsheet $DATA/public/cricsheet
python scripts/build_labels.py --data $DATA
python scripts/train_detector.py --config configs/detector.yaml model=yolo11m.pt imgsz=960
python scripts/train_video.py --labels $DATA/labels/windows_all.csv --data $DATA --out runs/video/seed0 seed=0
python scripts/train_pose.py --data $DATA --labels $DATA/labels/windows_all.csv --out runs/pose/seed0 seed=0
# r7 (second look for leg byes, also votes in the main decision): earlier round's models trained on with the hard negatives (appendix §5.2)
python scripts/train_video.py --labels data/labels/windows_r7.csv --data $DATA --out runs/video/r7/seed0 seed=0 backbone=<earlier round>/seed0 lr=1e-5 head_lr=1e-4 epochs=8
python scripts/eval_activity.py --video runs/video/seed{0,1,2} --pose runs/pose/seed{0,1,2} --truth $DATA/labels/windows.csv
python scripts/eval_detector.py --data $DATA --weights weights/role_detector.pt --imgsz 960
python scripts/eval_roles.py --data $DATA --tag finetuned
python scripts/eval_tracking.py --data $DATA
python scripts/eval_segmentation.py --data $DATA
```

## Acknowledgements and licences

Our code is released under **[AGPL-3.0](LICENSE)**, as Ultralytics YOLO11 requires.

* Footage: official channel uploads, listed in `data/sources.csv`, used for research and assessment only.
* [Cricsheet](https://cricsheet.org) ball-by-ball data (ODC-BY).
* SNOW umpire pose dataset (Ravi et al., 2018). Published without a licence file; used for research, with citation.
* Ultralytics YOLO11 (AGPL-3.0).
* VideoMAE (MCG-NJU), checkpoint licensed CC-BY-NC-4.0 (non-commercial).
* DINOv2 (Meta, Apache-2.0).
* EasyOCR (Apache-2.0).
* BoT-SORT (Aharon et al., 2022), through Ultralytics.

The VideoMAE checkpoint is non-commercial, so the trained outcome model is too.

Full references are in `docs/technical_report.md`.
