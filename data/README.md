# Dataset card

> **Research / assessment use only. Raw broadcast footage is not redistributed.** The repo stores only URLs,
> timestamps, our labels and derived annotations. Videos are fetched by `scripts/download_videos.py`.

## 1. Our footage (`data/sources.csv`)

32 videos from **official channels** (New Zealand Cricket, ECB, Lord's, Windies Cricket, MLC Network, Betway
SA20, Somerset / Lancashire County Cricket, The Big Bash / cricket.com.au), ~89 h in total:

| kind | # | why |
|---|---|---|
| full match / innings "IN FULL" uploads | 24 | every delivery is present: needed for **wides and leg byes**, which highlights cut |
| every-ball classic (Test) | 1 | leg byes, keeper standing up, red ball / whites |
| 10-15 min highlights | 7 | rich in fours and sixes |

Variety: men's and women's; T20I, ODI, Test, franchise T20 (MLC, SA20, BBL, Vitality Blast); broadcasters Sky UK,
Spark/Sky NZ, CWI, Willow/MLC, SuperSport, Fox/Seven; day and day-night; coloured kit and whites; one club
stream (lower production) and one 2012 broadcast (older, lower resolution).

### Splits — **by match**, never by clip

| split | matches | hours |
|---|---|---|
| train | 21 | 59.4 |
| val | 5 | 12.6 |
| test | 6 | 16.9 |

The `split` column in `sources.csv` is the only source of truth; `data/splits/*.txt` are generated from it.
All frames, windows, crops and keypoint sequences derived from a video inherit its match's split. Test matches
span four broadcast families (NZC, Sky UK, CWI, MLC, Fox) and include a women's match and a highlights package.

## 2. Public datasets

| dataset | used for | licence / terms | status |
|---|---|---|---|
| SNOW umpire poses (Ravi et al. 2018) | pretraining the umpire-gesture classifier (six / wide / no ball / out / none); umpire vs non-umpire | released with the paper on GitHub for research; cite the paper | downloaded |
| FPV Shot Detection (Abbas et al.) | view classifier (FPV vs non-FPV) | annotations on GitHub (cite paper); frames rebuilt from the referenced YouTube videos | annotations downloaded; frames rebuilt by `scripts/rebuild_fpv_dataset.py` |
| Cricsheet ball-by-ball | weak labels (extras type, boundary) aligned to our windows | Open Data Commons Attribution (ODC-By) | downloaded |
| rokmr/cricket-shot (HF) | auxiliary "normal" clips only | Apache-2.0 | optional |
| Roboflow Cricket Umpire Action Detection | extra gesture images | per Roboflow Universe page (needs API key) | optional |
| SNWOLF (Nandyal et al. 2022) | only set with leg-bye / four signals | not publicly downloadable that we could find | **considered, not used** |

## 3. Annotation methodology

See `docs/technical_report.md` §3. Summary:
1. **Delivery windows** come from our segmentation (FPV shot + follow-up, ≤ 12 s).
2. **Weak labels** from two independent sources: score-bug OCR deltas (runs / wickets / legal balls between
   consecutive deliveries) and Cricsheet ball-by-ball alignment. Output: `$DATA/weak_labels/<match>.csv`.
3. **Human verification** of every window label (accept / fix); agreement between weak and final labels is
   reported.
4. The score bug is used **only for labelling**; models see frames with the score-bug region blacked out.

Person/role boxes: model-assisted (COCO YOLO11x + pitch-geometry roles) then corrected by hand; tracking GT on
short test clips in MOT format.

## 4. Counts

Filled in by `scripts/dataset_stats.py` once labelling is done.
