# Dataset card

> **Research / assessment use only. Raw broadcast footage is not redistributed.** The repo stores only URLs,
> timestamps, our labels and derived annotations. Videos are fetched by `scripts/download_videos.py`.

**In short:** training labels are automatic, validation and test labels were reviewed by a person, and most test
labels were first suggested by a general vision-language model ("the annotation model" below; it is not part of the pipeline).
Section 4 says exactly where.

## 1. Our footage (`data/sources.csv`)

58 videos from **official channels**, about 208 h. They came in two rounds; the second was chosen for more wides and leg byes.

| | round 1 | round 2 |
|---|---|---|
| videos | 32 | 26 (all train) |
| hours | 88.9 | 118.7 |
| kind | 25 full matches or innings, 6 highlights, 1 every-ball Test package | 26 full matches or innings |
| channels | New Zealand Cricket, ECB, Lord's, Windies Cricket, MLC Network, Betway SA20, Somerset, Lancashire, The Big Bash, cricket.com.au | ECB (20), New Zealand Cricket (3), Lord's (2), Windies Cricket (1) |

* **Full matches** are needed for wides and leg byes, which highlights usually cut. Highlights are rich in fours and sixes.
* **Variety:** men's and women's; T20I, ODI, Test and domestic or franchise T20; day and day-night; coloured kit and
  whites; one club stream with lower production values; one 2012 broadcast at lower resolution.
* **Also listed:** 63 more matches, outside the 58.
  * `r4_*` (15 West Indies matches, 61.8 h): extra training data for the later video models (`r3x` and `r7`), which vote in the main decision; `r7` also does the second look for leg byes.
  * `cpl_*` (21 Caribbean Premier League matches, split `val2`): second validation set, used only to choose between versions, never for training. 18 of them, 74.8 h, were labelled in time.
  * `lb_*` (16, split `legbye_test`): a separate leg-bye test.
  * `r6_*` (11): listed for a last training round that was not run.
* **Skew:** 33 of the 58 videos are Sky UK broadcasts.

## 2. Splits: by match, never by clip

| split | matches | hours | women's matches |
|---|---|---|---|
| train | 47 | 178.1 | 20 |
| val | 5 | 12.6 | 0 |
| test | 6 | 16.9 | 1 |

* The `split` column in `sources.csv` is the only source of truth. Every frame, window, crop and keypoint sequence
  inherits its match's split.
* No Cricsheet ID or YouTube ID appears twice, so no match is in two splits. Two round-2 matches come from the same
  series as a test match (different games, same teams).
* Test matches cover five broadcast families (NZC, Sky UK, CWI, MLC, Fox), one women's match and one highlights video.

## 3. Public datasets

| dataset | used for | licence / terms | status |
|---|---|---|---|
| Cricsheet ball-by-ball | training labels, aligned to our windows | Open Data Commons Attribution (ODC-BY) | used |
| SNOW umpire poses (Ravi et al., 2018) | pretraining the umpire-signal classifier | on GitHub without a licence file; research use, cite the paper | used |
| FPV Shot Detection (Abbas et al.) | – | annotations on GitHub (cite the paper) | considered, not used |
| rokmr/cricket-shot (HF) | – | Apache-2.0 | considered, not used: shot types, not outcomes |
| Roboflow Cricket Umpire Action Detection | – | per its Universe page (needs an API key) | considered, not used |
| SNWOLF (Nandyal et al., 2022) | – | no public download found | considered, not used |
| Umpire signal images (Kaur, 2025, JISEM) | – | no public download found | considered, not used: 11,900 images, includes leg bye |
| Umpire gestures (Varghese & Sebastian, 2026, Zenodo 19591064) | – | paper only | considered, not used: includes leg bye |
| Umpire-Action-Detection (GitHub, pragadheeshadhi) | – | no licence | considered, not used: body points for leg-bye signals, not from broadcasts |
| LCric (Agarwal et al., 2023) | – | no licence stated | considered, not used: links to 131 New Zealand domestic videos, mostly four-day matches, which look unlike our T20 and one-day footage |
| CUAVd umpire postures | – | no public download found | considered, not used |
| Ball-by-ball commentary 2024-25 (GitHub, AmitBhowmick01) | – | Apache-2.0 | text only, no video: one side experiment (`docs/DEVLOG.md`), not in the pipeline |
| CricBench (HF) | – | Apache-2.0 | considered, not used: one match, 6 leg byes, 3 of them verified |
| Cricket_Delivery_Videos (HF) | – | Apache-2.0 | considered, not used: no leg-bye or wide labels |

## 4. How the labels were made

| label | split | first guess | who checked it |
|---|---|---|---|
| delivery outcome | train | score-bug text aligned to Cricsheet | nobody |
| delivery outcome | val | same | a person, for 399 clips; the rest keep the Cricsheet label |
| delivery outcome | val 2 (`cpl_*`) and `r4_*` | score-bug text aligned to Cricsheet | nobody |
| delivery outcome | **test** | Cricsheet alignment; model suggestions for 462 of 523 clips | a person, with the suggestion visible |
| person boxes and roles | train, val | COCO YOLO11x boxes; roles from a classifier fitted on model-marked images | nobody |
| person boxes and roles | **test** | COCO YOLO11x boxes; model pre-corrected 230 of 300 images | a person |
| track IDs | **test** | YOLO11x + ByteTrack; corrections proposed by the annotation model | a person |
| delivery release times | **test** | the annotation model listed where live deliveries were, from still frames | a person pressed the key for every release |
| camera view | train, val | clusters of DINOv2 features named by the annotation model | nobody |

### Delivery outcomes

1. Our segmentation cuts each video into **delivery windows** (the bowler's-end shot plus follow-up, at most 12 s).
2. The score-bug text of each window is aligned to Cricsheet. Labels guessed from score changes alone are **not used**:
   a reviewer agreed with only 20 of 62 on validation.
3. A person reviewed every val and test window first guessed to be an event, plus a fixed sample of the others
   (15% on val, 25% on test). The review page showed the first guess.
4. Test metrics use reviewed labels only.

**How the 523 test clips were reviewed**

* Clips 1 to 61: labelled by the reviewer, who asked the annotation model about the ones they were stuck on.
* The other 462: the model suggested a label from the Cricsheet record and still frames, and flagged 38 as uncertain.
  The reviewer confirmed or changed each one and **kept 459**.
* From the saved files, two passes over these clips took at most about an hour for 83 minutes of video, so clips were
  skimmed or sped up rather than all watched in full.

**What this means for the scores**

* There was one reviewer, no second opinion and no blind re-check. **The test label error rate is not known.**
* Agreement between Cricsheet and the test labels (374 of 392) is partly circular, because the suggestions use
  Cricsheet too. The validation figure (324 of 345, 94%) is the better guide, though the first guess was visible there as well.
* The test set over-represents events, so accuracy and rare-class precision would differ on a full match.

### Roles, tracks and release times

* **Train and val roles.** The annotation model marked the people in 252 train and 60 val images from contact sheets
  (`labels/role_boxes_model.csv`). A classifier fitted on the train marks then labelled all 1,890 train and 450 val images.
* **Test roles (300 images, 1,351 boxes).** The annotation model made 502 role changes and deleted 57 boxes. The reviewer went
  through every image, drew missing people and changed 61 images. Half the images took under 2 s, and people in the
  crowd were handled inconsistently.
* **Tracks (3 clips, 440 frames, 972 boxes, 27 people).** Every 3rd frame was corrected. `engw_nzw_t20i` was saved exactly as
  proposed. IDs continue across camera cuts here, while our tracker restarts them at each cut.
* **Release times (132).** Very uneven: 86 come from the highlights video and only 1 and 3 from `mlc26_wf_miny` and
  `nz_sl_t20i3_2023`, so read the detection scores per match. A delivery missed by the model's scan could also be missing here.

**The score bug is used only for labelling.** It is blacked out in the outcome models' input.

## 5. Counts

Labelled delivery windows:

| class | train, round 1 | train, rounds 1 + 2 | val | test |
|---|---|---|---|---|
| normal | 2,224 | 7,914 | 638 | 219 |
| four | 341 | 1,067 | 94 | 101 |
| six | 118 | 214 | 45 | 44 |
| wide | 86 | 308 | 23 | 35 |
| leg bye | 41 | 104 | 14 | 8 |
| wicket and no-ball (not output classes, left out) | 146 | 442 | 57 | 55 |
| **matches with labels** | **13 of 21** | **32 of 47** | **5** | **6** |

* Round 1 lost 8 matches because their score bug could not be read. Of the 26 round-2 videos, 19 gave labels.
* The `r7` models (second look for leg byes, and a vote in the main decision) were trained on both rounds and the `r4_*` matches (158 leg byes), then on a small set of 1,636 clips: 136 leg byes (22 were dropped because a vision model judged the clip wrong), 200 wides, 300 fours, 150 sixes
  and 850 normals, 500 of them picked because an earlier model found them most like a leg bye.
* The second validation set (`cpl_*`) has 3,781 deliveries in the five classes: 2,920 normal, 363 fours, 271 sixes, 170 wides and 57 leg byes. 3,766 of them were scored.
* Earlier versions of the second look used both rounds with at most 4,222 of the normal deliveries.
* 61 of the 523 reviewed test clips and 46 of the 399 val clips were not deliveries (mostly replays) and are left out.
  One normal test delivery has no prediction, so outcome scores cover 406 of the 407 in the five output classes.

Person boxes on the 300 test images: striker 218, non-striker 180, wicketkeeper 192, umpire 154, other 607.

Camera views: `labels/views.csv` holds 7,639 frames from the 26 round-1 train and val matches.

## 6. Files

| path | content |
|---|---|
| `sources.csv` | every video: URL, channel, match details, split |
| `labels/windows.csv` | every labelled delivery window: frames, times, label and who or what set it. Round-2 training matches start with `r2_`; the main models use the other training matches |
| `labels/windows_r2x.csv` | training rows for the earlier version of the leg-bye second look: both rounds, longer clips, at most 4,222 normals |
| `labels/windows_r7.csv` | training rows of the shipped `r7` models (second look and main vote), with the hard negatives |
| `labels/windows_val2.csv` | second validation set, 18 Caribbean Premier League matches |
| `labels/verified/` | reviewed val and test outcomes, with the first guess next to each |
| `labels/role_corrections/` | reviewed test boxes and roles |
| `labels/gt_tracks/`, `labels/tracks_raw/` | track ground truth as used, and as saved by the tool |
| `labels/gt_deliveries/` | marked release times: `<match>.csv` (middle span), `<match>_A.csv` and `_B.csv` (spans at 20% and 75%; times found by a vision model, then all checked by a person) |
| `labels/leg_bye_signals_train.csv` | 158 training leg byes: is the label right, and when the umpire taps the knee. Made by a vision model, not checked by a person, used for training only |
| `labels/legbye_test_times.csv` | 110 balls of the separate leg-bye test: outcome from Cricsheet, times found by a vision model; a person checked the 55 leg byes |
| `labels/role_boxes_model.csv`, `labels/views.csv` | model-made marks for roles and camera views |
