# Technical appendix: full record of data, experiments and decisions

This is the long version behind the [technical report](technical_report.md): how every label was made, every experiment including the ones that did not work, and how each choice was reached.

> Run times in §5.5 leave out the outcome step; the report has the complete table. The pipeline's own output scores 0.777 on test against 0.790 from saved clips (report §5.2).

## 1. Problem and summary of results

### 1.1 Problem

The task is to take a raw cricket broadcast and say two things about it: what happened on each ball, and who is who on the field.

For each delivery the system has to decide between *wide*, *leg bye* and *boundary*, and give a confidence. Most balls are none of these, so we
added a *normal* class, and we split *boundary* into *four* and *six*. For each frame it has to find the people, label them as *striker*,
*non-striker*, *umpire*, *wicketkeeper* or *other*, and keep the same track ID on the same person from frame to frame. Both results are drawn
on the video and written to annotation files.

The brief rules out simply showing the output of a pretrained model, and for this problem that would not work anyway: a stock detector knows what a
person is but not what a non-striker is. We fine-tuned a detector for the five roles and a video model for the outcomes, and built the parts
around them that a broadcast needs: finding the shots, recognising the camera view, cutting the match into deliveries, tracking, and reading the
umpire's signals. Everything was trained and tested on our own labels, with the data split by match.

One command runs it: `python scripts/infer.py --video in.mp4 --out out/`. It writes `output.mp4` with the overlays, `frames.jsonl` and
`frames.csv` with every person in every frame, and `events.json` with one entry per delivery.

### 1.2 Headline results (test matches only)

All numbers are on the 6 held-out test matches. A person checked every test label, most of them with a model's suggestion
visible (§3.3). The test set
is every window the weak labeller called an event, plus a fixed 25% sample of the rest, so *normal* deliveries are
under-represented relative to a real match (§3.3, §8).

| component | metric | value |
|---|---|---|
| Delivery outcome, 5 classes (normal / wide / leg bye / four / six) | macro-F1 · accuracy · ECE | 0.790 · 0.899 · 0.041 |
| Delivery outcome, brief's 3 classes (wide / leg bye / boundary) + normal | macro-F1 · accuracy | 0.764 · 0.906 |
| Delivery segmentation | recall on five full matches · recall on a highlights video · precision (all six) | 0.976 · 0.512 · 0.816 |
| Role detector (YOLO11m fine-tuned) | mAP@50 · mAP@50-95 | 0.842 · 0.761 |
| Roles (detector alone → + temporal vote, as shipped) | macro-F1 over the 4 named roles | 0.841 → 0.855 |
| Tracking (BoT-SORT + ReID) | IDF1 · MOTA · ID switches | 0.641 · 0.680 · 30 |
| Runtime on one RTX 2080 Ti, all three passes | speed relative to real time, range over 6 test videos | 0.80× – 1.61× |

## 2. System architecture

### 2.1 Overview

![System overview: segmentation, people and roles, delivery outcome, exports](figures/architecture.png)

The same flow with the details of each step:

```
video ─► [A] pass 1: shot cuts (HSV histograms) + camera-view classifier (DINOv2 linear probe)
          │        ─► delivery windows = bowler's-end (FPV) shot + follow-up shots, ≤ 12 s
          │
          ├─► [B] pass 2, frames inside delivery windows:
          │        YOLO11 person/role detector ─► BoT-SORT (+ReID, reset at every shot cut)
          │        ─► per-track temporal vote (pitch-geometry prior built and tested, off: §5.3)
          │        ─► Hungarian assignment (1 striker, 1 non-striker, 1 keeper, ≤ 2 umpires)
          │
          ├─► [C] per delivery window:
          │        C1 VideoMAE-B on 16 frames (6 from the FPV shot, 10 from the follow-up), score bug masked
          │        C2 umpire-signal stream: YOLO11-pose keypoints of the umpire ─► rule baseline / BiGRU
          │        C1 averages nine models from three training rounds, C2 three; late fusion (chosen on val)
          │        C3 "normal" balls get a second look for leg byes (3 of the nine, 4 clips) ─► outcome + confidence
          │
          └─► [D] pass 3: overlay renderer + frames.jsonl / frames.csv / events.json exporters
```

The pipeline reads the video three times (`src/cricketcv/pipeline.py`):

1. **Pass 1** decodes the video at 256×144 to find shots, label views and build delivery windows.
2. **Pass 2** decodes only the frames inside delivery windows at full resolution, for detection, tracking, pitch
   geometry and umpire pose. Running the detector on every frame is a config option (`detection.scope=all`).
3. **Pass 3** decodes the video once more to draw the overlays and write the per-frame exports.

### 2.2 Why we classify a delivery window rather than single frames

The outcome of a delivery is usually **not visible around the moment of release**. A broadcast typically shows
it like this:

1. The bowler's-end (front-pitch view, "FPV") shot shows the run-up, release and the batter's shot.
2. The director then cuts to a wide view to follow the ball, sometimes to the rope.
3. A close-up of the umpire follows, and the umpire **signals the outcome**: both arms out for a wide, a tapped
   raised knee for a leg bye, an arm waved across the chest for a four, both arms raised for a six.

A classifier that sees a fixed set of frames around the release would miss steps 2 and 3, which are where the
outcome is decided. So the unit of classification is a **delivery window**: the FPV shot plus the shots that
follow it, until the next FPV shot or 12 seconds, whichever comes first.

Both outcome streams are built around this unit:

- The **video model** samples frames from the FPV segment and from the follow-up segment separately
  (6 + 10 frames, TSN-style), so each part is always represented.
- The **umpire-signal stream** looks only at the follow-up, where the signal happens.

The umpire's signal is the most direct cue for wide, leg bye, four and six (Laws of Cricket, Law 2.13). It also
makes the system's decision easy to explain: the overlay marks the frame where the signal was found.

### 2.3 Output formats

- **`output.mp4`** (H.264, original audio kept):
  - a box for every person, coloured by role, labelled `#ID role confidence`;
  - an event banner with the predicted outcome and its confidence, shown for 3 s from the umpire's signal (or the
    end of the window);
  - a timeline strip of all delivery windows, coloured by predicted outcome;
  - a heads-up display with the delivery number, view and processing speed.
- **`frames.jsonl`**: one object per frame with `frame, time_s, shot_id, view, delivery_id, persons[]`. Each
  person has `track_id, role, role_conf, det_conf, bbox_xyxy`.
- **`frames.csv`**: the same information, one row per detected person.
- **`events.json`**: for each delivery:
  - its frame and time span, outcome and confidence;
  - the probabilities of the fused model and of each stream;
  - the umpire-signal gesture probabilities and the frame of the signal.

  It also records the shots, the full resolved config and the runtime of each pass.

JSON Schemas for the frame and event records are in `src/cricketcv/io/schemas/` and are checked in the tests.

## 3. Data

### 3.1 Sources and licences

**Our footage.** 58 videos from official channels, 207.6 h in total, listed by URL in `data/sources.csv`. 32 were collected
first (88.9 h). 26 more full matches, all for training (118.7 h), were added in a second round to find more wides and
leg byes. `sources.csv` lists 63 more matches outside these sets. 15 West Indies matches (`r4_*`, 61.8 h) were added to the training of the leg-bye second look only.
18 of 21 listed Caribbean Premier League matches (`cpl_*`, 74.8 h) form a second validation set. 16 matches are a separate leg-bye test (`lb_*`), and 11 (`r6_*`) were
listed for a last training round that we did not get to.

The first round comes from New Zealand Cricket, the ECB, Lord's, Windies Cricket, MLC, Betway SA20, Somerset, Lancashire, The Big Bash and
cricket.com.au. It has 25 full matches or innings, one every-ball package from a Test, and 6 highlights packages of 10 to 15 minutes. We needed both
kinds: highlights are full of fours and sixes, but they usually cut the wides and leg byes, so those have to come from full matches.

We also tried to avoid a set that all looks the same. It covers men's and women's cricket, T20 internationals, ODIs, a Test and franchise or
domestic T20, day and day-night games, coloured kit and whites, and the graphics of several broadcasters (Sky UK, Sky NZ / Spark, CWI, Willow/MLC,
SuperSport, Fox/Seven). One club stream and one 2012 broadcast bring in lower picture quality.

The footage is used for research and assessment only, and is **not redistributed**. The repository holds only
URLs, timestamps, our labels, derived annotations and short processed demo clips. Videos are fetched with
`scripts/download_videos.py` (yt-dlp, H.264 at ≤ 720p).

**Public datasets and pretrained models**

| asset | used for | licence / terms |
|---|---|---|
| Cricsheet ball-by-ball data | weak delivery labels (§3.3) | Open Data Commons Attribution (ODC-BY) |
| SNOW umpire poses (Ravi et al., 2018) | optional pretraining of the learned umpire-signal model (six / wide / no ball / out / none) | released with the paper on GitHub, with no licence file; used for research only, with citation |
| COCO-pretrained Ultralytics YOLO11 (detection and pose) | starting weights for the person/role detector; umpire keypoints | AGPL-3.0 |
| VideoMAE-Base fine-tuned on Kinetics-400 (`MCG-NJU/videomae-base-finetuned-kinetics`) | starting weights of the video model | **CC-BY-NC-4.0 (non-commercial)**: fine for this assessment, but a commercial deployment needs a different backbone (§10) |
| DINOv2-small (`facebook/dinov2-small`) | frozen features for the view classifier | Apache-2.0 |
| EasyOCR | reading the on-screen score bug, for weak labels only | Apache-2.0 |

### 3.2 Splits: by match, never by clip

| split | matches | hours | full match / highlights / every-ball | men's / women's |
|---|---|---|---|---|
| train, round 1 | 21 | 59.4 | 16 / 4 / 1 | 17 / 4 |
| train, round 2 | 26 | 118.7 | 26 / 0 / 0 | 9 / 16 (one not identified) |
| val | 5 | 12.6 | 4 / 1 / 0 | 5 / 0 |
| test | 6 | 16.9 | 5 / 1 / 0 | 5 / 1 |
| second look only: extra training matches | 15 | 61.8 | 15 / 0 / 0 | 15 / 0 |
| val 2, only for the last choice (§5.2) | 18 | 74.8 | 18 / 0 / 0 | 18 / 0 |

The `split` column of `data/sources.csv` is the only source of truth. **Every frame, window, crop, keypoint
sequence and person image derived from a video inherits its match's split.**

We split by match because neighbouring deliveries of the same match share almost everything: the ground, light,
kit, broadcaster graphics, camera positions, players and umpires. With a split by clip, a model could recognise
the match rather than the event, and test scores would overstate how well it works on new footage.

Validation data is used for model selection, fusion and calibration. **Test matches are used for nothing but the
final evaluation**: no thresholds are tuned on them, and no test clip is used as a training example.

The test set spans:

- five broadcast families: Sky UK, NZC/Spark, CWI, MLC and Fox;
- a women's match and a highlights package;
- franchise and international cricket.

The match details in `sources.csv` (teams, gender, format, year and Cricsheet ID) were checked
against each video's YouTube page and the Cricsheet scorecards.
That check found three wrong Cricsheet IDs and filled 17 missing ones. All labels were regenerated and all outcome models
retrained afterwards (§9).

### 3.3 Delivery labels: weak labels first, then review by a person

Labelling every delivery in over 200 hours of cricket by hand was not possible in the time available. Instead, the
computer makes a first guess (a "weak label") for every delivery window from **two independent sources**
(`scripts/autolabel_events.py`), and people then check those guesses:

1. **Delivery windows** come from the pipeline's own segmentation (pass 1). Labels therefore attach to exactly the
   units the model will see at inference.
2. **Score-bug changes.**
   - **Finding the score bug.** The score bug (the on-screen scoreboard) is located automatically in each video:
     it is the band near the top or bottom of the frame whose edges persist across ~200 sampled frames
     (`segmentation/scorebug.py`).
   - **Reading the score.** EasyOCR reads it on four frames of each FPV run-up, which shows the state *before*
     the ball. Runs, wickets and legal balls are parsed from strings such as `145-3` and `12.4`.
   - **Labelling from the change.** The change between consecutive windows gives a label:
     - runs scored but no ball counted → wide or no-ball;
     - +4 runs with one ball counted → four; +6 runs → six;
     - one wicket → wicket.
3. **Cricsheet alignment** (`segmentation/cricsheet.py`, `align_text`).
   - **Matching windows to deliveries.** Every number pair (`145-3`, `3/145`) and over count (`12.4`) in a window's
     score-bug text is kept as evidence. Dynamic programming finds the best order-preserving path through the whole match,
     so one misread cannot derail what follows. A window gets a label only if its text shows the exact runs and wickets
     before that delivery, or if it lies in a short gap (at most 3 windows) between two such matches.
   - **Guard against a wrong match.** The alignment is used only if at least 30% of a video's windows match exactly. On our
     videos with readable score bugs, the correct match reaches 55-98%, and deliberately wrong matches at most 19%.
   - **Labels from Cricsheet.** Cricsheet records the extras type, so it separates **leg byes from runs and wides
     from no-balls**, which the score bug alone cannot do.
4. **Human verification** happens in a browser tool (`tools/annotation/make_review_pack.py`):
   - **Which windows are reviewed.** On val and test, every window the weak labeller called an event (anything
     but *normal*), plus a fixed hash-based sample of the remaining normal or unlabelled windows: 25% on test,
     15% on val (`hpc/make_packs.sbatch`).
   - A reviewer watches each window's clip with the weak label outlined, then accepts it or picks the right label.
   - The choices are normal, wide, leg bye, four, six, wicket, no-ball or *not a delivery*. *Not a delivery*
     covers replays, adverts and bad windows.
   - Reviewers are told to judge from the cricket, not the guess, and to **skip a clip rather than guess**.
5. **Merging** (`scripts/build_labels.py`): reviewed label > Cricsheet label. Windows with neither are not used.
   - **Labels from score-bug changes alone are discarded.** Reviewers agreed with only 20 of 62 of them on val (32%), against
     324 of 345 (94%) for Cricsheet-aligned labels. Most of the 21 misses were windows that were not deliveries.
   - **On test matches, only reviewed labels are kept**, so reported metrics never rest on unchecked weak labels.
   - The agreement between weak and reviewed labels is logged for each source.
   - Which test windows went to review was decided from the first, weaker version of the labels.
   - **Training** uses a second table with the same priority but no test filter (`windows_all.csv`). Test rows
     there only produce predictions; they never train a model or pick a checkpoint. Train and val rows use human
     labels where they exist and weak labels elsewhere.

**The score bug is used only to make labels, never as a model input.** At training and inference the video model
sees every frame with the score-bug region blacked out before resizing, so it cannot read the answer off the
scoreboard. An ablation trains the same model without the mask to show what this leak would be worth (§5).

| label statistic | value |
|---|---|
| labelled windows, train (round 1 / both rounds) | 2,956 / 10,049 |
| labelled windows, val / test | 871 / 462 |
| windows reviewed by a person (val / test) | 399 / 523 |
| val agreement with the reviewer: Cricsheet-aligned / score bug alone | 324 of 345 (94%) / 20 of 62 (32%) |
| test agreement with the reviewer: Cricsheet-aligned (partly circular, see below) | 374 of 392 (95%) |
| reviewed windows marked *not a delivery* (val / test) | 46 (11.5%) / 61 (11.7%) |

| class | train, round 1 | train, both rounds | val | test |
|---|---|---|---|---|
| normal | 2,224 | 7,914 | 638 | 219 |
| four | 341 | 1,067 | 94 | 101 |
| six | 118 | 214 | 45 | 44 |
| wide | 86 | 308 | 23 | 35 |
| leg bye | 41 | 104 | 14 | 8 |
| wicket and no-ball (not output classes) | 146 | 442 | 57 | 55 |

**How the test labels were made.** A person checked all 523, with more model help than on val:

1. The reviewer labelled clips 1–61 first, asking a general vision-language model ("the annotation
   model"; it is not part of the pipeline) about the ones they were stuck on.
2. For the other 462 clips the annotation model **suggested a label**, from the Cricsheet record and still frames of the clip. The
   review page showed the suggestion and its reason, and flagged 38 as uncertain.
3. The reviewer confirmed or changed each suggestion, then went over them again. They kept 459 of the 462.
4. From the saved files, the two passes took at most about an hour for 83 minutes of video, so clips were skimmed or sped
   up rather than all watched in full.

The test labels are therefore **checked by a person with model suggestions visible, not labelled blind**. Agreement between
Cricsheet and the test labels is partly circular, because the suggestions use the same records. There was one reviewer and
no blind re-check, so the remaining error rate is not known.

### 3.4 Person and role labels

`scripts/autolabel_persons.py` makes the first-guess labels:

- **Sampling:** two frames per FPV shot (players set, and just after release) and one frame from the middle of
  wide-field and close-up shots, stratified across each match (default 90 FPV + 20 other frames per match).
- **Detection:** persons are found with COCO YOLO11x at 1280 px.
- **Roles, first version (replaced):** on FPV frames, roles came from the pitch-geometry prior and the Hungarian
  assignment of §4.4. On about 60% of the images no pitch was found, and then everyone became *other*; elsewhere the
  bowler was often called *umpire*. The first detector learned both mistakes.
- **Roles, current version (`scripts/relabel_roles.py`):** we marked every person in 252 train images (12 from each of
  the 21 train matches) and 60 val images. A logistic regression on DINOv2 features of the person crop plus the person's
  position relative to the others then relabels all 1,890 train and 450 val images, again with at most one striker, one
  non-striker and one wicketkeeper per image. Test images keep their first labels and are corrected separately (below).

**These marks were made by the annotation model from contact sheets, not by a person**
(`data/labels/role_boxes_model.csv`). People whose role could not be told from one frame, mostly batters who had crossed
for a run, are marked *unsure* and left out of fitting and scoring. They are used for training and for choices on val only.

| role labels, F1 on 249 marked val people | striker | non-striker | umpire | wicketkeeper | other | macro |
|---|---|---|---|---|---|---|
| first version (geometry) | 0.43 | 0.41 | 0.22 | 0.29 | 0.74 | 0.42 |
| current version | 0.93 | 0.95 | 0.84 | 0.84 | 0.94 | 0.90 |

Leave-one-match-out macro-F1 on the train matches is 0.90. The fault was first noticed while looking at rendered test
videos; every fix was then developed and checked on train and val images only.

**Test images.** The annotation model looked at all 300 first and pre-corrected them: 502 role changes and 57 deleted boxes,
across 230 images. A person then went through every image in a browser tool (`tools/annotation/make_role_pack.py`), drew
missing people and changed 61 images. 161 images took under 2 s each, and people in the crowd were handled
inconsistently: some deleted, some kept as *other*.

| statistic | value |
|---|---|
| images (train / val / test) | 1,890 / 450 / 300 |
| train boxes: striker / non-striker / wicketkeeper / umpire / other | 1,198 / 1,032 / 1,124 / 924 / 4,855 |
| test boxes: striker / non-striker / wicketkeeper / umpire / other | 218 / 180 / 192 / 154 / 607 |
| test images checked by a person, after model pre-correction | 300 |
| test, by the person: mean edits per image · time per image (mean / median) | 0.76 · 6.1 s / 1.7 s |

**Tracking ground truth** comes from three short test clips (`tools/annotation/make_track_pack.py`): 440 frames, 972 boxes
and 27 people.

- To limit bias towards the tracker being evaluated, the clips are pre-labelled with a *different*
  detector and tracker (YOLO11x + ByteTrack).
- The IDs are then corrected on every 3rd frame. Re-numbering a box applies to that track in all later
  frames, so one ID switch is fixed with one edit. The annotation model proposed the corrections and a person checked
  them; one of the three clips (`engw_nzw_t20i`) was saved with its pre-labels unchanged.

**Segmentation ground truth.** A person marks the release of every live delivery in one 10-minute span from the
middle of each test match (`tools/annotation/make_delivery_marker.py`).

- The annotation model first scanned still frames of each span and listed where the live deliveries and replays were. The
  reviewer then pressed the key for every release. A delivery missed in that scan could also be missing here.
- **Ten more spans** (two per full match, at 20% and 75% of the video) were added later, with 122 marks. A vision model found these release times and
  a person then checked all of them.
- The first 132 marks are very uneven: `bbl15_heat_scorchers` 86 (a fast-cut highlights video), `engw_nzw_t20i` 16,
  `eng_pak_t20i` 14, `wi_pak_t20i_2025` 12, `nz_sl_t20i3_2023` 3 and `mlc26_wf_miny` 1. One match dominates the pooled score,
  so results are also given per match.

### 3.5 Camera-view labels (model-made)

The view classifier (§4.1) was trained on `data/labels/views.csv`: 7,639 frames from the 26 round-1 train and
val matches, sampled up to 300 per match. **Test matches were not used.**

**These labels were made with the annotation model's help, not by a person.** The method was:

1. Cluster the DINOv2 features of the sampled frames.
2. Name each cluster from contact sheets.
3. Label frames near the cluster boundaries one at a time.

In total, 7,459 frames were labelled through their cluster and 180 individually.

| view | frames |
|---|---|
| closeup | 3,283 |
| wide_field | 2,325 |
| fpv (bowler's-end view) | 934 |
| graphics | 871 |
| replay | 226 |

The view classifier's validation score therefore measures agreement with model-made labels, not accuracy against a
person. It is reported as such. Its effect on the end task is measured on releases marked by a person, through
delivery-segmentation recall and precision on test matches (§5.1).

### 3.6 Considered, not used

- **Umpire-gesture sets with a leg-bye class.** We found three papers and no public download for any of them: SNWOLF (Nandyal et al.,
  2022; 1,040 images), Kaur (2025, JISEM; 11,900 images) and Varghese & Sebastian (2026, Zenodo 19591064). All report accuracy above 95% at naming a
  signal that is already in the picture. That is a different task from ours: in our separate leg-bye test the signal is visible for only 29 of 55 balls.
- **Umpire-Action-Detection** (GitHub, pragadheeshadhi) has body points for leg-bye signals, but no licence and no broadcast footage.
  Leg-bye and four signals are learned from our own windows instead.
- **TransNetV2** shot detection. It was planned, but histogram cuts plus an FPV-start rule (§4.1) were kept;
  see §9.
- **FPV Shot Detection** (Abbas et al.), the **Roboflow umpire-action set** and **`rokmr/cricket-shot`**. The download
  script can fetch them, but no model is trained on them.
- **CricBench** and **Cricket_Delivery_Videos** (Hugging Face), checked as a source of leg byes. CricBench is one match
  with 6 leg byes, 3 of them verified. The other has no leg-bye or wide labels.

## 4. Models

### 4.1 [A] Delivery segmentation

**Shot cuts** (`segmentation/shots.py`). We compare the HSV colour histograms (16×4×4 bins) of consecutive frames at 256×144, using the Bhattacharyya
distance. A cut needs a distance above 0.45, and also at least three times the median of the 8 frames on either side. Without the second condition a
slow pan across the crowd is enough to trigger a cut. Shots shorter than 8 frames are not allowed.

**Camera views** (`segmentation/view_probe.py`). Each shot is then labelled `fpv` (the wide view from the bowler's end), `wide_field`, `closeup`,
`replay` or `graphics`. The classifier is a logistic regression on frozen DINOv2-small features (class token plus mean patch token, 768 numbers),
fitted on train matches with `scripts/fit_view_probe.py`. Frames that were labelled one at a time near the cluster boundaries count three times in the loss, and the
regularisation strength was picked from 5 values by macro-F1 on val.

We classify every 5th frame. If the first 2 s of a shot are mostly FPV, the whole shot is FPV, even when the camera zooms or pans afterwards;
otherwise it takes the majority view. `replay` covers tight zooms on the batter from the same end, which would otherwise look like a new ball.
Cuts are sometimes missed, for example on a dissolve, so an FPV run of at least 1.2 s in the middle of another shot also starts a new shot.

**Delivery windows** (`segmentation/windows.py`). Every FPV shot of at least 1.2 s opens a window, which closes at the next FPV shot or after 12 s.
A window that starts less than 8 s after the previous one is dropped, because it is nearly always a replay of the same ball. The FPV part is capped at
8 s. We added that cap after a missed cut turned a rain break into a 91-second "delivery".

### 4.2 [B] Person and role detection

**Model** (`configs/detector.yaml`): Ultralytics YOLO11m, fine-tuned from COCO weights on the five role classes.

| setting | value |
|---|---|
| image size | 960 px (chosen in the sweep below) |
| epochs | 60 (early-stopping patience 25) |
| batch | 10 (fits an 11 GB RTX 2080 Ti at 960 px with mixed precision) |
| optimiser | AdamW, initial learning rate 1e-3, cosine schedule |
| augmentation | mosaic (off for the last 10 epochs), scale 0.5, HSV jitter, left-right flips (both left- and right-handed batters occur) |
| vertical flips | **none**, because the field geometry matters |

**Sweep.** The checkpoint used was chosen by validation mAP@50-95. Validation boxes are model-assisted labels that nobody
corrected, so these numbers rank the models; they do not measure accuracy.

| model | image size | val mAP@50 | val mAP@50-95 |
|---|---|---|---|
| YOLO11m | 1280 | 0.449 | 0.405 |
| YOLO11l | 1280 | 0.447 | 0.404 |
| **YOLO11m** | **960** | **0.466** | **0.418** |

### 4.3 [B2] Tracking

We use BoT-SORT through Ultralytics (`configs/tracker_botsort.yaml`). Re-identification is on and reuses the detector's own features, so there is
no extra network to run. Camera motion is compensated with sparse optical flow, which matters here because broadcast cameras pan and zoom all the
time. Lost tracks are kept for 45 frames, about 1.5 s at 25–30 fps. The thresholds are 0.25 (high), 0.1 (low), 0.35 (new track) and 0.8 (match).

Tracks are reset at every shot cut. We could not reliably tell that a person seen from the bowler's end is the same one who appears in the next wide
shot, and a wrong match is worse than a new ID. So a track ID only means something within its shot. The ground-truth IDs do continue
across cuts, so every cut inside a test clip costs us IDF1 (§5.4).

### 4.4 [B3] Role refinement

The pretrained detector alone cannot tell a striker from a fielder. The role is a matter of **where a person stands
relative to the pitch**, so we add explicit geometric reasoning (`roles/pitch.py`, `roles/geometry.py`,
`roles/assign.py`).

**1. Finding the pitch.** In each FPV frame (re-estimated every 10 frames) we find the pitch strip:

- The strip is the light-brown, low-saturation region inside the green outfield.
- The colour thresholds are set relative to each frame's dominant grass colour, because sunlit or dry grass drifts
  towards yellow.
- We keep the largest blob through the centre column and fit its centre line and half-width as a function of the
  image row.
- Nothing is hard-coded per video.

**2. Geometry prior.** Each detection's foot point (bottom-centre of the box) is mapped to pitch coordinates:
*u* = lateral offset in pitch half-widths, and *v* runs from 0 at the far (striker's) end to 1 at the near
(bowler's) end. A smooth prior over roles then follows these rules:

| role | where they stand |
|---|---|
| striker | at the far crease |
| wicketkeeper | just behind the far stumps |
| umpire | behind the near stumps, or square of the far end well off the pitch (square-leg umpire) |
| non-striker | beside the near stumps |
| other | everyone else, plus any very small box far down the ground |

**3. Fusion.** Per detection, the detector's role probabilities are multiplied by the geometry prior. With the
temporal vote on, each track's mean probability over its life in the shot is blended in (weight 0.7).

**4. Assignment.** A per-frame Hungarian assignment (Kuhn, 1955) on −log probabilities enforces the scene
constraints: at most one striker, one non-striker and one wicketkeeper, at most two umpires, and any number of
*other*.

Three modes share identical detections for the ablation: detector only, + geometry, and + temporal vote (§5.3).

### 4.5 [C1] Video model

**Model:** VideoMAE-Base (Tong et al., 2022), starting from the Kinetics-400 fine-tuned checkpoint
(`scripts/train_video.py`).

**Input.**

- 16 frames at 224×224: 6 spread over the FPV shot and 10 over the follow-up shots, in TSN-style segments with
  random offsets during training.
- If there is no follow-up footage, all 16 frames are spread over the window.
- The score bug is blacked out before resizing.

**Training settings.**

| setting | value |
|---|---|
| optimiser | AdamW, learning rate 5e-5 for the encoder, with layer-wise decay 0.75 |
| classification head | learning rate 1e-3 |
| weight decay | 0.05 |
| schedule | 2 warm-up epochs, 20 epochs in total |
| batch | 4 with 4-step gradient accumulation |
| loss | cross-entropy with label smoothing 0.1 |
| class imbalance | class-balanced sampling |
| model selection | best validation macro-F1 |
| calibration | temperature scaling on val (Guo et al., 2017) |
| seeds | 3 (mean ± std reported) |

**Later rounds.** Two more groups of three models have an equal vote in the shipped system (§4.7): `r3x`, the same training on more matches and on clips that may run on to the next
ball, and `r7`, trained further with hard negatives (§5.2).

Fallback: a frozen backbone with a trained head (`freeze_backbone=true`).

### 4.6 [C2] Umpire-signal stream

**Umpire keypoints.** On follow-up frames (every 3rd frame), YOLO11m-pose finds people.

- The umpire candidate is the **largest person filling at least 30% of the frame height**, which on post-delivery
  close-ups is almost always the umpire.
- The 17 COCO keypoints are centred on the mid-hip and scaled by torso length.

**Rule baseline** (`activity/pose_rules.py`). It encodes the Law 2.13 signals as soft, per-frame scores:

| signal | rule |
|---|---|
| six | both wrists well above the head |
| wide | both wrists at shoulder height, far apart |
| out | one arm up |
| no-ball | one arm out sideways |
| leg bye | one knee raised, with a wrist near it |
| four | **temporal**: a wrist at chest height sweeping across the body at least twice within about 2 s |

The scores are smoothed over 0.5 s and the strongest sustained gesture is kept. In single frames a waved arm
looks like a static horizontal arm, so a detected wave suppresses the no-ball score.

**Learned model** (`scripts/train_pose.py`).

- **Architecture:** a 2-layer bidirectional GRU (hidden size 128, dropout 0.3) over keypoints plus simple wrist
  and shoulder features, with **max-pooling over time**. This makes it multiple-instance: the window label only
  says that a signal happens *somewhere* in the follow-up.
- **Training:** optional pretraining on SNOW images as length-1 sequences (30 epochs), then fine-tuning on our
  windows (60 epochs, AdamW, learning rate 2e-3, loss weighted by the inverse square
  root of class frequency, with zero weight for gestures that have no training windows). Sequences are packed, so a score
  does not depend on batch padding. Three seeds. The SNOW stage keeps its best epoch on SNOW's own test images, so its score
  there is optimistic and is not reported as a result.

**From gestures to outcomes.** Gestures map to outcomes: none, out and no-ball → normal; wide → wide; leg bye →
leg bye; four → four; six → six. Wickets and no-balls are not output classes in the current pipeline; see §8.

### 4.7 [C3] Fusion and decision

- **Fusion.** The video stream is the mean of three groups of three models: round 1, `r3x` and `r7`, the last as the mean of four shifted clips (below). The umpire
  stream is the mean of its three seeds. The outcome is *p* ∝ video × pose^0.5, with *normal* counted double. The groups and the factor were chosen on 23 validation matches (§5.2). Until the last afternoon one seed of each was used
  with weight 0.1, picked among five rules by leave-one-match-out macro-F1 on val (`scripts/eval_activity.py`). The averaged system
  replaced it because it passed a rule fixed beforehand (§5.2, `scripts/select_system.py`).
- **Decision:** the most likely class. The single-model version called a delivery *normal* when its best event class was below 0.35; the
  averaged system was chosen and tested without that floor.
- **Second look for leg byes** (`leg_bye_stage`). A delivery that ends up *normal* is looked at again for leg byes by the `r7` models,
  which were trained on more matches and on ordinary balls that look like leg byes (§5.2). They see the ball four times. Each time the 16 frames are shifted
  by a quarter of their spacing, because a tap on the knee lasts about a second and can fall between two frames of a single clip. If the highest of the four
  mean leg-bye probabilities is above a threshold (0.5), the call becomes *leg bye*. Nothing else can change, so no ball called wide, four or six is affected.
  The models and the threshold were chosen on validation matches.
- **The brief's 3-class view:** *boundary* = four ∪ six.

## 5. Experiments

All results are on test matches, against the person-checked, model-assisted labels of §3.3 and §3.4, as mean ± std over 3 seeds where models are
trained.

### 5.1 Delivery segmentation

| metric | value |
|---|---|
| recall, five full matches: marked releases inside a predicted window's FPV part (±1 s) | 164 of 168 (0.976) |
| recall, highlights video | 44 of 86 (0.512) |
| precision within marked spans, all six | 208 of 255 (0.816) |
| duplicate windows | 0 |
| precision from review verdicts (1 − share of windows marked *not a delivery*) | 462 of 523 (0.883) |

- **Many false alarms are replays.** 13 of the 47 are in the middle span of `mlc26_wf_miny`, whose marked span fell in the innings break. The broadcast
  was replaying the first innings from the bowler's end, and our 8 s rule only catches replays of the ball just bowled.
- **The full-match recall covers 15 ten-minute spans, three per match.** The middle span of each was marked first (44 of 46 balls found).
  Two of those fell mostly in a break, so we added one span at 20% and one at 75% of each video (120 of 122 found).
- **The added marks agree with the scorecard.** In the eight added spans with a ball-by-ball scorecard, the number of scorecard balls our
  alignment placed in the span equals the number of marks, or differs by one. MLC has no scorecard alignment.

The spec's "IoU ≥ 0.5 with the ground-truth window" criterion needs ground-truth window *ends*. These are
ill-defined, because how long the follow-up runs is a broadcast choice. We use the stricter *release inside the
FPV shot* criterion instead, which also checks that the right shot starts the window.

### 5.2 Delivery outcome

**Per-class results (5-class)**, shipped system.

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| normal | 0.877 | 0.977 | 0.924 | 218 |
| wide | 0.964 | 0.771 | 0.857 | 35 |
| leg bye | 0.333 | 0.375 | 0.353 | 8 |
| four | 0.965 | 0.822 | 0.888 | 101 |
| six | 0.975 | 0.886 | 0.929 | 44 |
| **macro** | 0.823 | 0.766 | **0.790** | 406 |

Confusion matrices (5-class and 3-class): `eval/confusion_5class.png`, `eval/confusion_3class.png`.
Calibration (ECE): 0.041. With this few rare events the macro-F1 is uncertain: its 95% bootstrap interval over the 406 deliveries is
**0.72 to 0.85**.

![Confusion matrix, 5 classes](../eval/confusion_5class.png)

**Most errors are events called *normal***: 30 of the 41 (17 fours, 7 wides, 4 leg byes, 2 sixes). When the system does call a wide,
a four or a six on this test set, it is right more than nine times in ten. A leg-bye call is right only one time in three.

**Ablation** (`eval/activity_ablation.csv`):

| variant (mean ± std over 3 seeds) | 5-class macro-F1 | 3-class macro-F1 |
|---|---|---|
| C1 video model alone | 0.714 ± 0.018 | 0.684 ± 0.020 |
| C2 umpire signal, rules (no training) | 0.268 | 0.322 |
| C2 umpire signal, learned | 0.441 ± 0.007 | 0.486 ± 0.012 |
| C1 + C2 fused | 0.716 ± 0.020 | 0.686 ± 0.022 |
| C1 + C2 + second look for leg byes, earlier version | 0.744 ± 0.001 | 0.722 ± 0.004 |
| C1 and C2 averaged over seeds, no second look (one system) | 0.705 | 0.669 |
| the same + second look, earlier version (`r2x`) | 0.741 | 0.715 |
| the same + second look with hard negatives and four shifted clips | 0.775 | 0.756 |
| nine video models from three rounds, no second look | 0.720 | 0.677 |
| **nine video models + the same second look (shipped)** | **0.790** | **0.764** |
| C1 **without** score-bug masking (leakage check, 1 seed) | 0.695 | 0.667 |

- **The umpire signal adds almost nothing** to the video model (0.716 against 0.714). On its own it is far better than
  chance, and learning it beats the hand-written rules (0.441 against 0.268).
- **The second look is what finds leg byes.** Without it the averaged systems find none of the 8 on this test. The earlier version found 1, the shipped one finds 3.
- **Letting the later models vote helps every other class** (0.775 to 0.790, accuracy 0.887 to 0.899): wide 0.839 to 0.857, four 0.875 to 0.888, six 0.889 to 0.929.
- **The test was scored three times with a complete system of averaged models**, once per version: 0.741, 0.775 and 0.790. Each version was picked on validation matches before its test score existed.
  The steps are small next to the uncertainty of the test (0.72 to 0.85). The evidence for them is the larger validation set below.
- **Averaging the seeds did not raise the test macro-F1** (0.741 against 0.744 for single seeds), although it gained 0.03 on validation. It does raise
  accuracy (0.892 against 0.886) and improves calibration (0.041 against 0.046). Both versions were scored on test; the choice was made on validation.
- **Hiding the score bug costs nothing**: the model that could see it scored lower, so we see no sign of it reading the score.

**Leg byes: what we tried.** Leg bye is the weakest class. All of this was measured on validation (814 deliveries,
14 leg byes) with the round-1 video models; nothing here was chosen on test.

| attempt | leg-bye F1 | macro-F1 | outcome |
|---|---|---|---|
| Single video models, three seeds | 0.14–0.22 | 0.71–0.75 | reference |
| Average of the three seeds | 0.22 | 0.741 | reference for the rows below |
| + lower leg-bye threshold on *normal* predictions (chosen leave-one-match-out) | 0.21 | 0.736 | no gain |
| + umpire signal at weight 0.1 / 0.25 / 0.5 | 0.12 / 0.00 / 0.00 | 0.727 / 0.713 / 0.732 | leg bye gets worse |
| + second-stage classifier on *normal* predictions, flip above 0.80 / 0.90 / 0.95 | 0.12 / 0.18 / 0.26 | 0.713 / 0.731 / 0.748 | not used |

The second stage is a logistic regression on frozen DINOv2 features (104 training leg byes against 1,500 normal
deliveries). Cross-validated by match, it reaches AUC 0.76 and average precision 0.18 where chance is 0.065: a real
but weak signal. Its best row is noise. It changes five clips, one correctly and four wrongly, and the threshold
would have been picked on the same 14 leg byes it is scored on.

**What helped: more leg byes in training, used only as a second look.** Retraining the same model on the second round of matches
(104 training leg byes instead of 41) did not raise the overall score, so it did not replace the main model. It is better at leg byes,
though, so it now re-checks only the deliveries the main model calls *normal* (§4.7). The rule was fixed before the later
rounds had scores: the stage ships only if val macro-F1 rises by at least 0.02 and *normal* F1 falls by no more than 0.02.

| validation, threshold chosen leave-one-match-out, mean over 3 main seeds | leg-bye F1 | leg byes found | macro-F1 | *normal* F1 |
|---|---|---|---|---|
| main model only | 0.18 | 1–2 of 14 | 0.735 | 0.955 |
| + second look, round 2 models | 0.43 | 6.3 of 14, with 16 calls | 0.785 | 0.955 |
| **+ second look, round 2 models on longer clips (chosen)** | 0.44 | 5.7 of 14, with 12.7 calls | 0.787 | 0.956 |

This is still a result on 14 leg byes, and **leg bye is not solved**. Windows can stop before the batters have finished running, so the shipped version lets the clip run on
to the next ball (at most 12 s).

**The first complete system.** On the last afternoon we compared complete systems on val, with every weight and threshold chosen leave-one-match-out. A new
system had to raise macro-F1 by at least 0.02 without losing more than 0.02 on wide, four or six, and be more accurate in at least 3 of the 5 matches.

| validation, 814 deliveries | macro-F1 | normal | wide | leg bye | four | six |
|---|---|---|---|---|---|---|
| single main model × umpire signal^0.1 + second look, mean of 3 seeds | 0.790 | 0.96 | 0.92 | 0.45 | 0.77 | 0.85 |
| **averaged main models × umpire signal^0.5 + second look (chosen at this point)** | **0.820** | 0.97 | 0.96 | 0.44 | 0.82 | 0.92 |
| the same, second look by round `r3x` (more matches) | 0.820 | 0.97 | 0.96 | 0.47 | 0.81 | 0.90 |
| the same, second look by round `r7` (hard negatives) | 0.837 | 0.97 | 0.96 | 0.52 | 0.82 | 0.92 |

The last row is best, but its gain has a 95% interval of 0.000 to 0.039 (paired bootstrap over matches). We had fixed the rule that this
interval must exclude zero, so it was not chosen. All of this rests on 14 leg byes, which was the real problem.

**The final choice, on 71 leg byes.** We therefore labelled 18 full Caribbean Premier League matches from their scorecards, as a second validation set. No model was
trained on this league. Together with the first set that makes 4,580 deliveries from 23 matches. The rule stayed the same, and every candidate and rule was written down in
`docs/DEVLOG.md` before any model had been scored on these matches (`scripts/final_choice_val2.py`, `eval/final_choice.json`).

| second look | leg byes found, of 71 | other balls called leg bye | leg-bye F1 | macro-F1 | gain, 95% interval |
|---|---|---|---|---|---|
| none | 0 | 4 | 0.00 | 0.652 | −0.067 to −0.017 |
| earlier version (`r2x`) | 10 | 12 | 0.22 | 0.695 | reference |
| more matches (`r3x`) | 13 | 28 | 0.23 | 0.698 | −0.013 to 0.020 |
| hard negatives (`r7`) | 13 | 29 | 0.23 | 0.698 | −0.009 to 0.017 |
| mean of `r2x` and `r7` | 14 | 24 | 0.26 | 0.703 | −0.004 to 0.023 |
| hard negatives with focal loss (`r10`) | 17 | 34 | 0.28 | 0.707 | −0.006 to 0.033 |
| `r10`, four shifted clips | 16 | 24 | 0.29 | 0.710 | −0.001 to 0.034 |
| mean of `r7` and `r10`, four shifted clips | 16 | 18 | 0.31 | 0.713 | 0.005 to 0.033 |
| **`r7`, four shifted clips (shipped)** | **17** | 23 | **0.31** | **0.713** | 0.002 to 0.038 |

- **Hard negatives.** The models were trained on for a few epochs on 1,636 clips, among them 136 leg byes and the 500 ordinary balls the previous round found most like one.
- **Shifted clips.** In the separate test below, the umpire's signal could be seen in 29 of the 55 leg byes and the earlier version still missed 18 of those. After the ball it saw about
  one frame every 0.8 s. Looking four times needs no training. For `r7` it found more leg byes with fewer false alarms; for `r10` the gain was small.
- **Two candidates pass.** The rule takes the one with the higher macro-F1; the two are equal to three decimals, so this is close to a coin toss.
- **New matches are harder.** This system scores 0.829 on the first validation set and 0.688 on the new league. The new labels come from the scorecard and were not checked by a person, so part of
  the gap may be wrong labels. Expect something closer to the lower number on footage unlike ours.

**One more step: the later models also vote.** So far they only re-checked *normal* balls, although they know all five classes. We wrote down a new set of candidates and scored them on the
same 4,580 deliveries (`scripts/final_choice_main.py`, `eval/final_choice_main.json`). All use the shipped second look; *normal* ×2 means its probability counts double.

| video models in the main decision | macro-F1 | normal | wide | leg bye | four | six | gain, 95% interval |
|---|---|---|---|---|---|---|---|
| round 1 only (shipped until then) | 0.713 | 0.950 | 0.810 | 0.306 | 0.725 | 0.775 | reference |
| round 1, *normal* ×2 | 0.721 | 0.954 | 0.814 | 0.309 | 0.742 | 0.786 | 0.002 to 0.013 |
| + `r7` | 0.739 | 0.958 | 0.827 | 0.330 | 0.773 | 0.808 | 0.013 to 0.038 |
| + `r7`, *normal* ×2 | 0.743 | 0.959 | 0.834 | 0.330 | 0.774 | 0.818 | 0.016 to 0.045 |
| + `r3x` + `r7` | 0.745 | 0.959 | 0.833 | 0.330 | 0.782 | 0.819 | 0.017 to 0.044 |
| + `r7` + `r10` | 0.747 | 0.960 | 0.837 | 0.330 | 0.782 | 0.828 | 0.020 to 0.047 |
| + `r7` + `r10`, *normal* ×2 | 0.744 | 0.960 | 0.829 | 0.330 | 0.782 | 0.816 | 0.017 to 0.043 |
| **+ `r3x` + `r7`, *normal* ×2 (shipped)** | **0.748** | 0.960 | 0.837 | 0.330 | 0.789 | 0.823 | 0.020 to 0.049 |

This gain is clearer than the one from the second look: all classes rise and no interval touches zero. Which models join matters little. These matches had already been used for the choice before, so the
gain is probably a little smaller in truth. The system now scores 0.848 on the first validation set and 0.724 on the new league.

**What did not help leg byes.** Training on with about 28 more leg byes of the new league, scored only on matches left out of training, gave more false alarms and no more hits (macro-F1 0.701 against 0.713).
Letting the second look also correct a *four* found 2 more leg byes without a new false alarm, but the interval of its gain starts at zero, so by our rule it is off.

**A separate leg-bye test.** Eight leg byes say little, so we built a second test from 16 West Indies matches that no model was
trained on: every leg bye in the Cricsheet scorecard, each paired with the nearest ball that went for one run off the bat
(`scripts/eval_legbye_set.py`, `eval/leg_bye_test.json`). The outcome comes from the scorecard. A vision model found the times, and a
person checked the leg byes. The rules were fixed before any score was seen, and the full pipeline ran on its own delivery windows.

| 55 leg byes and 55 look-alike singles | leg byes found | 95% interval | singles wrongly called leg bye |
|---|---|---|---|
| round-1 models only | 2 (4%) | 1–12% | 0 |
| with the second look, earlier version | 16 (29%) | 19–42% | 0 (at most 7%) |
| second look with hard negatives and shifted clips | 25 (45%) | 33–58% | 0 (at most 7%) |
| nine voting models, no second look | 5 (9%) | 4–20% | 0 (at most 7%) |
| **nine voting models with the second look (shipped)** | **29 (53%)** | 40–65% | **0** (at most 7%) |

So the second look does help, and it raised no false alarm here. Almost half of the leg byes are still missed. The idea of the shifted clips came from looking
at this very test, so the scores of the last versions are flattering; the choice itself was made on the validation matches. Half the balls in this test are leg byes, far more than in a match, so its numbers must not be
compared with the F1 scores above.

Class-balanced sampling is used in all our video training. We did not run a version without it, so we make no claim
about its effect.

Why is it so hard? Mostly because the evidence is not there. We looked at picture strips of about 30 validation leg byes that the system misses, up to 26 s after the ball. The umpire's signal
can be seen in about 6; in the others the broadcast shows players or the crowd instead. The other clue, ball on pad rather than bat, is a few pixels for a few frames. Without either, a leg bye looks exactly like a quick single. Our windows also cut some of
them short: 31% of training leg-bye windows are under 5 s, against 5% of wides and fours.

### 5.3 Detection and roles

**Detector** (300 test images, `eval/detection_metrics.json`, curves in `eval/detector_pr_curve.png`):

| | striker | non-striker | umpire | wicketkeeper | other | all |
|---|---|---|---|---|---|---|
| AP@50 | 0.897 | 0.923 | 0.801 | 0.876 | 0.713 | **0.842** |
| AP@50-95 | 0.818 | 0.836 | 0.757 | 0.780 | 0.613 | **0.761** |

**Role ablation** (`eval/role_ablation.csv`). Predicted and ground-truth boxes are matched with the Hungarian
algorithm at IoU ≥ 0.5; a match counts as correct only if the roles agree.

| mode | striker | non-striker | umpire | wicketkeeper | other | macro-F1 (4 roles) | macro-F1 (5) |
|---|---|---|---|---|---|---|---|
| ours: detector only | 0.872 | 0.882 | 0.795 | 0.812 | 0.715 | 0.841 | 0.815 |
| ours: detector + pitch geometry | 0.714 | 0.842 | 0.671 | 0.602 | 0.662 | 0.707 | 0.698 |
| ours: detector + geometry + temporal vote | 0.830 | 0.840 | 0.720 | 0.697 | 0.681 | 0.772 | 0.754 |
| **ours: detector + temporal vote (shipped)** | 0.877 | 0.876 | 0.807 | 0.860 | 0.725 | 0.855 | 0.829 |
| stock YOLO11m: detector only | 0.287 | 0.000 | 0.000 | 0.000 | 0.000 | 0.072 | 0.058 |
| stock YOLO11m + pitch geometry | 0.439 | 0.604 | 0.347 | 0.379 | 0.450 | 0.442 | 0.444 |

- **The temporal vote helps and the pitch geometry hurts.** Geometry was turned off on validation, before this test run; the
  test result agrees. The hand-written rule was better than nothing when the detector knew no roles, but is now weaker than the
  trained detector it would overrule.
- **Umpire recall is the weakest named role** for the detector alone (0.68, at precision 0.95).

### 5.4 Tracking

MOTA, ID switches and IDF1 (Bernardin & Stiefelhagen, 2008; Ristani et al., 2016), at IoU ≥ 0.5 on three test clips
(440 frames, 972 boxes; `eval/tracking_metrics.json`). The tracker is the same in both rows. HOTA was not computed.

| detector | IDF1 | MOTA | ID switches | false boxes |
|---|---|---|---|---|
| **Ours, fine-tuned on five roles (shipped)** | 0.641 | 0.680 | 30 | 198 |
| Stock YOLO11m (COCO, no roles) | 0.688 | 0.790 | 19 | 93 |

The stock detector scores higher, but it has no cricket roles, so it cannot replace ours. Three caveats apply:

- **The ground truth probably favours the stock detector.** It was pre-labelled with YOLO11x, trained on the same COCO
  data as the stock YOLO11m. On the clip whose pre-labels were saved unchanged, the stock detector reaches MOTA 0.98.
- **Three clips is a small sample**, so the difference is uncertain.
- **IDs restart at cuts** in our output but not in the ground truth, which lowers IDF1 in both rows.

These clips were not used to choose the detector or the tracker settings. The detector was chosen on validation mAP.

### 5.5 Runtime

One RTX 2080 Ti, per-pass speed in frames per second (`eval/runtime.json`). Pass 2 runs only inside delivery windows.

| video | length (min) | pass 1, segmentation | pass 2, people and pose | pass 3, render and export | total (min) | × real time |
|---|---|---|---|---|---|---|
| `bbl15_heat_scorchers` | 10 | 631 | 17.3 | 112 | 11 | 0.88 |
| `eng_pak_t20i` | 188 | 808 | 17.0 | 146 | 126 | 1.49 |
| `engw_nzw_t20i` | 162 | 802 | 17.5 | 152 | 127 | 1.28 |
| `mlc26_wf_miny` | 224 | 768 | 17.3 | 214 | 279 | 0.80 |
| `nz_sl_t20i3_2023` | 224 | 804 | 16.4 | 212 | 246 | 0.91 |
| `wi_pak_t20i_2025` | 204 | 752 | 16.8 | 149 | 127 | 1.61 |

Pass 2 is the bottleneck. These runs shared their node with training jobs, so they are not best-case timings. Without a GPU it also works, from a fresh clone with
`device=cpu`: a 24 s clip with one ball took about 3 minutes on a desktop CPU, half of it for the outcome step.

## 6. Qualitative results and failure analysis

The demo videos are all from matches **no model was trained on** (the six test matches; the leg bye is from the separate leg-bye test): `samples/videos/demo_wide.mp4`, `demo_legbye.mp4`,
`demo_four.mp4`, `demo_six.mp4` and `demo_full_over.mp4`. Each pick is described in `samples/videos/demos.json`.

![Six output frames from four matches](figures/outputs.jpg)

*Output frames from four matches no model was trained on. First three: one ball as it is bowled, the umpire tapping his raised knee, and the leg-bye
call; the team score went from 21 to 22 while the batter stayed on 13. Then a wide, a four and a six.*

The frames also show two weaknesses. On close-ups **the umpire is often labelled *other***, because most of the detector's training images
are from the bowler's end. One large person can also get **several overlapping boxes**. Neither affects the outcome: the umpire-signal
stream picks its person by size, not by role.

**The ten most confident mistakes on test** are 4 leg byes, 3 fours, 2 wides and 1 six, all called *normal*. The images and a note on each
are in [`eval/failure_cases`](../eval/failure_cases/README.md). They fall into these groups:

| what went wrong | cases | example |
|---|---|---|
| **Leg bye with no umpire signal, or only a tiny one, in the frames we looked at** | 4 | the ball hits the batter's helmet and the batters run one, as for a normal single |
| **Four or six whose ball is not clearly seen crossing the rope** | 2 | a fielder dives at the rope; it looks like a save, but the score goes from 41 to 45 |
| **Wide whose signal is not shown** | 2 | the stumps are broken and the umpire asks for a review; no wide signal in the frames we looked at |
| **Problem with the window itself** | 2 | a replay of the previous ball's four, counted as a new ball |

One more confident mistake is probably our label, not the model: labelled six, but the batter goes from 11 to 15. We left the label as it is, because correcting only the balls the
model disagrees with would raise the score unfairly.

In most of these cases the decisive moment is not on screen, or is only a few pixels wide. The score would reveal it, but we hide the score from the
model on purpose. The window problems and the doubtful label still count as errors in our scores.

**Seen while reviewing the val windows** (data problems, not model errors):

- replays from the opposite end that pass as a new bowler's-end shot, such as those after a six or a diving catch;
- windows that end before the ball reaches the rope or a fielder;
- windows that start when the batters are already running or the ball is dead.

## 7. Assumptions

The system expects the standard camera behind the bowler for every live ball. A ball shown only from another angle will not be found. In that view the
pitch has to be visible as a lighter strip inside green grass.

We assume that when the umpire signals, the broadcast shows it within 12 s of the start of the delivery, and that the signals are those of Law 2.13
in every format.

The score bug is assumed to sit in the top or bottom 30% of the picture and to stay put within a video. Only the labelling and the masking depend on this.

Video should run at a normal broadcast rate. Our val and test matches run at 25, 29.97, 50 and 60 fps. Rules given in seconds adapt to the rate, but a few
settings count frames and were tuned for 25–30 fps (§8).

## 8. Limitations

**Leg byes are not solved.** There are few examples, and what decides them is rarely on screen. A lower threshold, a stronger umpire signal and a
second-stage classifier on frozen features did not help on validation. A second set of models, trained on more matches and looking at each ball four times, did (§5.2), but on validation three in four leg byes are still missed, and two in three leg-bye calls on test are wrong.

**The data is small and unbalanced.** The test set is 6 matches, and leg byes are rare in real cricket, so the scores of the rare classes are uncertain. We
give the number of examples with every score for that reason.

**Fast-cut highlights lose deliveries.** We find 44 of 86 in the highlights test video, against 164 of 168 in the five full matches. The likely cause is the
8 s minimum gap that stops replays from counting twice. We left it alone, because changing it would also move the windows our labels are tied to.

**The training labels were not checked by a person.** They come from Cricsheet through the score-bug text, and can be wrong when the alignment slips or
the window is a replay. In 8 of the 21 round-1 train videos the score bug could not be read, including all the BBL ones and the one MLC match, so they give no training
labels and the training data covers fewer broadcasters than §3.1 suggests. Some validation labels are unchecked Cricsheet labels too, and model selection rests partly on them.

**The test labels were not made blind.** One person checked them all, but most outcomes, roles and track IDs were first suggested by the annotation model
(§3.3, §3.4). Nobody reviewed them a second time, so we do not know their error rate. While looking at the failures we found one label that is probably wrong (§6).
The camera-view labels were made with the same model's help (§3.5).

**The test set has more events than a real match.** It holds every window the weak labels called an event, but only a 25% sample of the others. Precision
and recall per class are valid on it. On a full match, where ordinary balls dominate, overall accuracy and the precision of the rare classes would be different, and
the precision lower. An event the weak labels missed is only reviewed if it falls in the 25% sample.

**Some windows do not show the whole ball.** 20 of the 399 reviewed val windows and 30 of the 523 test windows are shorter than 5 s. Some end before the
result is visible, others open after the ball has been played.

**Wickets and no-balls are not outputs.** They are labelled, but map to *normal*. A no-ball that is also hit for four is labelled by its extras type.

Smaller points:

- Two test matches run faster than 30 fps (`nz_sl_t20i3_2023` at 50, `mlc26_wf_miny` at 60). Settings counted in frames, such as the 45-frame track buffer
  and the every-5th-frame view check, cover less time on them.
- Track IDs restart at every shot cut, so the same player gets a new ID after each one.
- The umpire-signal stream takes the largest person as the umpire, so on a close-up of a batter it reads the wrong person.
- Outside the bowler's-end view, roles depend on the fine-tuned detector alone, and on close-ups it often calls the umpire *other*.
- Women's cricket is 4 of the 21 round-1 train matches, none of the val matches and 1 test match.

## 9. Improvements made during development

| change | why | before → after |
|---|---|---|
| Colour-rule view classifier → DINOv2 linear probe | the rules missed most FPV shots | not measured separately |
| Shot labelled FPV from its first 2 s, not the majority of the shot | the camera often zooms on the batter after release | not measured separately |
| New shot inserted at a sustained FPV run inside another shot | dissolves and missed cuts hid deliveries | not measured separately |
| FPV part of a window capped at 8 s | a missed cut made a 91 s "FPV shot" during a rain break | — |
| Adaptive cut threshold (×3 neighbourhood median) | slow pans caused false cuts | not measured separately |
| Wave detection suppresses the no-ball score | a waved arm (four) looks like a static arm (no-ball) in single frames | not measured separately |
| Pitch and grass thresholds relative to each frame's grass colour | fixed thresholds failed on sunlit or dry outfields | not measured separately |
| Cricsheet IDs corrected; global text alignment instead of greedy state matching | 3 videos were aligned to the wrong match, and one misread could derail the rest of a match | Cricsheet-labelled train windows 1,692 → 2,956; leg byes 20 → 41; agreement with reviewers 91% (258/284) → 94% (324/345) |
| Labels from score-bug changes alone dropped | reviewers agreed with 20 of 62 | — |
| Umpire-signal loss: zero weight for classes with no training windows | the absent *out* and *no-ball* classes had the largest weights and, through label smoothing, dominated the loss | val gesture macro-F1 0.08 → 0.48 (best seed; same training labels, though the val labels also gained human checks in between) |
| Fusion rule chosen by leave-one-match-out, not a class-balanced logistic regression | balancing turned 11 val leg byes into about 120 predictions | val macro-F1 0.52 → 0.64 (video alone, before the signal model was fixed) |
| Test labels restricted to reviewed ones | so metrics never rest on unchecked weak labels | — |

**Engineering** (from `docs/DEVLOG.md`):

- A `constraints.txt` keeps PyTorch on a CUDA 12 build matching the cluster driver.
- `PYTHONNOUSERSITE=1` avoids stale user packages.
- Videos are downloaded in H.264 rather than AV1, for reliable decoding.
- Jobs stay under the cluster's 20-job limit by using internal parallelism instead of large job arrays.

## 10. Future work

Leg byes come first. The video model sees the whole picture shrunk to 224×224, where a tap on the knee is a few pixels, and it still misses many signals that are on screen.
A second model that sees only the umpire, enlarged, should do better. Our quick attempts with body poses and frozen image features were too weak, because many other poses look like
a tap, so it needs a few hundred marked signals to train on. More leg byes would help as well: the shipped models learned from 136.

Next is **ball tracking**, so that wides and leg byes no longer depend on seeing the umpire. Detecting the contact between ball and pad, and
whether the batters run, would separate leg byes from ordinary runs. Public ball-by-ball commentary could help to build the training set for that: it often says how a leg bye
happened ("wears it on the pads"), so it could pick out the balls where the contact is clear.

Wickets and no-balls are already labelled and could become output classes. Kit colour and shirt numbers could carry a player's ID across shot cuts, and several
camera angles could be combined where a broadcaster provides them. The test set should also be labelled again, blind, by a second person.

To run on EdgeFleet-style hardware, the detector and pose model would go to TensorRT or ONNX with INT8 weights. The pipeline already runs the detector only
inside delivery windows, which saves most of the work. The video model would need a lighter backbone (X3D-S or a distilled VideoMAE), and for commercial use
one with a different licence, because our VideoMAE checkpoint is CC-BY-NC-4.0.

## 11. Acknowledgements and references

**Data**

- Cricsheet ball-by-ball data, cricsheet.org, Open Data Commons Attribution License (ODC-BY).
- Ravi, A., Venugopal, H., Paul, S. and Tizhoosh, H. R. (2018). *A Dataset and Preliminary Results for Umpire Pose
  Detection Using SVM Classification of Deep Features.* IEEE Symposium Series on Computational Intelligence
  (SSCI). doi:10.1109/SSCI.2018.8628877. Dataset: github.com/aaravindravi/A-Dataset-and-Preliminary-Results-for-Umpire-Pose-Detection-Using-SVM-Classification-of-Deep-Feature
- Broadcast footage: the official channels listed in `data/sources.csv`. Used for research and assessment only;
  not redistributed.
- Kay, W. et al. (2017). *The Kinetics Human Action Video Dataset.* arXiv:1705.06950 (pretraining data of the
  VideoMAE checkpoint).
- Lin, T.-Y. et al. (2014). *Microsoft COCO: Common Objects in Context.* ECCV (pretraining data of YOLO11).
- Marylebone Cricket Club. *The Laws of Cricket*, Law 2.13 (umpire signals).

**Models and methods**

- Tong, Z., Song, Y., Wang, J. and Wang, L. (2022). *VideoMAE: Masked Autoencoders are Data-Efficient Learners
  for Self-Supervised Video Pre-Training.* NeurIPS. Checkpoint `MCG-NJU/videomae-base-finetuned-kinetics`.
- Oquab, M. et al. (2024). *DINOv2: Learning Robust Visual Features without Supervision.* TMLR. Checkpoint
  `facebook/dinov2-small`.
- Jocher, G. and Qiu, J. (2024). *Ultralytics YOLO11* (detection and pose). AGPL-3.0.
- Aharon, N., Orfaig, R. and Bobrovsky, B.-Z. (2022). *BoT-SORT: Robust Associations Multi-Pedestrian Tracking.*
  arXiv:2206.14651.
- Zhang, Y. et al. (2022). *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* ECCV (used only
  to pre-label the tracking ground truth).
- Wang, L. et al. (2016). *Temporal Segment Networks.* ECCV (segment-based frame sampling).
- Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks.* ICML
  (temperature scaling).
- Kuhn, H. W. (1955). *The Hungarian Method for the Assignment Problem.* Naval Research Logistics Quarterly.
- Bernardin, K. and Stiefelhagen, R. (2008). *Evaluating Multiple Object Tracking Performance: The CLEAR MOT
  Metrics.* EURASIP Journal on Image and Video Processing.
- Ristani, E. et al. (2016). *Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking.*
  ECCV Workshops (IDF1).
- EasyOCR, JaidedAI. Apache-2.0.

**Libraries**

- PyTorch and torchvision;
- Hugging Face Transformers, Accelerate and Hub;
- Ultralytics; timm; scikit-learn; SciPy; NumPy; pandas;
- OpenCV; decord; FFmpeg; yt-dlp; OmegaConf;
- Matplotlib and seaborn; TensorBoard; pytest; jsonschema.

