# Cricket broadcast understanding: delivery outcomes, player roles and tracking

**EdgeFleet.AI Computer Vision Assessment: technical report**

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

### 1.2 Highlights

- **It works end to end on unseen matches.** One command turns a raw broadcast into an annotated video, per-frame JSONL and CSV, and one record per delivery.
- **It finds the balls.** 164 of 168 live deliveries in five full test matches (97.6%).
- **Its calls can be trusted for wides, fours and sixes.** 149 of its 154 such calls on test are right (97%), with F1 scores of 0.86, 0.89 and 0.93.
- **It finds leg byes, the hardest class.** On a separate test of 55 leg byes it finds 29, where our first models found 2, and it raises no false alarm on 55 look-alike singles.
- **It knows who is who.** Macro-F1 over striker, non-striker, umpire and wicketkeeper is 0.855. A stock detector with hand-written position rules reaches 0.442.
- **The data is our own.** 58 broadcasts (about 208 hours) from official channels, labelled semi-automatically with 94% agreement with a human reviewer, and split by match.

### 1.3 Headline results (test matches only)

| component | metric | value |
|---|---|---|
| Delivery outcome, 5 classes (normal / wide / leg bye / four / six) | macro-F1 · accuracy · ECE | 0.790 · 0.899 · 0.041 |
| The same, read from the pipeline's own output on the six videos | macro-F1 · accuracy · ECE | 0.777 · 0.902 · 0.038 |
| Delivery outcome, brief's 3 classes (wide / leg bye / boundary) + normal | macro-F1 · accuracy | 0.764 · 0.906 |
| Separate leg-bye test, 55 leg byes and 55 singles | leg byes found · false alarms | 29 (53%) · 0 |
| Delivery segmentation | recall on five full matches · recall on a highlights video · precision (all six) | 0.976 · 0.512 · 0.816 |
| Role detector (YOLO11m fine-tuned) | mAP@50 · mAP@50-95 | 0.842 · 0.761 |
| Roles (detector alone → + temporal vote, as shipped) | macro-F1 over the 4 named roles | 0.841 → 0.855 |
| Tracking (BoT-SORT + ReID) | IDF1 · MOTA · ID switches | 0.641 · 0.680 · 30 |
| Runtime on one RTX 2080 Ti, everything included | speed relative to real time, range over 6 test videos | 0.42× – 1.58× |

The 6 test matches were never used for training or for choosing models. A person checked every test label, most of them with a model's suggestion visible (§3.3). The limitations are in §8, and
every experiment, including those that did not work, is in the [technical appendix](technical_appendix.md).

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

### 2.2 Why we classify a delivery window

The outcome of a ball is usually not visible at the moment of release. The broadcast first shows the bowler's-end view ("FPV"), then follows the ball, sometimes to the rope, and then often shows the umpire, who
**signals the outcome**: both arms out for a wide, a tapped raised knee for a leg bye, an arm waved across the chest for a four, both arms raised for a six.

So the unit we classify is a **delivery window**: the FPV shot plus what follows, until the next FPV shot or 12 seconds. The video models take 6 frames from the FPV shot and 10 from the follow-up, so
both parts are always represented. The umpire-signal stream looks only at the follow-up. The overlay marks the frame where a signal was found, which makes a decision easy to check.

### 2.3 Output formats

- **`output.mp4`**: a box per person coloured by role with track ID and confidence, a banner with the outcome, a timeline of all deliveries and a small display with delivery number, view and speed.
- **`frames.jsonl`** and **`frames.csv`**: every person in every frame, with track ID, role, confidences and box.
- **`events.json`**: for each delivery its time span, outcome, confidence, the probabilities of each stream and the frame of the umpire's signal.

JSON Schemas are in `src/cricketcv/io/schemas/` and are checked in the tests.

## 3. Data

### 3.1 Sources and licences

**Our footage.** 58 videos from official channels, 207.6 h in total: New Zealand Cricket, the ECB, Lord's, Windies Cricket, MLC, SA20, county clubs, the Big Bash and others. They cover men's and women's cricket,
T20s, ODIs and a Test, day and night games, and the graphics of several broadcasters. Full matches supply the wides and leg byes that highlights cut. On top of these, 15 more matches train only the
later video models, 18 Caribbean Premier League matches form a second validation set, and 16 matches form the separate leg-bye test.

The footage is used for research and assessment only and is **not redistributed**. The repository holds URLs (`data/sources.csv`), timestamps, our labels, derived annotations and short processed demo clips.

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

| split | matches | hours |
|---|---|---|
| train, two rounds | 47 | 178.1 |
| validation | 5 | 12.6 |
| **test** | **6** | 16.9 |
| extra training matches, later video models only | 15 | 61.8 |
| second validation set | 18 | 74.8 |
| separate leg-bye test | 16 | only the balls tested |

Neighbouring balls of one match share the ground, light, kit, graphics and players, so a split by clip would overstate the scores. Every window, frame and crop inherits its match's split. Validation matches are used for all choices;
**no threshold, model or rule was chosen on the 6 test matches**. They span five broadcast styles, a women's match and a highlights package.

### 3.3 Delivery labels: automatic first, then checked by a person

1. **Windows** come from the pipeline's own segmentation, so labels attach to exactly what the model sees.
2. **Score reading.** The score bug is located automatically and read with EasyOCR before each ball.
3. **Alignment with the scorecard.** Dynamic programming aligns these readings with Cricsheet's ball-by-ball record of the match. Cricsheet knows the extras type, so this separates leg byes from runs and
   wides from no-balls, which the score alone cannot do. The correct match fits 55–98% of the windows exactly, a wrong one at most 19%, so a mismatch is caught.
4. **Review.** A reviewer watches clips in a browser tool and accepts or changes the label. On validation the reviewer agreed with **324 of 345** scorecard labels (94%).

| class | train, both rounds | validation | test |
|---|---|---|---|
| normal | 7,914 | 638 | 219 |
| four | 1,067 | 94 | 101 |
| six | 214 | 45 | 44 |
| wide | 308 | 23 | 35 |
| leg bye | 104 | 14 | 8 |

Training labels are automatic. All test labels were checked by one person. For 462 of the 523 test clips a vision-language model had suggested a label, and the reviewer kept 459 of those, so the test is
**checked, not labelled blind**.

**The score bug is used only to make labels, never as a model input.** It is blacked out in every frame the outcome models see. A model trained without the blackout did no better (0.695 against 0.714), so reading the
score is not what drives the results.

### 3.4 Person, role and tracking labels

YOLO11x finds the people in 2,640 frames. We then marked the role of every person in 312 train and validation images with the help of an annotation model, and a small classifier on DINOv2 features
carried these roles over to the other train and validation images (leave-one-match-out macro-F1 0.90). The 300 test images were pre-corrected by the annotation model, and a person then went through all of them. Tracking is tested on three clips
(440 frames, 972 boxes) and segmentation on 254 releases, both pre-labelled by a model and checked by a person.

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

The trained detector turned out to be better without the geometry prior (§5.3), so the shipped system uses the detector, the temporal vote and the assignment.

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

- **Fusion.** The video stream is the mean of three groups of three models: round 1, `r3x` and `r7`, the last as the mean of four shifted clips (below). The umpire stream is the mean of its
  three seeds. The outcome is *p* ∝ video × pose^0.5, with *normal* counted double. The groups and the factor were chosen on 23 validation matches (§5.2).
- **Decision:** the most likely class.
- **Second look for leg byes** (`leg_bye_stage`). A delivery that ends up *normal* is looked at again for leg byes by the `r7` models,
  which were trained on more matches and on ordinary balls that look like leg byes (§5.2). They see the ball four times. Each time the 16 frames are shifted
  by a quarter of their spacing, because a tap on the knee lasts about a second and can fall between two frames of a single clip. If the highest of the four
  mean leg-bye probabilities is above a threshold (0.5), the call becomes *leg bye*. Nothing else can change, so no ball called wide, four or six is affected.
  The models and the threshold were chosen on validation matches.
- **The brief's 3-class view:** *boundary* = four ∪ six.

## 5. Experiments

All results are on test matches unless stated otherwise.

### 5.1 Delivery segmentation

| metric | value |
|---|---|
| recall, five full matches (15 ten-minute spans) | **164 of 168 (0.976)** |
| recall, fast-cut highlights video | 44 of 86 (0.512) |
| precision within the marked spans, all six | 208 of 255 (0.816) |
| duplicate windows | 0 |

A delivery counts as found if its release lies inside the bowler's-end part of a window. Most of the false windows we looked at are replays.

### 5.2 Delivery outcome

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| normal | 0.877 | 0.977 | 0.924 | 218 |
| wide | 0.964 | 0.771 | 0.857 | 35 |
| leg bye | 0.333 | 0.375 | 0.353 | 8 |
| four | 0.965 | 0.822 | 0.888 | 101 |
| six | 0.975 | 0.886 | 0.929 | 44 |
| **macro** | 0.823 | 0.766 | **0.790** | 406 |

![Confusion matrix, 5 classes](../eval/confusion_5class.png)

**The pipeline gives the same answers.** These scores come from saved clips. The full pipeline, run on the six videos, makes the same call on 403 of the 406 balls. The other three are borderline leg-bye calls in one match, and they go two
the right way and one the wrong way: macro-F1 0.777, accuracy 0.902, 2 of 8 leg byes with 4 false alarms. One rare ball moves the macro-F1 by more than 0.01.

The 95% interval of the macro-F1 is 0.72 to 0.85, because the rare classes are small. Most errors are events called *normal* (30 of 41): the system is careful, and when it does call a wide, a four or a six it is
almost always right.

**What each part adds** (`eval/activity_ablation.csv`):

| variant | 5-class macro-F1 | 3-class macro-F1 |
|---|---|---|
| umpire signal, hand-written rules | 0.268 | 0.322 |
| umpire signal, learned (3 seeds) | 0.441 ± 0.007 | 0.486 ± 0.012 |
| video model (3 seeds) | 0.714 ± 0.018 | 0.684 ± 0.020 |
| video + umpire signal (3 seeds) | 0.716 ± 0.020 | 0.686 ± 0.022 |
| three averaged video models + second look for leg byes | 0.741 | 0.715 |
| + hard negatives and four shifted clips in the second look | 0.775 | 0.756 |
| **+ nine voting video models (shipped)** | **0.790** | **0.764** |

The last three rows are the complete systems we scored on test, in this order. Each was chosen on validation matches before its test score existed.

**The choice on validation.** The final system was chosen on 4,580 deliveries from 23 matches, 18 of them from a league no model was trained on. The rules were written down before any candidate was scored
(`eval/final_choice.json`, `eval/final_choice_main.json`).

| validation, 4,580 deliveries | macro-F1 | normal | wide | leg bye | four | six |
|---|---|---|---|---|---|---|
| three video models, no second look | 0.652 | 0.950 | 0.810 | 0.000 | 0.725 | 0.775 |
| + second look | 0.713 | 0.950 | 0.810 | 0.306 | 0.725 | 0.775 |
| **+ nine voting models (shipped)** | **0.748** | 0.960 | 0.837 | 0.330 | 0.789 | 0.823 |

The last step improves every class, and the 95% interval of its gain is 0.020 to 0.049 (paired bootstrap over matches).

**Leg byes.** Eight leg byes say little, so we built a second test from 16 matches that no model was trained on: every leg bye on the scorecard, each paired with the nearest ball that went for a single.

| 55 leg byes and 55 look-alike singles | leg byes found | 95% interval | singles wrongly called leg bye |
|---|---|---|---|
| first video models | 2 (4%) | 1–12% | 0 |
| + second look, first version | 16 (29%) | 19–42% | 0 |
| + hard negatives and four shifted clips | 25 (45%) | 33–58% | 0 |
| **+ nine voting models (shipped)** | **29 (53%)** | 40–65% | **0** (at most 7%) |

Three things changed along the way: more leg byes in training (136 instead of 41), training on the ordinary balls that look most like one, and looking at each ball four times with the frames shifted, because a tap on the
knee lasts only about a second. The idea for the shifted clips came from studying this test, so the later rows are somewhat flattering. Half the balls here are leg byes, far more than in a match.

### 5.3 Detection and roles

| 300 test images | striker | non-striker | umpire | wicketkeeper | other | all |
|---|---|---|---|---|---|---|
| AP@50 | 0.897 | 0.923 | 0.801 | 0.876 | 0.713 | **0.842** |
| AP@50-95 | 0.818 | 0.836 | 0.757 | 0.780 | 0.613 | **0.761** |

| role F1 (`eval/role_ablation.csv`) | striker | non-striker | umpire | wicketkeeper | macro-F1 (4 roles) |
|---|---|---|---|---|---|
| stock YOLO11m + pitch geometry | 0.439 | 0.604 | 0.347 | 0.379 | 0.442 |
| ours: detector only | 0.872 | 0.882 | 0.795 | 0.812 | 0.841 |
| ours: detector + geometry + temporal vote | 0.830 | 0.840 | 0.720 | 0.697 | 0.772 |
| **ours: detector + temporal vote (shipped)** | 0.877 | 0.876 | 0.807 | 0.860 | **0.855** |

Fine-tuning nearly doubles the role score of the stock detector with position rules. Voting over each track helps most for the wicketkeeper. The geometry prior is useful only when the detector knows no roles, so it is off; that was decided on
validation, and the test agrees.

### 5.4 Tracking

| detector, three clips, 440 frames | IDF1 | MOTA | ID switches |
|---|---|---|---|
| **ours, five roles (shipped)** | 0.641 | 0.680 | 30 |
| stock YOLO11m, no roles | 0.688 | 0.790 | 19 |

The stock detector tracks people better but cannot tell their roles. The clips were pre-labelled with a model trained on the same data as the stock detector, which probably favours it.

### 5.5 Runtime

One RTX 2080 Ti, per-pass speed in frames per second (`eval/runtime.json`). Pass 2 runs only inside delivery windows.

| video | length (min) | pass 1, segmentation | pass 2, people and pose | outcomes (min) | pass 3, render and export | total (min) | × real time |
|---|---|---|---|---|---|---|---|
| `bbl15_heat_scorchers` | 10 | 631 | 17.3 | 7 | 33 | 24 | 0.42 |
| `eng_pak_t20i` | 188 | 808 | 17.0 | 11 | 229 | 123 | 1.53 |
| `engw_nzw_t20i` | 162 | 802 | 17.5 | 10 | 271 | 122 | 1.32 |
| `mlc26_wf_miny` | 224 | 768 | 17.3 | 21 | 379 | 273 | 0.82 |
| `nz_sl_t20i3_2023` | 224 | 804 | 16.4 | 15 | 337 | 242 | 0.93 |
| `wi_pak_t20i_2025` | 204 | 752 | 16.8 | 11 | 203 | 129 | 1.58 |

Pass 2 is the bottleneck. The outcome step is timed from the job logs. `bbl15_heat_scorchers` had only two CPU cores, which explains its slow outcome and render steps. These runs shared their node with training jobs, so they are not best-case timings. Without a GPU it also works, from a fresh clone with
`device=cpu`: a 24 s clip with one ball took about 3 minutes on a desktop CPU, half of it for the outcome step.

## 6. Qualitative results and failure analysis

The demo videos are all from matches **no model was trained on** (the six test matches; the leg bye is from the separate leg-bye test): `samples/videos/demo_wide.mp4`, `demo_legbye.mp4`,
`demo_four.mp4`, `demo_six.mp4` and `demo_full_over.mp4`. Each pick is described in `samples/videos/demos.json`.

![Six output frames from four matches](figures/outputs.jpg)

*Output frames from four matches no model was trained on. First three: one ball as it is bowled, the umpire tapping his raised knee, and the leg-bye
call; the team score went from 21 to 22 while the batter stayed on 13. Then a wide, a four and a six.*

Two weaknesses also show. On close-ups **the umpire is often labelled *other***, because most of the detector's training images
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

## 7. Assumptions

The system expects the standard camera behind the bowler for every live ball. A ball shown only from another angle will not be found. In that view the
pitch has to be visible as a lighter strip inside green grass.

We assume that when the umpire signals, the broadcast shows it within 12 s of the start of the delivery, and that the signals are those of Law 2.13
in every format.

The score bug is assumed to sit in the top or bottom 30% of the picture and to stay put within a video. Only the labelling and the masking depend on this.

Video should run at a normal broadcast rate. Our val and test matches run at 25, 29.97, 50 and 60 fps. Rules given in seconds adapt to the rate, but a few
settings count frames and were tuned for 25–30 fps (§8).

## 8. Limitations

- **Leg byes are only partly solved.** On the 6 test matches the system finds 3 of 8 and makes 6 false calls (2 and 4 in the full pipeline's output); on the larger validation set it finds 18 of 71. Often nothing on screen shows what it was: in about 30 missed validation leg byes we looked at, the umpire's
  signal could be seen in about 6.
- **The test set is small.** 6 matches and 406 deliveries, with 8 leg byes. The macro-F1 could be anywhere from 0.72 to 0.85.
- **Labels were not made blind.** One person checked the test labels with model suggestions visible, so their error rate is not known. Training labels are automatic, and the second validation set uses scorecard labels that nobody checked.
- **New leagues are harder.** On validation the system scores 0.85 on the first set of matches and 0.72 on the league it was not trained on. Expect something closer to the lower number on unfamiliar footage.
- **Fast-cut highlights lose about half their deliveries**, probably because of the rule that stops replays from being counted twice.
- **The test has more events than a real match**, so on a full match the accuracy and the precision of the rare classes would differ, and that precision would be lower.
- **The umpire-signal stream adds almost nothing** to the video model (0.716 against 0.714).
- **Track IDs restart at every cut**, and the tracker does worse than with a stock detector (§5.4). On close-ups the umpire is often labelled *other*.
- **Wickets and no-balls are not output classes**; they count as *normal* in the output and are left out of the scores.
- **Licence.** The video models start from a non-commercial checkpoint (CC-BY-NC-4.0), so a product would need another backbone.

## 9. Improvements made during development

| change | before → after |
|---|---|
| Global alignment with the scorecard instead of ball-by-ball matching | scorecard-labelled train windows 1,692 → 2,956; agreement with the reviewer 91% → 94% |
| Role labels redone with a classifier instead of position rules | macro-F1 of the labels 0.42 → 0.90 |
| Umpire-signal training fixed for classes without examples | validation macro-F1 0.08 → 0.48 |
| Second look for leg byes, with hard negatives and shifted clips | validation macro-F1 0.652 → 0.713; separate test 2 → 25 of 55 leg byes |
| Later video models vote in the main decision | validation macro-F1 0.713 → 0.748; test 0.775 → 0.790 |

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

