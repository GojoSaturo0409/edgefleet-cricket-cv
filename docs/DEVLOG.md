# DEVLOG

Running log of what was tried, what failed, and the numbers. The report's "improvements made during
development" section is built from this file.

## 2026-12-11 (Fri) — M0 setup
- Ada HPC: account `research`/QoS `medium` (4 GPUs max). Nodes gnode045+ are RTX 2080 Ti (11 GB, Turing):
  pinned torch 2.5.1+cu121, fp16 AMP (no bf16).
- `/share1` user quota is full (pre-existing data) -> all data on node-local `/scratch` of one pinned data node
  (gnode049); jobs pinned with `--nodelist` via `hpc/submit.sh`. Our QoS = 4 GPUs = 1 node, so no parallelism lost.
- Env build #1 picked up stale packages from `~/.local` (pip "Requirement already satisfied ... ~/.local").
  Fix: `PYTHONNOUSERSITE=1` everywhere.
- YouTube: yt-dlp 2024.04 fails ("Precondition check failed"); yt-dlp 2026.12 + node JS runtime works. Default
  stream is AV1 -> force H.264 (avc1) <=720p for reliable decoding with OpenCV/decord.
- FPV dataset (KumailAbb/FPVShotDetection) releases only (YouTube id, frame number) lists + VOC boxes;
  frames would have to be rebuilt from ~65 source videos. Not done; dataset not used.
- 32 candidate videos from official channels (NZC, ECB, CWI, MLC, SA20, county, BBL, cricket.com.au);
  89 h total; split by match 21/5/6 (train/val/test).

## 2026-12-12 (Sat, early) — M0 cont.
- Env build #3 failed at the CUDA smoke test: an unconstrained `pip install -r requirements.txt` upgraded torch to
  2.15 (CUDA 13 wheels), but Ada's driver is 12.8 ("driver too old"). Fix: `constraints.txt` (torch 2.5.1,
  torchvision 0.20.1, numpy<2, pandas<3, onnxruntime-gpu<1.21) passed with `-c` to every pip call; the env script
  now repairs an existing env in place (drop all nvidia-*/cuda-* wheels, force-reinstall cu121 torch) instead of a
  60-min rebuild. CPU `onnxruntime` pulled in by rtmlib shadows `onnxruntime-gpu` -> uninstalled explicitly.
- QoS `medium` caps a user at **20 submitted jobs**: a 32-task array is rejected outright. Downloads and
  auto-labelling now run as single jobs with internal parallelism (`xargs -P 6`) and skip finished items.
- A conda prefix env has no `bin/activate` (only conda-pack'ed copies do): `activate_env` sets PATH directly.
- Downloads from gnode049: ~50 MB/s aggregate with 6 parallel yt-dlp -> ~130 GB in < 1 h.
- gnode049 has 4 GPUs but other users hold 3 of them: GPU-heavy M3 jobs may need data copied to a second
  gnode045+ node with `hpc/migrate.sh`.
- Added evaluation tooling ahead of the data: role ablation (re-runs `refine_shot` offline in det/geo/geo_temp
  modes on identical detections), segmentation P/R (GT release marks + review verdicts), CLEAR-MOT/IDF1
  (own implementation, unit-tested) on sparse hand-corrected track GT, DINOv2 linear-probe view classifier.

## 2026-12-12 (Sat, night) — label and model fixes
- **Labels.** A check of all 32 videos found 3 wrong Cricsheet ids (incl. test match eng_pak_t20i) and filled 17 empty ones.
  One aligned window used to be enough to accept a known id, which hid the error (5-12 of ~300 windows aligned). New
  `align_text` (global DP on all numbers in the score-bug text): train 1,692 -> 2,956 labelled windows, leg byes 20 -> 41.
  First human labels (399 val windows): Cricsheet labels right 324/345, score-change labels 20/62 -> the latter dropped.
- **Umpire-signal GRU.** Absent classes (out, no_ball) had loss weight 1 against 1/1808 for normal; with label smoothing the
  model learned to predict them. Val gesture macro-F1 0.08 -> 0.48 (seeds 0.45 / 0.45 / 0.48). Sequences are now packed.
- **Fusion.** The class-balanced LR predicted ~120 leg byes on val (11 real). Leave-one-match-out on val: video alone 0.641, best
  fusion 0.627, balanced LR 0.515. With the fixed GRU and human val labels, video alone and video x pose^0.5 tie at 0.700.
- **OOM.** Test inference died at 18 GB: decord kept ~13 GB after scoring a 3.7 h 50 fps match, into the export pass. The reader
  is now reopened every 10 windows and dropped before export.
- **Roles.** Rendered frames showed the bowler as umpire and, in some matches, everyone as "other". Cause: no pitch found on
  ~60% of the detector's images -> all "other" -> the detector learned it. New role labels from a DINOv2 + layout classifier
  fitted on 252 marked train images (model-assisted marks): label macro-F1 on marked val people 0.42 -> 0.90. In the pipeline a
  missing pitch no longer forces "other", and NMS is class-agnostic (~9% of boxes were second boxes on the same person).
- Data node moved gnode049 -> gnode074 (3 free GPUs). All outcome models are being retrained on the new labels.

## 2026-12-13 (Sun, morning) — audit before the freeze
- **Wrong detector shipped.** The detector retrained on the new role labels was trained on gnode049 and never reached the data
  node, so every test run so far used the old one. `select_models.py` now prefers `detector_r2`. Same test images: mAP@50 0.538 -> 0.842.
- **Round 2 was never trained.** Its prep job finished its work but was flagged out-of-memory, and SLURM cancelled the training
  behind it. Resubmitted on the cached data; it replaces round 1 only if better on val.
- **Pitch geometry off.** With the retrained detector the prior lowers role F1 on 60 marked val images (0.882 -> 0.788; with track
  vote 0.868). Track vote + one-per-role assignment without it: 0.916. Now the default; COCO weights still use the prior.
- `configs/infer.yaml` now defaults to our trained models and stops early if they are missing. Before, the README command silently
  ran the COCO + rules baseline.
- Test labels, role corrections, track IDs and release marks imported. Most were suggested by a vision-language model and checked by a person.
- **Leg bye, tried on val and not shipped.** Three-seed averaging (leg-bye F1 0.22) and a lower leg-bye threshold (0.21) do not help.
  Second stage on "normal" predictions: logistic regression on frozen DINOv2-small features, 104 train leg byes against 1,500 normals,
  8-fold CV grouped by match: AUC 0.76, AP 0.18 (chance 0.065). On val, every threshold up to 0.9 lowers macro-F1; 0.95 flips
  5 clips and gains +0.007, which is one more leg bye found and four false alarms.
- Cause, from stills of 13 val leg byes: a clear umpire signal in 1 of 13, and 3 windows under 3 s. In train, 31% of leg-bye windows
  are under 5 s against 5% of wides and fours.
- Public data checked: CricBench has 6 leg byes (one match, 3 of them verified, all in its test split); Cricket_Delivery_Videos has none.
- `promote_round.py`: round 2 must raise val macro-F1 and may not lower normal, wide, four or six by more than 0.02. Set before
  round 2 finished training. Tightened at about 11:15, also before it finished (per-epoch val scores had been seen): the mean gain must be
  at least 0.02, about the spread between round-1 seeds, so a tie keeps round 1.
- README, dataset card and report §3 rewritten: both data rounds, real counts, and who or what made each label (automatic, model-suggested,
  person-checked). `download_weights.sh` now fails if any file is missing, and `infer.py` also stops if the view classifier is missing.

## 2026-12-13 (Sun, 13:00) — leg byes, second attempt
- **Round 2 is better on leg byes** (val F1 0.40 and 0.26 for two seeds, against 0.22, 0.22, 0.14), but worse on wides and, for one seed, sixes.
  As a second stage that may only turn round 1's *normal* into *leg bye*: finds 5 of 14 with 7 false alarms, against 2 of 14 with 2;
  val macro-F1 0.741 -> 0.773 with the threshold chosen leave-one-match-out. Wide, four and six cannot change.
- **Cut-short clips.** A window ends at the next bowler's-end shot even when that shot is too close (< 8 s) to start a new window. 42 of 104
  train leg byes are affected. Model clips now run on to the next window (max 12 s); windows and labels are unchanged. Training: `r2x`.
- **Six round-2 matches were never labelled:** the overnight job stopped starting new matches at 03:15. Their videos are on disk; labelling now.
- **Rule, fixed before any `r2x` score exists:** the leg-bye stage ships only if, with its threshold chosen leave-one-match-out on val, macro-F1
  rises by at least 0.02 and normal F1 drops by at most 0.02. Among candidates the highest such val score wins. Test is scored once, at the end.
  With 14 val leg byes and several variants tried, the val gain will be optimistic.
- **Leg-bye stage built** (`leg_bye_stage`, `LegByeModel`, `select_legbye.py`). With all three round-2 seeds, val leg-bye F1 0.18 -> 0.43 (6.3 of
  14 found, 16 calls) and macro-F1 0.735 -> 0.785, threshold chosen leave-one-match-out. A provisional scoring run printed macro-F1 on the
  *unchecked* test labels (0.631 -> 0.646); it was not used for any choice.
- **Last day runs unattended** (`hpc/finish.sbatch`): final scoring, rendering and demos once the `r2x` round ends; again only if round 3 wins on val by 17:15.
- **Two extra test sets, planned before any model output on them was seen.** (1) 55 leg byes from 16 unused West Indies matches, each paired with the
  nearest ball of the same innings that went for one run off the bat; ball list from Cricsheet, times marked by hand. Reported on its own as recall
  and false-alarm rate, never mixed into the main test scores or used to choose a model. (2) Ball marks on two 10-minute spans (20% and 75% of the video)
  of each full test match, because the mid-match spans of `mlc26_wf_miny` and `nz_sl_t20i3_2023` fell mostly in the innings break (1 and 3 balls).
- **First full test renders with the leg-bye stage (round 2), looked at before the final run.** On three matches it calls 11 leg byes; by Cricsheet
  one is right (`eng_pak_t20i` 2.4) and about ten real ones are missed. So the val gain may not carry over. Nothing was changed because of this: the
  rule that decides whether the stage ships was fixed earlier and uses val only. The final test scores will be reported as they come.

### 13 Dec, 16:05: rule for changing the outcome system after the 16:30 results (written before any of these scores were seen)
- Candidates: any combination of the trained rounds (averages, per-class mixes, stacking, class weights, several clips per ball), and rounds 3 and 4.
- Everything a candidate chooses (weights, thresholds) is chosen inside leave-one-match-out on validation. Test is not read.
- It replaces the current system only if validation macro-F1 rises by at least 0.02 over the current *type* of system (mean over the three main
  seeds, not the one shipped seed, which was picked for its score), wide, four and six do not drop by more than 0.02 each, and it wins in at least
  3 of the 5 validation matches. Last change 20:00.
- Added 16:15, before any of its scores: round `r3s`, the round-3 data on a VideoMAE-B pre-trained on Something-Something v2 (motion) instead of Kinetics.
- Changed 17:10, before any of its scores: round `r4x` (15 more matches) now starts from the three `r3x` models (8 epochs, learning rate 2e-5)
  instead of from Kinetics (20 epochs). The first try was starved by a slow disk and would not have finished in time.
- Added 16:57, before any of its scores: round `r5`, a leg-bye second look on clips of up to 18 s instead of 12 s, fine-tuned from the `r2x`
  models. The idea came from the separate leg-bye test: in 15 of the 29 leg byes with a visible umpire signal, the marked stretch runs past 12 s.
  That test is therefore not a blind test of `r5`.
- Added 17:55, before any of their scores: rounds `r7` and `r8`, both aimed at leg byes, after outside advice (below).

### 13 Dec, 18:25: leg byes, third attempt
Outside reviewers suggested separating the cues. What we tried, all compared on validation with the rule above:
- **Signal times for the 158 training leg byes**, found by a vision model from the video and the score graphic, for training only
  (`data/labels/leg_bye_signals_train.csv`). 20 of the 158 are not leg byes (the run went to the batter, or no run was scored) and 2 are unclear.
  All 22 are left out of `r7` and `r8`. The signal is visible in 65, typically 10 s after the ball; in 9 it comes later than 12 s.
- **`r7`, hard negatives:** the `r4x` models trained on for 8 epochs with the 500 normals they find most like a leg bye. The first seed has
  val macro-F1 0.789, the best single model so far.
- **`r8`, batter crop:** 13 of 16 frames are a 500-pixel crop around the batter, 7 of them within 1 s of the sharpest sound. Val macro-F1 is about 0.60.
- **Knee tap:** a frame-level classifier on the poses of every person, up to 22 s after the ball. Average precision on val leg byes
  0.14, against 0.05 for the umpire-signal model and 0.41 for the `r2x` video models. Only 34 of the 65 signals gave usable poses.
- **Bat or pad sound:** AudioSet features around the sharpest sound: AUC 0.65 on other training matches, 0.68 on val. Too weak to use.
- **Fusion rules:** noisy-or (0.796) and "the signal can only raise a class" (0.800) are worse than the product (0.820).
- Adding the knee tap or the sound to the second look changes macro-F1 by less than 0.005, which is one ball.
- The 18 s round `r5` was stopped after the first minutes to free its GPUs for `r7` and `r8`; it has no scores.
- The training script prints test macro-F1 on the *unchecked* labels when a model finishes. For `r4x` seed 1 this was seen (0.623). It was not used for any choice.
- **Final choice, fixed 18:29** (single-seed scores of `r3s`, `r7` and `r8` had been seen, their averages had not). About ten variants have been
  compared on the same 14 val leg byes, so small gains are likely luck. The default is the mean of the three main models x umpire signal^0.5 with the
  `r2x` second look (val macro-F1 0.820, passes the 16:05 rule). Another system replaces it only if it also passes that rule, and the 95% interval of its
  macro-F1 gain over the default, from a paired bootstrap that resamples val matches, excludes zero. Test is not used. No new models after this.
- **Shot structure** (lengths and views of the first five shots, time to the next ball; boosted trees), run just after the rule above: AUC 0.69 and average
  precision 0.20 on other training matches (chance 0.10), AUC 0.76 and 0.10 on val (chance 0.02). Better than sound, far below the video models. Not used.
- **18:37, choice made.** With all seeds in, two systems beside the default pass the 16:05 rule. The three main models with `r7` as the second look reach val
  macro-F1 0.837 (leg-bye F1 0.52, 6 found and 3 false alarms) against 0.820 for the default, but the 95% interval of the gain is 0.000 to 0.039. It does not
  exclude zero, so the default ships (`scripts/final_choice.py`). `r7` is the best lead for further work.
- **18:38, test scored once with the shipped system:** macro-F1 0.741, accuracy 0.892 (before: 0.743, 0.884). Leg bye still 1 of 8. So the val gain of 0.03 did not carry over.

**13 Dec, 18:45: more time (system stop moved to 22:30), more matches.** The last choice hung on 14 leg byes in 5 val matches, which is too few. Before any new score:
- 21 full Caribbean Premier League matches (2019 to 2026, official channel, `cpl_*`) become a **second validation set** (`val2`). No CPL match is in train, val or test.
  Labels come from Cricsheet, not checked by a person. 11 more West Indies matches (`r6_*`, 10 of them ODIs) go to training.
- Candidates: the shipped system, the same with `r7` or `r3x` as second look, and one new round `r9` (the `r7` recipe, started from the `r7` models, with the `r6_*` leg byes added).
- **Rule:** compare on val + val2 together. A candidate replaces the shipped system only if its macro-F1 is higher with a 95% interval above zero (paired bootstrap over
  matches), and no class loses more than 0.02. The threshold of the second look is chosen leaving one match out. If several pass, the highest wins.
- The test set has now been scored with this family of models. It plays no part in the choice, and if the system changes both test scores are reported.
- Umpire image crops (DINOv2 features of person crops at the marked knee taps, logistic regression): average precision 0.63 to 0.67 at telling taps from other crops in unseen
  training matches, but only 0.08 to 0.14 per ball on val. Not used: too many other poses look like a tap.
- **Written commentary, side experiment** (`scripts/experiments/commentary_text.py`): 38,133 balls of 155 T20 and one-day matches from a public commentary collection,
  TF-IDF + logistic regression, five folds by match. Macro-F1 0.78, leg-bye F1 0.44 (precision 0.71, recall 0.32). With the words that name an outcome removed: 0.72 and 0.31.
  Only 26% of leg-bye texts say "leg bye". We have no video of these matches, so it cannot be combined with the video models or compared with their scores. Not used.
- Added 19:25, before any score on the CPL matches: one more candidate, the second look by the mean of the `r2x` and `r7` models (six models). It had the best val score
  among simple pairs, and more leg byes are needed to tell whether that was luck. Focal loss was also suggested; not run, because class-balanced sampling already
  addresses the same imbalance and there is no time for three more seeds.
- 19:47, still before any score on the CPL matches: round `r9` is dropped. Ten of its eleven new matches are one-day games whose videos were still downloading, so they could
  not be labelled and trained on before the stop. One CPL video failed to download as well: 20 matches are left for `val2`.
- **Separate leg-bye test with the shipped system, 20:00:** 16 of 55 leg byes found (29%, 95% interval 19 to 42%), no false alarm on 55 singles. The version before the
  seeds were averaged found 17 of 55. Not used for any choice.
- **Two last candidates, added 20:15.** No model had been run on the CPL matches yet. Both are second looks and follow the same rule.
  - `r10`: the `r7` setup (same starting models, same clips with hard negatives) with focal loss (gamma 2, no label smoothing). This replaces the note of 19:25 that focal loss would not be run.
  - `r11`: `r7` trained on with 2 frames of the bowler's-end shot and 14 of what follows, up to 14 s after the start (before: 6 and 10, up to 12 s). A knee tap lasts about a second
    and the models saw about one frame per second, so they can miss it.
- The version before this was tagged `submission-v1`, so there is always one that can be handed in.
- **20:40, still before any score on the CPL matches: `r11` replaced by shifted clips.** In the separate leg-bye test the umpire visibly signals in 29 of the 55 leg byes, and the shipped
  system finds 11 of those; its scores are near 0.9 or near 0.01, rarely between. One clip has a frame every 0.8 s or so after the ball, so a knee tap can fall between two frames. New candidates
  `r7@4`, `r10@4` and `r7+r10@4` run the same models on four clips whose frames are shifted by a quarter of the spacing, and take the highest probability. No training is needed, and it
  replaces the idea of `r11`, which would not have finished in time. The idea came from the separate leg-bye test, so that test is no longer blind for these candidates; the choice uses val and CPL only.
- **21:21, final choice on val + CPL** (4,580 balls, 23 matches, 71 leg byes; `eval/final_choice.json`). Two candidates pass the rule: `r7@4` (macro-F1 0.7133, gain 0.018, 95% interval
  0.002 to 0.038) and `r7+r10@4` (0.7130, 0.005 to 0.033). The higher one ships: **`r7@4`**, threshold 0.5. Focal loss alone (`r10`) found 17 of 71 leg byes against 10 for the old
  version, but with 34 false alarms against 12, and its interval includes zero.
- **21:25, test scored with the new system.** The first run covered only 328 of the 407 balls: the script that cuts the shifted clips skipped balls whose label was added later by the
  person who checked them. The 79 clips were added and the same system was scored again on all 406: **macro-F1 0.775, accuracy 0.887** (old version: 0.741, 0.892). Leg bye: 3 of 8 found
  with 6 false alarms (old: 1 of 8 with 2).
- **21:46, separate leg-bye test with the new system:** 25 of 55 leg byes found (45%, before 16), still no false alarm on the 55 singles. The idea of shifted clips came from this test, so this number is flattering.
- **21:48, why are the others missed?** Picture strips of about 30 of the missed validation leg byes, up to 26 s after the ball: the umpire's signal can be seen in about 6. In the rest the broadcast
  shows players or the crowd. One signal starts where the 12 s clip ends. The strongest false alarms were checked too: they are real singles (the batter's own score goes up), so the labels are not to blame.
- **21:55, last round, rule written before any of its scores.** Round `r12`: the `r7` models trained on for 5 epochs with the leg byes of half of the CPL matches added (about 28 more, with other balls of the
  same matches, among them the normals `r7` finds most like a leg bye). Two halves, split by match; each half is scored only by models that never saw it. Also allowed: the second look may correct a *four*
  as well as a *normal*, with the same threshold. Both are compared with the shipped system on the same 4,580 balls under the same rule (95% interval of the gain above zero, no class loses more than 0.02).
  Whatever is not ready and passed by 23:00 does not ship.
- **21:56, late clip, rule written before its scores.** For signals shown after the 12 s clip ends: the same `r7` models also see two clips whose follow-up frames run from 10 to 18 s (never past the next ball; balls
  with less than 13 s get none). The score is the highest of the shipped four clips and these two. Same 4,580 balls, same rule, same 23:00 limit.
- **21:58, full candidate list of the last round, before any score:** `r7@4` on *normal* and *four*; `r12@4`; mean of `r7@4` and `r12@4`; `r7@4` with the late clips; the last three each on *normal* only and on
  *normal* and *four*. `r12` scores for a CPL match come only from the models that did not train on it; for the five first validation matches, which neither half trained on, they are the mean of both halves.
  These are more tries on validation matches that were already used for earlier choices, so a gain here will look a little larger than it is.
- **22:02, still before any score:** `r12` gets a third seed if it finishes in time, because the shipped models are three-seed means. The scorer runs once with all seeds that are complete at 22:52; two-seed numbers are
  not used to decide.
- **22:12, main decision, rule written before its scores.** So far the later models only re-check *normal* balls. They know all five classes, so they can also vote in the main decision. Candidates: mean of the round-1 models
  with (a) `r7`, (b) `r3x` and `r7`, (c) `r7` and `r10`, (d) `r12` when it is done, (e) `r7` and `r12`; `r7`, `r10` and `r12` as the mean of their four shifted clips. Each group of three seeds has the same weight. Then umpire signal^0.5
  and the shipped second look, as now. Each also with a factor on *normal* (0.35 to 2), chosen leave-one-match-out. Reference: the shipped system. Same rule (interval of the gain above zero, no class loses more
  than 0.02), highest macro-F1 wins, same 23:00 limit. The test set is scored once, only for the winner.
- **22:13, result:** 4,580 balls, 23 matches, shipped system 0.713. Every blend passes: `r7` 0.739, `r3x`+`r7` 0.745, `r7`+`r10` 0.747; with a tuned factor on *normal* 0.743, **0.748** (interval of the gain 0.020 to 0.049) and
  0.744. All classes rise, wrong fours and sixes most. Chosen: round-1 models + `r3x` + `r7`, *normal* x2. `r12` is out of this choice, decided before any of its scores: its weights could not be packed, uploaded and tested by 23:00.
- **22:13, test score of the new system** (nine video models in the main decision, weights v3): 406 balls, macro-F1 0.790 (was 0.775), accuracy 0.899 (0.887), ECE 0.041, 3-class 0.764. Wide 0.857, four 0.888, six 0.929,
  leg bye unchanged at 0.353 (3 of 8, 6 false alarms). Third and last complete system scored on test.
- **22:24, results of the last leg-bye round.** `r12` with two seeds (the third was stopped to free the GPUs): second look by `r12` 0.701, 16 found of 59 calls; mean with `r7` 0.716, interval touches zero; second look on *four* as well
  0.720, 19 found of 42 calls, interval from 0.000. None passes. In the main decision `r7` + `r12` gives 0.753 against 0.748 shipped: nearly the same, and out of the choice since 22:13. The late clips were not finished: the job was stopped for the final renders.
- **22:36, separate leg-bye test with nine voting models:** 29 of 55 found (53%, before 25), no false alarm on the 55 singles. Without the second look the nine models find 5.
- **23:16, the final renders against the scores:** the full pipeline makes the same call on 403 of 406 test balls. Three borderline leg-bye calls in `wi_pak_t20i_2025` differ (look score 0.51 to 0.55 from saved clips, 0.24 to 0.49 in the
  pipeline). From the pipeline's output: macro-F1 0.777, accuracy 0.902. Both numbers are in the report. The run time now includes the outcome step, taken from the logs.
