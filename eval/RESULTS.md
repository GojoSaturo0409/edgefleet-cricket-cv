# Results on the test matches

**Delivery outcome** (mean of 9 models (main + r3x + r7@4) x umpire signal^0.5 + leg-bye stage (r7@4), 406 deliveries, labels: person-checked, model suggestions shown)

- 5 classes: macro-F1 0.790, accuracy 0.899, ECE 0.041
- 3 classes + normal: macro-F1 0.764, accuracy 0.906
- output of the full pipeline on the six videos: same call on 403 of these 406, macro-F1 0.777, accuracy 0.902, leg byes 2 of 8 with 4 false alarms (`pipeline_agreement.json`)

| class | precision | recall | F1 | deliveries |
|---|---|---|---|---|
| normal | 0.877 | 0.977 | 0.924 | 218 |
| wide | 0.964 | 0.771 | 0.857 | 35 |
| leg_bye | 0.333 | 0.375 | 0.353 | 8 |
| boundary_four | 0.965 | 0.822 | 0.888 | 101 |
| boundary_six | 0.975 | 0.886 | 0.929 | 44 |

**Outcome ablation**

| variant | seeds | macro_f1_5 | macro_f1_3 | accuracy | ece | n_test |
|---|---|---|---|---|---|---|
| C1 video | 3 | 0.714 ± 0.018 | 0.684 ± 0.020 | 0.883 | 0.040 | 406 |
| C2 pose rules | 3 | 0.268 ± 0.000 | 0.322 ± 0.000 | 0.490 | 0.314 | 406 |
| C2 pose learned | 3 | 0.441 ± 0.007 | 0.486 ± 0.012 | 0.634 | 0.104 | 406 |
| C1 video, score bug NOT masked | 1 | 0.695 ± 0.000 | 0.667 ± 0.000 | 0.877 | 0.062 | 406 |
| C1+C2 video x pose^0.1 | 3 | 0.716 ± 0.020 | 0.686 ± 0.022 | 0.884 | 0.047 | 406 |
| C1+C2 video x pose^0.25 | 3 | 0.713 ± 0.022 | 0.683 ± 0.024 | 0.883 | 0.047 | 406 |
| C1+C2 video x pose^0.5 | 3 | 0.710 ± 0.028 | 0.680 ± 0.028 | 0.882 | 0.057 | 406 |
| C1+C2 logistic regression | 3 | 0.675 ± 0.004 | 0.661 ± 0.004 | 0.865 | 0.067 | 406 |
| final: chosen fusion + leg-bye stage | 3 | 0.744 ± 0.001 | 0.722 ± 0.004 | 0.886 | 0.046 | 406 |
| averaged models x umpire signal | 1 | 0.705 | 0.669 | 0.892 | 0.047 | 406 |
| earlier version: averaged models + leg-bye stage (r2x) | 1 | 0.741 | 0.715 | 0.892 | 0.041 | 406 |
| second version: averaged models + leg-bye stage (r7 on four shifted clips) | 1 | 0.775 | 0.756 | 0.887 | 0.039 | 406 |
| nine averaged models x umpire signal | 1 | 0.720 | 0.677 | 0.904 | 0.046 | 406 |
| shipped: nine averaged models + leg-bye stage | 1 | 0.790 | 0.764 | 0.899 | 0.041 | 406 |

**Role ablation**

| detector | mode | f1_striker | f1_non_striker | f1_umpire | f1_wicketkeeper | f1_other | macro_f1_roles | macro_f1_all | frames |
|---|---|---|---|---|---|---|---|---|---|
| coco | det | 0.2875 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0719 | 0.0575 | 300 |
| coco | geo | 0.4387 | 0.6044 | 0.3467 | 0.3789 | 0.4495 | 0.4422 | 0.4436 | 300 |
| coco | geo_temp | 0.4068 | 0.6306 | 0.3517 | 0.3182 | 0.4617 | 0.4268 | 0.4338 | 300 |
| coco | vote | 0.1513 | 0.1827 | 0.0731 | 0.1645 | 0.3226 | 0.1429 | 0.1788 | 300 |
| finetuned | det | 0.8718 | 0.8824 | 0.7955 | 0.8125 | 0.7147 | 0.8405 | 0.8154 | 300 |
| finetuned | geo | 0.7135 | 0.8415 | 0.6713 | 0.602 | 0.6622 | 0.7071 | 0.6981 | 300 |
| finetuned | geo_temp | 0.83 | 0.8395 | 0.72 | 0.6971 | 0.6812 | 0.7716 | 0.7536 | 300 |
| finetuned | vote | 0.8771 | 0.8757 | 0.8073 | 0.8595 | 0.7246 | 0.8549 | 0.8289 | 300 |

**Delivery detection**: recall 0.819, precision 0.816 on 254 person-marked deliveries; 0.883 of 523 reviewed windows were real deliveries

**Role detector** (300 person-reviewed images, model pre-corrected): mAP@50 0.842, mAP@50-95 0.761

**Tracking, coco detector**: MOTA 0.790, MOTP_iou 0.877, IDSW 19, FP 93, FN 92, TP 880, GT 972, IDF1 0.688, IDP 0.688, IDR 0.688, IDTP 669
**Tracking, finetuned detector**: MOTA 0.680, MOTP_iou 0.854, IDSW 30, FP 198, FN 83, TP 889, GT 972, IDF1 0.641, IDP 0.607, IDR 0.679, IDTP 660

**Speed (RTX 2080 Ti)**: bbl15_heat_scorchers 0.42x real time, eng_pak_t20i 1.53x real time, engw_nzw_t20i 1.32x real time, mlc26_wf_miny 0.82x real time, nz_sl_t20i3_2023 0.93x real time, wi_pak_t20i_2025 1.58x real time
