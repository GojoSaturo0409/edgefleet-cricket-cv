# Results on the test matches

**Delivery outcome** (C1+C2 video x pose^0.1, 406 deliveries, labels: person-checked, model suggestions shown)

- 5 classes: macro-F1 0.743, accuracy 0.884, ECE 0.046
- 3 classes + normal: macro-F1 0.717, accuracy 0.897

| class | precision | recall | F1 | deliveries |
|---|---|---|---|---|
| normal | 0.856 | 0.982 | 0.915 | 218 |
| wide | 1.000 | 0.743 | 0.852 | 35 |
| leg_bye | 0.500 | 0.125 | 0.200 | 8 |
| boundary_four | 0.891 | 0.812 | 0.850 | 101 |
| boundary_six | 1.000 | 0.818 | 0.900 | 44 |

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

**Delivery detection**: recall 0.667, precision 0.822 on 132 person-marked deliveries; 0.883 of 523 reviewed windows were real deliveries

**Role detector** (300 person-reviewed images, model pre-corrected): mAP@50 0.842, mAP@50-95 0.761

**Tracking, coco detector**: MOTA 0.790, MOTP_iou 0.877, IDSW 19, FP 93, FN 92, TP 880, GT 972, IDF1 0.688, IDP 0.688, IDR 0.688, IDTP 669
**Tracking, finetuned detector**: MOTA 0.680, MOTP_iou 0.854, IDSW 30, FP 198, FN 83, TP 889, GT 972, IDF1 0.641, IDP 0.607, IDR 0.679, IDTP 660

**Speed (RTX 2080 Ti)**: bbl15_heat_scorchers 0.88x real time, eng_pak_t20i 1.28x real time, engw_nzw_t20i 1.03x real time, nz_sl_t20i3_2023 0.7x real time, wi_pak_t20i_2025 1.36x real time

**Pending:** role ablation
