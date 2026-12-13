# Failure cases

| image | match | truth | predicted | confidence | why |
|---|---|---|---|---|---|
| [01_leg_bye_as_normal.jpg](01_leg_bye_as_normal.jpg) | nz_sl_t20i3_2023 at 9193 s | leg_bye | normal | 0.99 | The batters run two while neither batter's score changes. The umpire raises his knee only in a distant wide shot, where he is a few pixels tall. |
| [02_leg_bye_as_normal.jpg](02_leg_bye_as_normal.jpg) | engw_nzw_t20i at 7648 s | leg_bye | normal | 0.99 | The batters run one, as they would for a normal single. The umpire walks across without a signal in the frames shown. |
| [03_boundary_four_as_normal.jpg](03_boundary_four_as_normal.jpg) | wi_pak_t20i_2025 at 11334 s | boundary_four | normal | 0.99 | Not a new delivery: a replay of the previous ball's four, filmed from the opposite end, that passed as a live shot. |
| [04_leg_bye_as_normal.jpg](04_leg_bye_as_normal.jpg) | wi_pak_t20i_2025 at 11388 s | leg_bye | normal | 0.99 | The batter misses near his pads and the ball runs away. In the frames shown there is no umpire signal, so it looks like an ordinary single or dot ball. |
| [05_boundary_six_as_boundary_four.jpg](05_boundary_six_as_boundary_four.jpg) | nz_sl_t20i3_2023 at 1489 s | boundary_six | boundary_four | 0.99 | Probably a wrong test label, not a wrong prediction: the batter goes from 11 to 15 and the count of fours from 5 to 6. We left the label as it is, because correcting only the balls the model disagrees with would raise the score unfairly. |
| [06_leg_bye_as_normal.jpg](06_leg_bye_as_normal.jpg) | wi_pak_t20i_2025 at 3974 s | leg_bye | normal | 0.99 | A quick single with no signal in the frames shown. |
| [07_boundary_four_as_normal.jpg](07_boundary_four_as_normal.jpg) | engw_nzw_t20i at 6584 s | boundary_four | normal | 0.99 | A fielder dives at the rope and the fielders then walk along it. It looks like a saved boundary; only the score (41 to 45) shows it was four. |
| [08_wide_as_normal.jpg](08_wide_as_normal.jpg) | nz_sl_t20i3_2023 at 12930 s | wide | normal | 0.99 | A wicket attempt on the same ball: the stumps are broken and the umpire asks for a review. No wide signal in the frames shown; only the score (179 to 180) shows the extra run. |
| [09_leg_bye_as_normal.jpg](09_leg_bye_as_normal.jpg) | wi_pak_t20i_2025 at 9669 s | leg_bye | normal | 0.99 | The contact happens at the far end, a few pixels wide. No umpire signal in the frames shown. |
| [10_boundary_six_as_normal.jpg](10_boundary_six_as_normal.jpg) | nz_sl_t20i3_2023 at 4179 s | boundary_six | normal | 0.98 | The ball is not visible at the rope. A fielder throws something back from the edge, no umpire signal is shown, and the score has not changed yet in these frames. |
