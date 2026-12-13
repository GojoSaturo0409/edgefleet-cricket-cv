# Failure cases

| image | match | truth | predicted | confidence | why |
|---|---|---|---|---|---|
| [01_leg_bye_as_normal.jpg](01_leg_bye_as_normal.jpg) | nz_sl_t20i3_2023 at 9193 s | leg_bye | normal | 0.99 | The batters run two while neither batter's score changes. The umpire raises his knee only in a distant wide shot, where he is a few pixels tall. |
| [02_boundary_four_as_normal.jpg](02_boundary_four_as_normal.jpg) | wi_pak_t20i_2025 at 11334 s | boundary_four | normal | 0.99 | Not a new delivery: a replay of the previous ball's four, filmed from the opposite end, that passed as a live shot. |
| [03_leg_bye_as_normal.jpg](03_leg_bye_as_normal.jpg) | engw_nzw_t20i at 7648 s | leg_bye | normal | 0.99 | The batters run one, as they would for a normal single. The umpire walks across without a signal in the frames shown. |
| [04_wide_as_normal.jpg](04_wide_as_normal.jpg) | nz_sl_t20i3_2023 at 12930 s | wide | normal | 0.99 | A wicket attempt on the same ball: the stumps are broken and the umpire asks for a review. No wide signal in the frames shown; only the score (179 to 180) shows the extra run. |
| [05_leg_bye_as_normal.jpg](05_leg_bye_as_normal.jpg) | wi_pak_t20i_2025 at 9669 s | leg_bye | normal | 0.99 | The contact happens at the far end, a few pixels wide. No umpire signal in the frames shown. |
| [06_leg_bye_as_normal.jpg](06_leg_bye_as_normal.jpg) | nz_sl_t20i3_2023 at 11688 s | leg_bye | normal | 0.99 | The ball hits the batter on the helmet and the batters run one: the team score goes from 158 to 159 and his own stays on 4. The umpire gives no signal in the frames shown. |
| [07_boundary_four_as_normal.jpg](07_boundary_four_as_normal.jpg) | bbl15_heat_scorchers at 543 s | boundary_four | normal | 0.99 | Edited highlights: the ball is near the rope for a moment, then the video cuts to later balls (the score goes from 242 to 249 inside one window). |
| [08_boundary_six_as_normal.jpg](08_boundary_six_as_normal.jpg) | nz_sl_t20i3_2023 at 4179 s | boundary_six | normal | 0.99 | The ball is not visible at the rope. A fielder throws something back from the edge, no umpire signal is shown, and the score has not changed yet in these frames. |
| [09_wide_as_normal.jpg](09_wide_as_normal.jpg) | wi_pak_t20i_2025 at 3196 s | wide | normal | 0.99 | The video cuts to close-ups of the batters straight after the ball. No umpire signal in the frames shown. |
| [10_boundary_four_as_normal.jpg](10_boundary_four_as_normal.jpg) | engw_nzw_t20i at 6584 s | boundary_four | normal | 0.98 | A fielder dives at the rope and the fielders then walk along it. It looks like a saved boundary; only the score (41 to 45) shows it was four. |
