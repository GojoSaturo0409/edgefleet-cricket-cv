# Failure cases

The ten most confident wrong outcomes on person-checked test deliveries. Each image shows four moments of the window. The scores are unchanged: cases 2 and 4 are problems with the data, and they still count as errors.

| image | match | truth | predicted | confidence | why |
|---|---|---|---|---|---|
| [01_leg_bye_as_normal.jpg](01_leg_bye_as_normal.jpg) | wi_pak_t20i_2025 at 11388 s | leg_bye | normal | 0.99 | The batter misses near his pads and the ball runs away. In the frames shown there is no umpire signal, so it looks like an ordinary single or dot ball. |
| [02_boundary_four_as_normal.jpg](02_boundary_four_as_normal.jpg) | bbl15_heat_scorchers at 543 s | boundary_four | normal | 0.99 | Edited highlights: the ball is near the rope for a moment, then the video cuts to later balls (the score goes from 242 to 249 inside one window). |
| [03_boundary_four_as_normal.jpg](03_boundary_four_as_normal.jpg) | engw_nzw_t20i at 6584 s | boundary_four | normal | 0.99 | A fielder dives at the rope and the fielders then walk along it. It looks like a saved boundary; only the score (41 to 45) shows it was four. |
| [04_boundary_four_as_normal.jpg](04_boundary_four_as_normal.jpg) | wi_pak_t20i_2025 at 11334 s | boundary_four | normal | 0.98 | Not a new delivery: a replay of the previous ball's four, filmed from the opposite end, that passed as a live shot. |
| [05_boundary_four_as_normal.jpg](05_boundary_four_as_normal.jpg) | bbl15_heat_scorchers at 242 s | boundary_four | normal | 0.98 | One long aerial shot. The ball is hardly visible and the frames shown never reach the moment it crosses the rope. |
| [06_leg_bye_as_normal.jpg](06_leg_bye_as_normal.jpg) | wi_pak_t20i_2025 at 9669 s | leg_bye | normal | 0.98 | The contact happens at the far end, a few pixels wide. No umpire signal in the frames shown. |
| [07_leg_bye_as_normal.jpg](07_leg_bye_as_normal.jpg) | engw_nzw_t20i at 7648 s | leg_bye | normal | 0.97 | The batters run one, as they would for a normal single. The umpire walks across without a signal in the frames shown. |
| [08_leg_bye_as_normal.jpg](08_leg_bye_as_normal.jpg) | wi_pak_t20i_2025 at 3974 s | leg_bye | normal | 0.96 | Same as above: a quick single with no signal in the frames shown. |
| [09_boundary_four_as_normal.jpg](09_boundary_four_as_normal.jpg) | engw_nzw_t20i at 5832 s | boundary_four | normal | 0.96 | A fielder dives and misses, then the video cuts to close-ups. The ball is never shown at the rope. |
| [10_wide_as_normal.jpg](10_wide_as_normal.jpg) | wi_pak_t20i_2025 at 3196 s | wide | normal | 0.96 | The video cuts to close-ups of the batters straight after the ball. No umpire signal in the frames shown. |
