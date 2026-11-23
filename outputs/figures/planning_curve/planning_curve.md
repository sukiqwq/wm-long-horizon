# Planning success of the last five E0+T0 checkpoints and avg5 (50 goals, final = cumulative after MPC iteration 2, Wilson 95 % CI)

| arm | step | iter 0 / 1 / 2 | successes | final [95 % CI] | h10 probe position error px (scene mean [95 % CI]) |
|---|---|---|---|---|---|
| I E0+T0 step49420 | 49420 | 0.56 / 0.64 / 0.66 | 33/50 | 0.66 [0.52, 0.78] | 28.7 [25.1, 33.1] |
| G E0+T0 step52720 | 52720 | 0.38 / 0.42 / 0.46 | 23/50 | 0.46 [0.33, 0.60] | 38.7 [33.4, 44.3] |
| J E0+T0 step56020 | 56020 | 0.84 / 0.92 / 0.92 | 46/50 | 0.92 [0.81, 0.97] | 19.8 [16.1, 23.9] |
| K E0+T0 step59320 | 59320 | 0.70 / 0.88 / 0.88 | 44/50 | 0.88 [0.76, 0.94] | 26.4 [22.7, 30.4] |
| E E0+T0 step61929 | 61929 | 0.88 / 0.90 / 0.90 | 45/50 | 0.90 [0.79, 0.96] | 19.0 [15.5, 23.7] |
| A E0+T0 avg5 | avg5 | 0.90 / 0.90 / 0.92 | 46/50 | 0.92 [0.81, 0.97] | 12.9 [9.7, 16.8] |

Spearman rho (h10 probe error vs final success, 6 points incl. avg5) = -0.899 (p = 0.015); five single checkpoints only: rho = -0.900 (p = 0.037).
Figures: fig_success_vs_step.png, fig_success_vs_h10.png. h10 values: E0 column of steps_tables.md; avg5 from tables_2x2.md.
