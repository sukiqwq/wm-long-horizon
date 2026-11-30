# Protocol A on valid (main-line clean probe applied unchanged), position error px, scene mean [scene-bootstrap 95 % CI]

| condition | frozen | joint_s0 | joint_s1 | e2pred_rand_s0 | e2pred_rand_s1 | frozen_probe_run | e2pred_s0_probe_run | e2pred_s1_probe_run |
|---|---|---|---|---|---|---|---|---|
| clean | 3.15 [2.96, 3.34] | 3.97 [3.76, 4.20] | 3.81 [3.61, 4.04] | 5.11 [4.81, 5.41] | 5.04 [4.73, 5.34] | 3.15 [2.96, 3.34] | 5.31 [5.02, 5.59] | 5.20 [4.91, 5.48] |
| static_t | 13.19 [12.39, 14.05] | 13.77 [12.93, 14.59] | 13.82 [13.01, 14.63] | 14.06 [13.09, 15.10] | 13.93 [12.97, 14.96] | 13.19 [12.39, 14.05] | 14.28 [13.32, 15.30] | 14.12 [13.14, 15.16] |
| moving_t | 13.44 [12.52, 14.41] | 13.92 [12.99, 14.88] | 14.05 [13.12, 15.03] | 14.19 [13.20, 15.21] | 14.16 [13.17, 15.19] | 13.44 [12.52, 14.41] | 14.41 [13.45, 15.42] | 14.34 [13.35, 15.37] |
| clutter | 44.67 [41.04, 48.31] | 47.94 [44.23, 51.71] | 47.70 [44.00, 51.41] | 41.32 [37.98, 44.58] | 41.86 [38.43, 45.25] | 44.67 [41.04, 48.31] | 41.42 [38.17, 44.62] | 41.80 [38.48, 45.09] |
| texture | 6.72 [6.26, 7.20] | 7.61 [7.03, 8.23] | 7.83 [7.25, 8.45] | 8.53 [7.98, 9.09] | 8.15 [7.58, 8.75] | 6.72 [6.26, 7.20] | 8.82 [8.24, 9.43] | 8.55 [7.95, 9.18] |
| blur | 8.06 [7.54, 8.68] | 7.86 [7.37, 8.42] | 8.24 [7.73, 8.82] | 8.77 [8.25, 9.42] | 8.55 [8.05, 9.21] | 8.06 [7.54, 8.68] | 8.90 [8.39, 9.52] | 8.77 [8.27, 9.40] |
| composed | 27.29 [25.88, 28.75] | 26.64 [25.18, 28.12] | 27.38 [25.95, 28.82] | 27.42 [25.69, 29.21] | 27.51 [25.71, 29.38] | 27.29 [25.88, 28.75] | 27.10 [25.45, 28.82] | 27.60 [25.88, 29.39] |

Deltas (scene mean, px): joint − frozen, joint − e2pred (visual_bench_random weights, same seed), per seed

| condition | joint_s0 − frozen | joint_s1 − frozen | joint_s0 − e2pred_rand_s0 | joint_s1 − e2pred_rand_s1 |
|---|---|---|---|---|
| clean | +0.82 | +0.66 | -1.14 | -1.22 |
| static_t | +0.57 | +0.63 | -0.29 | -0.11 |
| moving_t | +0.48 | +0.61 | -0.26 | -0.11 |
| clutter | +3.27 | +3.03 | +6.62 | +5.84 |
| texture | +0.89 | +1.11 | -0.92 | -0.33 |
| blur | -0.20 | +0.19 | -0.91 | -0.31 |
| composed | -0.65 | +0.09 | -0.78 | -0.13 |

frozen (this run) vs frozen (probe experiment) checks the pipeline: clean 3.151 vs 3.151; static_t 13.193 vs 13.193; moving_t 13.444 vs 13.444; clutter 44.668 vs 44.668; texture 6.720 vs 6.720; blur 8.059 vs 8.059; composed 27.295 vs 27.295
frames identical to the probe experiment: {'clean': True, 'static_t': True, 'moving_t': True, 'clutter': True, 'texture': True, 'blur': True, 'composed': True}
