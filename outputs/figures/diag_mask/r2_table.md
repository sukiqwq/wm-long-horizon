# Mask-geometry diagnostic: held-out R² of the probe position error (ridge, 5-fold GroupKFold by scene)

eval: `outputs/pusht/e0_dino/t0_onestep/0_full33k/eval/scenes_h20_slide10_h5_avg5`; windows with horizon 5: 2538 of 2970, used (masks found) 2537, scenes 108; contact rate at the last context frame 0.52. Alpha chosen per outer fold by inner 4-fold GroupKFold grid search (1e-2 … 1e5). R² = pooled out-of-fold; in brackets: per-fold mean ± sd.

| target (px; mean ± sd) | A (DINO 384-d) | B (mask 14-d) | C = A + B | random (384-d) | C − A |
|---|---|---|---|---|---|
| step1_pos (3.0 ± 1.4) | +0.122 [+0.117 ± 0.037] | +0.116 [+0.114 ± 0.047] | +0.140 [+0.136 ± 0.037] | -0.001 [-0.003 ± 0.003] | +0.018 |
| step5_pos (5.2 ± 3.5) | +0.061 [+0.052 ± 0.033] | +0.056 [+0.048 ± 0.047] | +0.069 [+0.060 ± 0.036] | -0.003 [-0.009 ± 0.007] | +0.008 |
| step1_block (2.5 ± 1.6) | +0.063 [+0.063 ± 0.021] | +0.071 [+0.071 ± 0.027] | +0.080 [+0.079 ± 0.027] | -0.001 [-0.002 ± 0.002] | +0.017 |
| step5_block (4.9 ± 5.9) | +0.029 [+0.023 ± 0.019] | +0.056 [+0.052 ± 0.049] | +0.043 [+0.038 ± 0.025] | -0.002 [-0.010 ± 0.007] | +0.014 |
| step1_agent (3.4 ± 2.1) | +0.078 [+0.070 ± 0.041] | +0.068 [+0.064 ± 0.049] | +0.087 [+0.080 ± 0.041] | -0.001 [-0.004 ± 0.004] | +0.009 |
| step5_agent (5.5 ± 3.2) | +0.052 [+0.048 ± 0.019] | +0.004 [+0.001 ± 0.005] | +0.049 [+0.045 ± 0.018] | -0.003 [-0.007 ± 0.004] | -0.003 |

Supplementary (oracle features from the 5 target frames; not available to the predictor): B+ = B + [future contact fraction, T displacement to t+5, T rotation to t+5]; log1p = same fits on log1p(error).

| target | B+ | C+ = A + B+ | C+ − A | A [log1p] | B [log1p] | C [log1p] |
|---|---|---|---|---|---|---|
| step1_pos | +0.118 | +0.144 | +0.021 | +0.124 | +0.114 | +0.142 |
| step5_pos | +0.080 | +0.079 | +0.018 | +0.086 | +0.064 | +0.094 |
| step1_block | +0.070 | +0.079 | +0.017 | +0.065 | +0.068 | +0.076 |
| step5_block | +0.083 | +0.058 | +0.028 | +0.068 | +0.077 | +0.082 |
| step1_agent | +0.068 | +0.091 | +0.013 | +0.065 | +0.065 | +0.077 |
| step5_agent | +0.004 | +0.049 | -0.003 | +0.040 | +0.005 | +0.040 |

Targets: step1_pos / step5_pos = `state_pos` of curves.npz (mean of agent and block Euclidean error, world px); _block / _agent = the two components, re-derived from the same probe on CPU.
