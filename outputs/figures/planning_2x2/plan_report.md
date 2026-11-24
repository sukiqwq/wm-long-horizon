Planning report (7e3369c); targets field-level identical across arms: True

| arm | iter 0 | iter 1 | iter 2 | final (Wilson 95% CI) | successes | wall-clock | GPU | peak MiB | rc | dir |
|---|---|---|---|---|---|---|---|---|---|---|
| E E0+T0 step61929 | 0.88 | 0.90 | 0.90 | 0.90 [0.79, 0.96] | 45/50 | 6.85 h | 1 | 45444 | 0 | 20261121_072442_pusht_e0_dino_t0_onestep_0_full33k_gHcfg |
| F E0+T3 step61929 | 0.74 | 0.78 | 0.78 | 0.78 [0.65, 0.87] | 39/50 | 6.83 h | 0 | 45444 | 0 | 20261121_063526_pusht_e0_dino_t3_perturb_0_full1ep_gHcfg |
| G E0+T0 step52720 | 0.38 | 0.42 | 0.46 | 0.46 [0.33, 0.60] | 23/50 | 7.02 h | 0 | 45444 | 0 | 20261121_170045_pusht_e0_dino_t0_onestep_0_full33k_gHcfg |
| H E0+T3 step59320 | 0.82 | 0.92 | 0.92 | 0.92 [0.81, 0.97] | 46/50 | 7.02 h | 1 | 45444 | 0 | 20261121_170045_pusht_e0_dino_t3_perturb_0_full1ep_gHcfg |
| A E0+T0 avg5 | 0.90 | 0.90 | 0.92 | 0.92 [0.81, 0.97] | 46/50 | 6.82 h | 4 | 45444 | 0 | 20261120_173616_pusht_e0_dino_t0_onestep_0_full33k_gHcfg |
| B E0+T3 avg5 | 0.90 | 0.92 | 0.94 | 0.94 [0.84, 0.98] | 47/50 | 6.85 h | 0 | 45444 | 0 | 20261120_173616_pusht_e0_dino_t3_perturb_0_full1ep_gHcfg |
| C E2+T3 step61929 | 0.90 | 0.92 | 0.92 | 0.92 [0.81, 0.97] | 46/50 | 6.99 h | 6 | 46310 | 0 | 20261121_002528_pusht_e2_dino_ctrl_t3_perturb_0_full1ep_gHcfg |
| D authors latest | 0.90 | 0.92 | 0.92 | 0.92 [0.81, 0.97] | 46/50 | 6.13 h | 4 | 45444 | 0 | 20261121_002726_pusht_gHcfg |
| K E0+T0 step59320 | 0.70 | 0.88 | 0.88 | 0.88 [0.76, 0.94] | 44/50 | 9.02 h | 4 | 46712 | None | 20261123_050451_pusht_e0_dino_t0_onestep_0_full33k_gHcfg |
| I E0+T0 step49420 | 0.56 | 0.64 | 0.66 | 0.66 [0.52, 0.78] | 33/50 | 9.31 h | 0 | 45444 | None | 20261123_planI_pusht_e0_dino_t0_onestep_0_full33k_step49420_gHcfg |
| J E0+T0 step56020 | 0.84 | 0.92 | 0.92 | 0.92 [0.81, 0.97] | 46/50 | 6.85 h | 6 | 45444 | 0 | 20261123_planJ_pusht_e0_dino_t0_onestep_0_full33k_step56020_gHcfg |
| L E0+T0 avgW1 | 0.92 | 0.94 | 0.94 | 0.94 [0.84, 0.98] | 47/50 | 6.89 h | 7 | 45444 | 0 | 20261123_planL_pusht_e0_dino_t0_onestep_0_full33k_avgW1_gHcfg |

2×2 grid (cumulative success rate after MPC iteration 0 / iteration 2, Wilson 95% CI, 50 goals):

| | T0 | T3 |
|---|---|---|
| single step61929 | iter 0: 0.88 [0.76, 0.94] / iter 2: 0.90 [0.79, 0.96] | iter 0: 0.74 [0.60, 0.84] / iter 2: 0.78 [0.65, 0.87] |
| single other ckpt (G 52720 / H 59320) | iter 0: 0.38 [0.26, 0.52] / iter 2: 0.46 [0.33, 0.60] | iter 0: 0.82 [0.69, 0.90] / iter 2: 0.92 [0.81, 0.97] |
| avg5 | iter 0: 0.90 [0.79, 0.96] / iter 2: 0.92 [0.81, 0.97] | iter 0: 0.90 [0.79, 0.96] / iter 2: 0.94 [0.84, 0.98] |
| C E2+T3 step61929 | iter 0: 0.90 [0.79, 0.96] / iter 2: 0.92 [0.81, 0.97] |  |
| D authors latest | iter 0: 0.90 [0.79, 0.96] / iter 2: 0.92 [0.81, 0.97] |  |
| K E0+T0 step59320 | iter 0: 0.70 [0.56, 0.81] / iter 2: 0.88 [0.76, 0.94] | |
| I E0+T0 step49420 | iter 0: 0.56 [0.42, 0.69] / iter 2: 0.66 [0.52, 0.78] | |
| J E0+T0 step56020 | iter 0: 0.84 [0.71, 0.92] / iter 2: 0.92 [0.81, 0.97] | |
| L E0+T0 avgW1 | iter 0: 0.92 [0.81, 0.97] / iter 2: 0.94 [0.84, 0.98] | |

Per-goal success (final iteration, goal index 0–49):
- E E0+T0 step61929: 11111111111110111111111101101101101111111111111111
- F E0+T3 step61929: 11101111011100111111011111001111111011111001111110
- G E0+T0 step52720: 00001111010001100111000010000001011111101100010110
- H E0+T3 step59320: 11111111111111111111111111001111111111111011111110
- A E0+T0 avg5: 11111111111111111111111111001101111111111111111110
- B E0+T3 avg5: 11111111111111111111111111001111111111111111111110
- C E2+T3 step61929: 11111111111111111111111111101101111011111111111110
- D authors latest: 11111111111111111111111111010111111111111111111010
- K E0+T0 step59320: 11111111111111110111111111001011111111110111111110
- I E0+T0 step49420: 11111010111110111011101100101000010100111011111101
- J E0+T0 step56020: 11111111111101111111111111001101111111111111111111
- L E0+T0 avgW1: 11111111111111111111111111001111111111111111111110

| pair | Δ success rate | paired bootstrap 95% CI | won only by first / only by second / both |
|---|---|---|---|
| E E0+T0 step61929 − F E0+T3 step61929 | +0.12 | [+0.00, +0.26] | 9 / 3 / 36 |
| E E0+T0 step61929 − G E0+T0 step52720 | +0.44 | [+0.28, +0.60] | 25 / 3 / 20 |
| E E0+T0 step61929 − H E0+T3 step59320 | -0.02 | [-0.12, +0.08] | 3 / 4 / 42 |
| E E0+T0 step61929 − A E0+T0 avg5 | -0.02 | [-0.10, +0.06] | 2 / 3 / 43 |
| E E0+T0 step61929 − B E0+T3 avg5 | -0.04 | [-0.14, +0.06] | 2 / 4 / 43 |
| E E0+T0 step61929 − C E2+T3 step61929 | -0.02 | [-0.10, +0.06] | 2 / 3 / 43 |
| E E0+T0 step61929 − D authors latest | -0.02 | [-0.14, +0.10] | 4 / 5 / 41 |
| E E0+T0 step61929 − K E0+T0 step59320 | +0.02 | [-0.10, +0.14] | 5 / 4 / 40 |
| E E0+T0 step61929 − I E0+T0 step49420 | +0.24 | [+0.12, +0.38] | 13 / 1 / 32 |
| E E0+T0 step61929 − J E0+T0 step56020 | -0.02 | [-0.10, +0.06] | 2 / 3 / 43 |
| E E0+T0 step61929 − L E0+T0 avgW1 | -0.04 | [-0.14, +0.04] | 2 / 4 / 43 |
| F E0+T3 step61929 − G E0+T0 step52720 | +0.32 | [+0.16, +0.48] | 19 / 3 / 20 |
| F E0+T3 step61929 − H E0+T3 step59320 | -0.14 | [-0.24, -0.06] | 0 / 7 / 39 |
| F E0+T3 step61929 − A E0+T0 avg5 | -0.14 | [-0.26, -0.04] | 1 / 8 / 38 |
| F E0+T3 step61929 − B E0+T3 avg5 | -0.16 | [-0.26, -0.06] | 0 / 8 / 39 |
| F E0+T3 step61929 − C E2+T3 step61929 | -0.14 | [-0.26, -0.04] | 1 / 8 / 38 |
| F E0+T3 step61929 − D authors latest | -0.14 | [-0.26, -0.02] | 2 / 9 / 37 |
| F E0+T3 step61929 − K E0+T0 step59320 | -0.10 | [-0.22, +0.02] | 3 / 8 / 36 |
| F E0+T3 step61929 − I E0+T0 step49420 | +0.12 | [-0.06, +0.30] | 14 / 8 / 25 |
| F E0+T3 step61929 − J E0+T0 step56020 | -0.14 | [-0.26, -0.04] | 1 / 8 / 38 |
| F E0+T3 step61929 − L E0+T0 avgW1 | -0.16 | [-0.26, -0.06] | 0 / 8 / 39 |
| G E0+T0 step52720 − H E0+T3 step59320 | -0.46 | [-0.60, -0.32] | 1 / 24 / 22 |
| G E0+T0 step52720 − A E0+T0 avg5 | -0.46 | [-0.60, -0.32] | 0 / 23 / 23 |
| G E0+T0 step52720 − B E0+T3 avg5 | -0.48 | [-0.62, -0.34] | 0 / 24 / 23 |
| G E0+T0 step52720 − C E2+T3 step61929 | -0.46 | [-0.60, -0.32] | 1 / 24 / 22 |
| G E0+T0 step52720 − D authors latest | -0.46 | [-0.60, -0.30] | 1 / 24 / 22 |
| G E0+T0 step52720 − K E0+T0 step59320 | -0.42 | [-0.56, -0.28] | 1 / 22 / 22 |
| G E0+T0 step52720 − I E0+T0 step49420 | -0.20 | [-0.42, +0.02] | 11 / 21 / 12 |
| G E0+T0 step52720 − J E0+T0 step56020 | -0.46 | [-0.60, -0.32] | 0 / 23 / 23 |
| G E0+T0 step52720 − L E0+T0 avgW1 | -0.48 | [-0.62, -0.34] | 0 / 24 / 23 |
| H E0+T3 step59320 − A E0+T0 avg5 | +0.00 | [-0.06, +0.06] | 1 / 1 / 45 |
| H E0+T3 step59320 − B E0+T3 avg5 | -0.02 | [-0.06, +0.00] | 0 / 1 / 46 |
| H E0+T3 step59320 − C E2+T3 step61929 | +0.00 | [-0.08, +0.08] | 2 / 2 / 44 |
| H E0+T3 step59320 − D authors latest | +0.00 | [-0.08, +0.08] | 2 / 2 / 44 |
| H E0+T3 step59320 − K E0+T0 step59320 | +0.04 | [-0.04, +0.12] | 3 / 1 / 43 |
| H E0+T3 step59320 − I E0+T0 step49420 | +0.26 | [+0.12, +0.40] | 15 / 2 / 31 |
| H E0+T3 step59320 − J E0+T0 step56020 | +0.00 | [-0.08, +0.08] | 2 / 2 / 44 |
| H E0+T3 step59320 − L E0+T0 avgW1 | -0.02 | [-0.06, +0.00] | 0 / 1 / 46 |
| A E0+T0 avg5 − B E0+T3 avg5 | -0.02 | [-0.06, +0.00] | 0 / 1 / 46 |
| A E0+T0 avg5 − C E2+T3 step61929 | +0.00 | [-0.06, +0.06] | 1 / 1 / 45 |
| A E0+T0 avg5 − D authors latest | +0.00 | [-0.08, +0.08] | 2 / 2 / 44 |
| A E0+T0 avg5 − K E0+T0 step59320 | +0.04 | [-0.04, +0.12] | 3 / 1 / 43 |
| A E0+T0 avg5 − I E0+T0 step49420 | +0.26 | [+0.12, +0.40] | 15 / 2 / 31 |
| A E0+T0 avg5 − J E0+T0 step56020 | +0.00 | [-0.06, +0.06] | 1 / 1 / 45 |
| A E0+T0 avg5 − L E0+T0 avgW1 | -0.02 | [-0.06, +0.00] | 0 / 1 / 46 |
| B E0+T3 avg5 − C E2+T3 step61929 | +0.02 | [-0.04, +0.08] | 2 / 1 / 45 |
| B E0+T3 avg5 − D authors latest | +0.02 | [-0.04, +0.10] | 2 / 1 / 45 |
| B E0+T3 avg5 − K E0+T0 step59320 | +0.06 | [+0.00, +0.14] | 3 / 0 / 44 |
| B E0+T3 avg5 − I E0+T0 step49420 | +0.28 | [+0.14, +0.42] | 16 / 2 / 31 |
| B E0+T3 avg5 − J E0+T0 step56020 | +0.02 | [-0.04, +0.10] | 2 / 1 / 45 |
| B E0+T3 avg5 − L E0+T0 avgW1 | +0.00 | [+0.00, +0.00] | 0 / 0 / 47 |
| C E2+T3 step61929 − D authors latest | +0.00 | [-0.10, +0.10] | 3 / 3 / 43 |
| C E2+T3 step61929 − K E0+T0 step59320 | +0.04 | [-0.06, +0.14] | 4 / 2 / 42 |
| C E2+T3 step61929 − I E0+T0 step49420 | +0.26 | [+0.12, +0.40] | 15 / 2 / 31 |
| C E2+T3 step61929 − J E0+T0 step56020 | +0.00 | [-0.08, +0.08] | 2 / 2 / 44 |
| C E2+T3 step61929 − L E0+T0 avgW1 | -0.02 | [-0.08, +0.04] | 1 / 2 / 45 |
| D authors latest − K E0+T0 step59320 | +0.04 | [-0.06, +0.14] | 4 / 2 / 42 |
| D authors latest − I E0+T0 step49420 | +0.26 | [+0.10, +0.42] | 17 / 4 / 29 |
| D authors latest − J E0+T0 step56020 | +0.00 | [-0.10, +0.10] | 3 / 3 / 43 |
| D authors latest − L E0+T0 avgW1 | -0.02 | [-0.08, +0.04] | 1 / 2 / 45 |
| K E0+T0 step59320 − I E0+T0 step49420 | +0.22 | [+0.06, +0.38] | 15 / 4 / 29 |
| K E0+T0 step59320 − J E0+T0 step56020 | -0.04 | [-0.14, +0.06] | 2 / 4 / 42 |
| K E0+T0 step59320 − L E0+T0 avgW1 | -0.06 | [-0.14, +0.00] | 0 / 3 / 44 |
| I E0+T0 step49420 − J E0+T0 step56020 | -0.26 | [-0.40, -0.12] | 2 / 15 / 31 |
| I E0+T0 step49420 − L E0+T0 avgW1 | -0.28 | [-0.42, -0.14] | 2 / 16 / 31 |
| J E0+T0 step56020 − L E0+T0 avgW1 | -0.02 | [-0.08, +0.04] | 1 / 2 / 45 |

plan_targets.pkl: file sha1 / field hashes
- E E0+T0 step61929: file cc1f0bf77115f8d7; fields {"goal_H": "5", "gt_actions": "e5628336f8fc2357", "obs_0": {"proprio": "89ade8bbb623888f", "visual": "d57f77cc2dc9eb5d"}, "obs_g": {"proprio": "a3b1533a7def0eb1", "visual": "47e10076f95e8265"}, "state_0": "fd01603f75039fcf", "state_g": "9d6695cac5b0852f"}
- F E0+T3 step61929: file beb21d4f16ca1837; fields {"goal_H": "5", "gt_actions": "e5628336f8fc2357", "obs_0": {"proprio": "89ade8bbb623888f", "visual": "d57f77cc2dc9eb5d"}, "obs_g": {"proprio": "a3b1533a7def0eb1", "visual": "47e10076f95e8265"}, "state_0": "fd01603f75039fcf", "state_g": "9d6695cac5b0852f"}
- G E0+T0 step52720: file cc57c5c6f80216da; fields {"goal_H": "5", "gt_actions": "e5628336f8fc2357", "obs_0": {"proprio": "89ade8bbb623888f", "visual": "d57f77cc2dc9eb5d"}, "obs_g": {"proprio": "a3b1533a7def0eb1", "visual": "47e10076f95e8265"}, "state_0": "fd01603f75039fcf", "state_g": "9d6695cac5b0852f"}
- H E0+T3 step59320: file 123bfd763fddeb81; fields {"goal_H": "5", "gt_actions": "e5628336f8fc2357", "obs_0": {"proprio": "89ade8bbb623888f", "visual": "d57f77cc2dc9eb5d"}, "obs_g": {"proprio": "a3b1533a7def0eb1", "visual": "47e10076f95e8265"}, "state_0": "fd01603f75039fcf", "state_g": "9d6695cac5b0852f"}
- A E0+T0 avg5: file 1d768f4f7c6dd572; fields {"goal_H": "5", "gt_actions": "e5628336f8fc2357", "obs_0": {"proprio": "89ade8bbb623888f", "visual": "d57f77cc2dc9eb5d"}, "obs_g": {"proprio": "a3b1533a7def0eb1", "visual": "47e10076f95e8265"}, "state_0": "fd01603f75039fcf", "state_g": "9d6695cac5b0852f"}
- B E0+T3 avg5: file 60a43448ad6a1085; fields {"goal_H": "5", "gt_actions": "e5628336f8fc2357", "obs_0": {"proprio": "89ade8bbb623888f", "visual": "d57f77cc2dc9eb5d"}, "obs_g": {"proprio": "a3b1533a7def0eb1", "visual": "47e10076f95e8265"}, "state_0": "fd01603f75039fcf", "state_g": "9d6695cac5b0852f"}
- C E2+T3 step61929: file 845c5c9f9801aa7f; fields {"goal_H": "5", "gt_actions": "e5628336f8fc2357", "obs_0": {"proprio": "89ade8bbb623888f", "visual": "d57f77cc2dc9eb5d"}, "obs_g": {"proprio": "a3b1533a7def0eb1", "visual": "47e10076f95e8265"}, "state_0": "fd01603f75039fcf", "state_g": "9d6695cac5b0852f"}
- D authors latest: file 3a88ce8844a65d14; fields {"goal_H": "5", "gt_actions": "e5628336f8fc2357", "obs_0": {"proprio": "89ade8bbb623888f", "visual": "d57f77cc2dc9eb5d"}, "obs_g": {"proprio": "a3b1533a7def0eb1", "visual": "47e10076f95e8265"}, "state_0": "fd01603f75039fcf", "state_g": "9d6695cac5b0852f"}
- K E0+T0 step59320: file f7a07384ea097fe8; fields {"goal_H": "5", "gt_actions": "e5628336f8fc2357", "obs_0": {"proprio": "89ade8bbb623888f", "visual": "d57f77cc2dc9eb5d"}, "obs_g": {"proprio": "a3b1533a7def0eb1", "visual": "47e10076f95e8265"}, "state_0": "fd01603f75039fcf", "state_g": "9d6695cac5b0852f"}
- I E0+T0 step49420: file 0e42254470f72b8d; fields {"goal_H": "5", "gt_actions": "e5628336f8fc2357", "obs_0": {"proprio": "89ade8bbb623888f", "visual": "d57f77cc2dc9eb5d"}, "obs_g": {"proprio": "a3b1533a7def0eb1", "visual": "47e10076f95e8265"}, "state_0": "fd01603f75039fcf", "state_g": "9d6695cac5b0852f"}
- J E0+T0 step56020: file 371ad63d24fb51b2; fields {"goal_H": "5", "gt_actions": "e5628336f8fc2357", "obs_0": {"proprio": "89ade8bbb623888f", "visual": "d57f77cc2dc9eb5d"}, "obs_g": {"proprio": "a3b1533a7def0eb1", "visual": "47e10076f95e8265"}, "state_0": "fd01603f75039fcf", "state_g": "9d6695cac5b0852f"}
- L E0+T0 avgW1: file af0614906b9bb1ef; fields {"goal_H": "5", "gt_actions": "e5628336f8fc2357", "obs_0": {"proprio": "89ade8bbb623888f", "visual": "d57f77cc2dc9eb5d"}, "obs_g": {"proprio": "a3b1533a7def0eb1", "visual": "47e10076f95e8265"}, "state_0": "fd01603f75039fcf", "state_g": "9d6695cac5b0852f"}
