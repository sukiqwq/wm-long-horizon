# Mask-geometry features: standardised ridge coefficients (fit on all windows, alpha by grouped CV) and Spearman ρ with the target

Coefficients are per 1 sd of the feature, in px of error; features as computed on the LAST CONTEXT frame (and its predecessor).

| feature | mean ± sd | step1_pos coef / ρ | step5_pos coef / ρ | step1_block coef / ρ | step5_block coef / ρ | step1_agent coef / ρ | step5_agent coef / ρ |
|---|---|---|---|---|---|---|---|
| `dist_ct` | 89.27 ± 37.57 | -0.22 / -0.26 | +0.02 / +0.08 | -0.05 / -0.16 | -0.09 / +0.04 | -0.71 / -0.22 | +0.07 / +0.08 |
| `gap` | 20.36 ± 30.22 | -0.08 / -0.25 | -0.11 / +0.05 | -0.18 / -0.19 | -0.51 / +0.01 | +0.26 / -0.18 | +0.07 / +0.06 |
| `contact` | 0.52 ± 0.50 | +0.07 / +0.24 | -0.12 / -0.03 | +0.15 / +0.19 | -0.26 / -0.01 | -0.03 / +0.16 | -0.02 / -0.04 |
| `overlap_px` | 3.72 ± 4.93 | +0.02 / +0.22 | -0.05 / -0.04 | -0.03 / +0.15 | -0.12 / -0.02 | +0.06 / +0.17 | -0.00 / -0.04 |
| `cp_u_abs` | 33.84 ± 21.49 | -0.03 / -0.03 | +0.28 / +0.05 | -0.00 / +0.00 | +0.48 / -0.01 | +0.02 / -0.04 | +0.07 / +0.06 |
| `cp_v` | 8.13 ± 48.21 | -0.02 / -0.03 | +0.15 / +0.05 | -0.02 / -0.05 | +0.49 / +0.07 | +0.19 / -0.01 | +0.02 / +0.01 |
| `t_sin` | -0.32 ± 0.62 | +0.15 / +0.08 | +0.42 / +0.15 | +0.18 / +0.06 | +0.67 / +0.15 | +0.12 / +0.05 | +0.10 / +0.04 |
| `t_cos` | -0.39 ± 0.60 | +0.20 / +0.09 | +0.53 / +0.15 | +0.23 / +0.09 | +0.98 / +0.16 | +0.19 / +0.03 | +0.09 / +0.07 |
| `bear_u` | 0.08 ± 0.70 | +0.02 / +0.05 | +0.19 / +0.06 | +0.02 / +0.02 | +0.36 / +0.05 | +0.01 / +0.04 | +0.03 / +0.01 |
| `bear_v` | 0.08 ± 0.70 | -0.04 / -0.05 | +0.11 / +0.05 | -0.08 / -0.05 | -0.04 / +0.06 | -0.14 / -0.03 | +0.04 / +0.02 |
| `t_disp` | 8.70 ± 11.60 | +0.01 / +0.17 | +0.30 / +0.00 | +0.03 / +0.13 | +0.43 / +0.02 | -0.01 / +0.11 | +0.07 / -0.01 |
| `t_dang` | 0.01 ± 0.16 | +0.05 / +0.03 | +0.25 / +0.02 | +0.02 / +0.01 | +0.57 / +0.03 | +0.08 / +0.03 | -0.00 / -0.01 |
| `agent_speed` | 89.68 ± 58.89 | -0.05 / -0.18 | +0.09 / +0.06 | -0.02 / -0.12 | +0.24 / +0.05 | -0.09 / -0.14 | +0.03 / +0.05 |
| `agent_v_rad` | -18.32 ± 55.54 | -0.14 / -0.12 | +0.03 / -0.02 | -0.06 / -0.05 | -0.05 / -0.05 | -0.24 / -0.12 | +0.02 / +0.01 |

alpha: step1_pos 316, step5_pos 316, step1_block 316, step5_block 100, step1_agent 31.6, step5_agent 3.16e+03

Feature definitions:
- `dist_ct`: agent centroid – T centroid distance (world px)
- `gap`: agent disc edge – nearest T pixel distance (world px, clipped at 0)
- `contact`: 1 if gap < 6 px or the dilated agent mask touches the T mask
- `overlap_px`: T pixels inside the 2-px-dilated agent mask (image px)
- `cp_u_abs`: |u| of the nearest T pixel to the agent in the T's PCA frame, u = bar axis (world px)
- `cp_v`: v of that point, v = stem axis, +v towards the stem (world px): which edge is touched
- `t_sin`: sin of the T's bar-axis angle (stem-resolved)
- `t_cos`: cos of the T's bar-axis angle (stem-resolved)
- `bear_u`: unit vector from T centroid to agent centroid, u component (T frame)
- `bear_v`: unit vector from T centroid to agent centroid, v component (T frame)
- `t_disp`: T centroid displacement between the last two context frames (world px)
- `t_dang`: T axis angle change between the last two context frames (rad, wrapped to ±π/2)
- `agent_speed`: |agent velocity| from the dataset state (= unnormalised proprio) at the last context frame
- `agent_v_rad`: agent velocity component towards the T centroid (negative = approaching)
