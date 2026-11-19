# Block-motion onset alignment and contact vs non-contact error growth (scene-level, 95 % scene-bootstrap CI)

## E0: `outputs/pusht/e0_dino/t0_onestep/0_full33k/eval/valid_slide10_h20_step61929` — 229 windows, 101 with a block-motion onset inside the window (21 scenes); contact steps 1274 of 2627 window-steps

- latent_mse aligned to onset, steps −2/−1/0/+1/+2/+5/+10: 0.074 / 0.080 / 0.119 / 0.138 / 0.211 / 0.333 / 0.527
- state_pos aligned to onset, steps −2/−1/0/+1/+2/+5/+10: 4.702 / 4.948 / 6.368 / 8.830 / 11.009 / 17.446 / 27.045

| metric | growth per step, contact [CI] | non-contact [CI] | Δ contact − non-contact [CI] | n_scenes |
|---|---|---|---|---|
| latent_mse | +0.0424 [+0.0345, +0.0508] | +0.0226 [+0.0164, +0.0304] | +0.0198 [+0.0081, +0.0314] | 21 |
| state_pos | +1.7726 [+1.3856, +2.1964] | +0.6988 [+0.4883, +0.8954] | +1.0738 [+0.6319, +1.5436] | 21 |
| latent_ratio | +0.0472 [+0.0348, +0.0602] | +0.0442 [+0.0334, +0.0572] | +0.0029 [-0.0148, +0.0213] | 21 |

## E2: `outputs/pusht/e2_dino_ctrl/t0_onestep/0_full33k/eval/valid_slide10_h20_step61929` — 229 windows, 101 with a block-motion onset inside the window (21 scenes); contact steps 1274 of 2627 window-steps

- latent_mse aligned to onset, steps −2/−1/0/+1/+2/+5/+10: 0.105 / 0.124 / 0.161 / 0.210 / 0.292 / 0.372 / 0.556
- state_pos aligned to onset, steps −2/−1/0/+1/+2/+5/+10: 7.683 / 8.646 / 9.080 / 12.395 / 16.017 / 21.544 / 39.017

| metric | growth per step, contact [CI] | non-contact [CI] | Δ contact − non-contact [CI] | n_scenes |
|---|---|---|---|---|
| latent_mse | +0.0575 [+0.0461, +0.0716] | +0.0314 [+0.0234, +0.0422] | +0.0261 [+0.0102, +0.0427] | 21 |
| state_pos | +2.4735 [+1.8423, +3.2780] | +1.5305 [+1.1166, +1.9722] | +0.9430 [+0.3289, +1.6858] | 21 |
| latent_ratio | +0.0616 [+0.0458, +0.0778] | +0.0633 [+0.0487, +0.0803] | -0.0017 [-0.0219, +0.0183] | 21 |

## authors: `data/checkpoints/dino_wm/outputs/pusht/eval/valid_slide10_h20_latest` — 229 windows, 101 with a block-motion onset inside the window (21 scenes); contact steps 1274 of 2627 window-steps

- latent_mse aligned to onset, steps −2/−1/0/+1/+2/+5/+10: 0.062 / 0.068 / 0.103 / 0.128 / 0.182 / 0.278 / 0.358
- state_pos aligned to onset, steps −2/−1/0/+1/+2/+5/+10: 4.650 / 4.575 / 5.462 / 6.810 / 9.001 / 13.364 / 20.968

| metric | growth per step, contact [CI] | non-contact [CI] | Δ contact − non-contact [CI] | n_scenes |
|---|---|---|---|---|
| latent_mse | +0.0366 [+0.0291, +0.0447] | +0.0163 [+0.0122, +0.0209] | +0.0203 [+0.0111, +0.0298] | 21 |
| state_pos | +0.9630 [+0.6419, +1.3205] | +0.5622 [+0.3157, +0.7922] | +0.4007 [-0.0444, +0.8390] | 21 |
| latent_ratio | +0.0420 [+0.0304, +0.0545] | +0.0363 [+0.0265, +0.0480] | +0.0057 [-0.0090, +0.0203] | 21 |
