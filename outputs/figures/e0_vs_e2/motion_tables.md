# Block-motion onset alignment and contact vs non-contact error growth (scene-level, 95 % scene-bootstrap CI)

## E0: `outputs/pusht/e0_dino/t0_onestep/0_full33k/eval/valid_slide10_h20_step32920` — 229 windows, 101 with a block-motion onset inside the window (21 scenes); contact steps 1274 of 2627 window-steps

- latent_mse aligned to onset, steps −2/−1/0/+1/+2/+5/+10: 0.075 / 0.086 / 0.130 / 0.144 / 0.216 / 0.304 / 0.437
- state_pos aligned to onset, steps −2/−1/0/+1/+2/+5/+10: 5.008 / 5.381 / 6.786 / 8.726 / 11.469 / 18.259 / 29.296

| metric | growth per step, contact [CI] | non-contact [CI] | Δ contact − non-contact [CI] | n_scenes |
|---|---|---|---|---|
| latent_mse | +0.0396 [+0.0321, +0.0472] | +0.0190 [+0.0136, +0.0259] | +0.0206 [+0.0092, +0.0318] | 21 |
| state_pos | +1.2768 [+0.9633, +1.5979] | +0.6857 [+0.5357, +0.8485] | +0.5911 [+0.2727, +0.9404] | 21 |
| latent_ratio | +0.0463 [+0.0310, +0.0631] | +0.0437 [+0.0322, +0.0568] | +0.0027 [-0.0167, +0.0224] | 21 |

## E2: `outputs/pusht/e2_dino_ctrl/t0_onestep/0_full33k/eval/valid_slide10_h20_step32920` — 229 windows, 101 with a block-motion onset inside the window (21 scenes); contact steps 1274 of 2627 window-steps

- latent_mse aligned to onset, steps −2/−1/0/+1/+2/+5/+10: 0.082 / 0.090 / 0.139 / 0.174 / 0.251 / 0.371 / 0.557
- state_pos aligned to onset, steps −2/−1/0/+1/+2/+5/+10: 5.919 / 6.260 / 7.853 / 11.154 / 14.862 / 23.536 / 36.930

| metric | growth per step, contact [CI] | non-contact [CI] | Δ contact − non-contact [CI] | n_scenes |
|---|---|---|---|---|
| latent_mse | +0.0553 [+0.0479, +0.0637] | +0.0248 [+0.0186, +0.0316] | +0.0305 [+0.0188, +0.0421] | 21 |
| state_pos | +2.7750 [+2.1162, +3.5172] | +1.2654 [+1.0782, +1.4566] | +1.5096 [+0.8228, +2.2790] | 21 |
| latent_ratio | +0.0621 [+0.0467, +0.0787] | +0.0478 [+0.0367, +0.0590] | +0.0143 [-0.0065, +0.0348] | 21 |

## authors: `data/checkpoints/dino_wm/outputs/pusht/eval/valid_slide10_h20_latest` — 229 windows, 101 with a block-motion onset inside the window (21 scenes); contact steps 1274 of 2627 window-steps

- latent_mse aligned to onset, steps −2/−1/0/+1/+2/+5/+10: 0.062 / 0.068 / 0.103 / 0.128 / 0.182 / 0.278 / 0.358
- state_pos aligned to onset, steps −2/−1/0/+1/+2/+5/+10: 4.650 / 4.575 / 5.462 / 6.810 / 9.001 / 13.364 / 20.968

| metric | growth per step, contact [CI] | non-contact [CI] | Δ contact − non-contact [CI] | n_scenes |
|---|---|---|---|---|
| latent_mse | +0.0366 [+0.0291, +0.0447] | +0.0163 [+0.0122, +0.0209] | +0.0203 [+0.0111, +0.0298] | 21 |
| state_pos | +0.9630 [+0.6419, +1.3205] | +0.5622 [+0.3157, +0.7922] | +0.4007 [-0.0444, +0.8390] | 21 |
| latent_ratio | +0.0420 [+0.0304, +0.0545] | +0.0363 [+0.0265, +0.0480] | +0.0057 [-0.0090, +0.0203] | 21 |
