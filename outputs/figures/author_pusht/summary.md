# Summary at fixed horizons (mean ± std over trajectories × seeds)

## latent_mse

| variant | h=1 | h=5 | h=10 | h=20 | h=40 |
|---|---|---|---|---|---|
| author_valid_h20 | 0.05359 ± 0.025 | 0.1526 ± 0.096 | 0.3264 ± 0.26 | 0.5542 ± 0.39 | – |
| author_trainheldout_h40 | 0.03712 ± 0.0059 | 0.05853 ± 0.0083 | 0.1047 ± 0.073 | 0.3414 ± 0.27 | 0.5565 ± 0.24 |

## latent_cos

| variant | h=1 | h=5 | h=10 | h=20 | h=40 |
|---|---|---|---|---|---|
| author_valid_h20 | 0.004662 ± 0.0022 | 0.01394 ± 0.009 | 0.02903 ± 0.022 | 0.04851 ± 0.033 | – |
| author_trainheldout_h40 | 0.003263 ± 0.0005 | 0.005128 ± 0.00072 | 0.009784 ± 0.0068 | 0.02989 ± 0.024 | 0.0482 ± 0.02 |

## psnr

| variant | h=1 | h=5 | h=10 | h=20 | h=40 |
|---|---|---|---|---|---|
| author_valid_h20 | 35.88 ± 1.6 | 29.15 ± 2.6 | 25.71 ± 2.8 | 24.19 ± 1.9 | – |
| author_trainheldout_h40 | 44.91 ± 1.8 | 33.42 ± 0.51 | 28.73 ± 1.5 | 27.88 ± 2.5 | 23.73 ± 1 |

## ssim

| variant | h=1 | h=5 | h=10 | h=20 | h=40 |
|---|---|---|---|---|---|
| author_valid_h20 | 0.9916 ± 0.0028 | 0.9692 ± 0.012 | 0.9547 ± 0.012 | 0.9468 ± 0.0098 | – |
| author_trainheldout_h40 | 0.9988 ± 0.00036 | 0.9928 ± 0.00044 | 0.9663 ± 0.0071 | 0.9656 ± 0.012 | 0.9426 ± 0.0056 |

## lpips

| variant | h=1 | h=5 | h=10 | h=20 | h=40 |
|---|---|---|---|---|---|
| author_valid_h20 | 0.007352 ± 0.0022 | 0.02321 ± 0.01 | 0.05708 ± 0.037 | 0.09348 ± 0.053 | – |
| author_trainheldout_h40 | 0.001089 ± 0.00027 | 0.005962 ± 0.0011 | 0.0201 ± 0.0075 | 0.04085 ± 0.036 | 0.116 ± 0.034 |

## psnr_gain

| variant | h=1 | h=5 | h=10 | h=20 | h=40 |
|---|---|---|---|---|---|
| author_valid_h20 | 7.672 ± 2 | 5.46 ± 1.9 | 4.665 ± 2.1 | 2.875 ± 1.6 | – |
| author_trainheldout_h40 | 16.37 ± 1.8 | 4.889 ± 0.52 | 8.006 ± 1.5 | 7.464 ± 2.5 | 2.911 ± 0.91 |

## action_sens

| variant | h=1 | h=5 | h=10 | h=20 | h=40 |
|---|---|---|---|---|---|
| author_valid_h20 | 0 ± 0 | 0.5796 ± 0.26 | 0.9709 ± 0.38 | 1.325 ± 0.46 | – |
| author_trainheldout_h40 | 0 ± 0 | 0.169 ± 0.47 | 0.4676 ± 0.93 | 0.5205 ± 0.91 | 0.903 ± 1.1 |

## state_pos

| variant | h=1 | h=5 | h=10 | h=20 | h=40 |
|---|---|---|---|---|---|
| author_valid_h20 | 4.439 ± 1.3 | 8.531 ± 4.3 | 18.22 ± 14 | 30.3 ± 23 | – |
| author_trainheldout_h40 | 3.352 ± 0.44 | 6.328 ± 0.45 | 9.534 ± 2.4 | 11.75 ± 17 | 37.89 ± 22 |

## state_angle

| variant | h=1 | h=5 | h=10 | h=20 | h=40 |
|---|---|---|---|---|---|
| author_valid_h20 | 0.07511 ± 0.049 | 0.06997 ± 0.055 | 0.3073 ± 0.45 | 0.5028 ± 0.62 | – |
| author_trainheldout_h40 | 0.02257 ± 0.0088 | 0.09613 ± 0.0069 | 0.0387 ± 0.022 | 0.1341 ± 0.31 | 0.2854 ± 0.4 |

## divergence step (first step with latent MSE > c × baseline step-1 MSE; T+1 = never)

| variant | c=3 | c=5 | c=10 |
|---|---|---|---|
| author_valid_h20 | 7.8 ± 5.7 (never 7%) | 12.0 ± 6.5 (never 21%) | 16.2 ± 5.8 (never 57%) |
| author_trainheldout_h40 | 13.3 ± 1.8 (never 0%) | 14.1 ± 1.6 (never 0%) | 22.3 ± 9.7 (never 2%) |

baseline = author_valid_h20, step-1 latent MSE = 0.05359

## runs

- author_valid_h20: /home/rl12687/wm-long-horizon/data/checkpoints/dino_wm/outputs/pusht/eval/valid_h20_n14_elatest
- author_trainheldout_h40: /home/rl12687/wm-long-horizon/data/checkpoints/dino_wm/outputs/pusht/eval/train_h40_n50_elatest