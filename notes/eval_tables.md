# Evaluation tables (full metrics; the report / status updates use only the compact table at the top)

Updated 2026-11-17 15:30 UTC (E2+T0 and E2+T3 now 3 seeds each; planning table added; E0+T2-v2 s0 and the transfer test; E2 probes are fitted on trajectories the E2 encoder never saw, experiments.md 2026-11-14). Source: `<run_dir>/eval/<set>_e{3,latest}/metrics.json` (+ probe). Push-T budget = `experiment=pusht_budget`
= first 1000 rollouts × 10 epochs, batch 32. Wall = `experiment=wall_budget` = all 1920 rollouts × 6 epochs, K = 5.
Push-T eval set = train rollouts index ≥ 1000 with ≥ 211 raw steps (50 trajectories), horizon 40; Wall = valid, horizon 8, 50 trajectories.

## Compact table (epoch 10, Push-T; mean ± std over seeds)
Columns: probe position error at h20 (px, 512-px world frame, T block ≈ 100 px); action sensitivity at h20;
divergence step for c = 5 with τ = 5 × T0's mean step-1 latent MSE (0.394; same τ for every variant);
relative residual norm ‖Δ‖/‖z_dino‖ (E2 only).

| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| T0 (3 seeds) | 78 ± 30 px | 0.82 ± 0.83 | 9.0 ± 0.1 | — |
| T1 (1 seed) | 104 px | 0.088 | 9.0 | — |
| T2 (3 seeds) | 144 ± 4 px | 0.007 ± 0.004 | 8.5 ± 0.9 | — |
| T3 (1 seed) | 45 px | 0.17 | 9.0 | — |
| T2-v2 (1 seed) | 156 px | 0.009 | 8.9 | — |
| E2+T0 (3 seeds) | 107 ± 3 px | 0.049 ± 0.010 | 9.0 ± 0.0 | 0.026 ± 0.001 |
| E2+T3 (3 seeds) | 98 ± 12 px | 0.27 ± 0.20 | 9.0 ± 0.0 | 0.031 ± 0.001 |
| transfer(E2+T3 enc) + T0 (1 seed) | 86 px | 0.042 | 9.0 | 0.032 |

Per seed, epoch 10: T0 s0/s1/s2 position 44 / 90 / 101 px, action sens 1.71 / 0.09 / 0.66; T2 s0/s1/s2 144 / 149 / 140 px,
0.011 / 0.006 / 0.004. T1 s0 is flagged by the collapse rule on both criteria (h1 position 31.6 px vs T0 8.3; action sens 0.088).
T2-v2 s0 is flagged on both criteria as well (h1 30.2 px; action sens 0.009) although its training monitor (valid split, h10) stayed at
0.34–0.48 from epoch 2 on — the monitor split does not see the collapse (same split instability as noted for E2+T0, experiments.md 2026-11-14).
The transfer run (frozen E2+T3 encoder, new T0 predictor, new decoder) is flagged by the action criterion only (0.042; h1 6.6 px).
E2+T0 s0/s1/s2: 106 / 110 / 103 px, action sens 0.050 / 0.039 / 0.059 (all three flagged by the action criterion only, h1 7.5–10.3 px).
E2+T3 s0/s1/s2: 87 / 99 / 110 px, action sens 0.38 / 0.39 / 0.034 (s2 flagged by the action criterion). Epoch 3: E2+T0 124 ± 38 px,
E2+T3 110 ± 20 px.
Note on the divergence column: every run crosses τ at step 9 (8.9–9.0 for all seeds, nobody "never"), because the latent error of all
runs jumps between steps 8 and 10; c = 5 therefore does not separate the variants. c = 3 and c = 10 are in the group table below.

## 已完成的 run
| env | variant | seed | budget | 训练时长 | eval 集 | 评测 epoch |
|---|---|---|---|---|---|---|
| Push-T | T0 one-step | 0, 1, 2 | 1000 rollouts × 10 ep | 9.5 h | train-heldout, h40, n50 | 10, 3 |
| Push-T | T1 unroll | 0 | 同上 | 34.4 h（含 GPU 共享 / 停顿） | 同上 | 10, 3 |
| Push-T | T2 consistency | 0, 1, 2 | 同上 | 37.5 h（s2 38.4 h） | 同上 | 10, 3 |
| Push-T | T3 perturb | 0 | 同上 | 11.2 h | 同上 | 10, 3 |
| Wall | T0 one-step | 0 | 1920 rollouts × 6 ep, K=5 | 1 h 38 | valid, h8, n50 | 6, 3 |
| Wall | T2 consistency | 0 | 同上 | 2 h 25 | 同上 | 6, 3 |
| Push-T | E2+T0 | 0 | 同上 | 11.8 h | 同上 | 10, 3 |
| Push-T | E2+T3 | 0 | 同上 | 11.8 h | 同上 | 10, 3 |
| Push-T | E0+T2-v2 | 0 | 同上 | 37.9 h | 同上 | 10, 3 |
| Push-T | transfer(E2+T3 enc)+T0 | 0 | 同上 | 9.7 h | 同上 | 10, 3 |
| Push-T | E2+T0 | 1, 2 | 同上 | 11.8 / 11.9 h | 同上 | 10, 3 |
| Push-T | E2+T3 | 1, 2 | 同上 | 11.8 / 11.9 h | 同上 | 10, 3 |
| Push-T | 作者 checkpoint | – | 全量 × 100 ep | – | train-heldout h40 n50；valid h20 n14 | latest |

## Push-T，epoch 10（每个 run 单独列）
| run | latent MSE h1/5/10/20/40 | state pos px h1/20/40 | action sens h10/h20 | PSNR gain dB h5/h20 | LPIPS h20 |
|---|---|---|---|---|---|
| T0 s0 | 0.082 / 0.163 / 0.481 / 1.00 / 0.632 | 8.8 / 44.3 / 71.0 | 0.23 / 1.71 | −1.6 / +2.4 | 0.144 |
| T0 s1 | 0.072 / 0.252 / 0.809 / 1.45 / 1.31 | 7.4 / 89.8 / 115.3 | 0.13 / 0.09 | −2.8 / +0.5 | 0.194 |
| T0 s2 | 0.083 / 0.168 / 1.16 / 1.68 / 1.79 | 8.6 / 100.8 / 122.2 | 0.18 / 0.66 | −1.8 / +0.5 | 0.193 |
| T2 s0 | 0.199 / 0.347 / 0.891 / 1.40 / 1.21 | 40.3 / 144.4 / 171.9 | 0.007 / 0.011 | −4.3 / +1.1 | 0.215 |
| T2 s1 | 0.175 / 0.235 / 0.726 / 1.52 / 1.27 | 28.7 / 148.6 / 169.1 | 0.005 / 0.006 | −2.9 / +0.3 | 0.214 |
| T2 s2 | 0.188 / 0.311 / 0.886 / 1.61 / 1.31 | 30.5 / 140.4 / 158.8 | 0.009 / 0.004 | −4.7 / +1.3 | 0.210 |
| T1 s0 | 0.164 / 0.242 / 0.506 / 1.05 / 0.913 | 31.6 / 103.6 / 80.9 | 0.031 / 0.088 | −3.7 / +1.5 | 0.180 |
| E2+T0 s0 (r = 0.025) | 0.076 / 0.105 / 0.799 / 1.63 / 1.38 (E2 latent space) | 7.5 / 106.5 / 138.2 | 0.067 / 0.050 | +2.9 / +0.6 | 0.185 |
| E2+T3 s0 (r = 0.032) | 0.087 / 0.102 / 0.518 / 1.47 / 1.16 (E2 latent space) | 9.0 / 86.8 / 101.8 | 0.171 / 0.378 | −1.5 / +0.7 | 0.195 |
| E2+T0 s1 (r = 0.026) | 0.071 / 0.124 / 0.781 / 1.79 / 1.34 (E2 latent space) | 7.5 / 110.0 / 132.5 | 0.060 / 0.039 | −7.4 / +1.4 (weak decoder, 21 dB on true latents) | 0.303 |
| E2+T0 s2 (r = 0.027) | 0.082 / 0.146 / 0.746 / 1.43 / 1.28 (E2 latent space) | 10.3 / 103.4 / 137.6 | 0.124 / 0.059 | −0.7 / +1.1 | 0.194 |
| E2+T3 s1 (r = 0.031) | 0.086 / 0.157 / 0.722 / 1.52 / 1.41 (E2 latent space) | 7.1 / 98.8 / 125.9 | 0.302 / 0.391 | −0.7 / +1.1 | 0.220 |
| E2+T3 s2 (r = 0.031) | 0.132 / 0.170 / 0.719 / 1.62 / 1.85 (E2 latent space) | 9.1 / 109.8 / 122.8 | 0.119 / 0.034 | +0.2 / −0.1 | 0.194 |
| transfer(E2+T3 enc)+T0 s0 (r = 0.032) | 0.083 / 0.141 / 0.918 / 1.37 / 1.17 (E2 latent space) | 6.6 / 85.7 / 111.8 | 0.077 / 0.042 | −7.4 / +1.4 (own decoder is weak: 21 dB even on true latents) | 0.300 |
| T2-v2 s0 | 0.158 / 0.275 / 1.28 / 1.87 / 1.99 | 30.2 / 156.1 / 178.6 | 0.010 / 0.009 | −4.6 / +0.4 | 0.209 |
| T3 s0 | 0.079 / 0.119 / 0.594 / 0.930 / 0.447 | 9.6 / 45.4 / 40.2 | 0.18 / 0.17 | −0.8 / +2.3 | 0.160 |
| 作者 ckpt | 0.037 / 0.059 / 0.105 / 0.341 / 0.557 | 3.4 / 11.8 / 37.9 | 0.47 / 0.52 | +4.9 / +7.5 | 0.041 |

## Push-T，epoch 3
| run | latent MSE h1/5/10/20/40 | state pos px h1/20/40 | action sens h10/h20 | PSNR gain dB h5/h20 | LPIPS h20 |
|---|---|---|---|---|---|
| T0 s0 | 0.100 / 0.209 / 0.736 / 1.62 / 1.16 | 11.0 / 83.2 / 117.4 | 0.05 / 0.20 | −2.6 / +0.6 | 0.219 |
| T0 s1 | 0.089 / 0.338 / 0.955 / 1.41 / 1.69 | 8.8 / 92.5 / 153.1 | 0.06 / 0.02 | −2.5 / +0.4 | 0.201 |
| T0 s2 | 0.103 / 0.234 / 0.636 / 1.02 / 0.813 | 8.6 / 75.0 / 84.5 | 0.14 / 0.11 | −1.7 / +2.6 | 0.159 |
| T2 s0 | 0.219 / 0.350 / 0.715 / 1.30 / 1.16 | 52.5 / 115.2 / 141.7 | 0.001 / 0.001 | −4.5 / +0.8 | 0.214 |
| T2 s1 | 0.212 / 0.294 / 0.562 / 1.28 / 1.19 | 40.0 / 114.4 / 172.1 | 0.001 / 0.001 | −3.7 / +1.0 | 0.203 |
| T2 s2 | 0.202 / 0.306 / 0.739 / 1.40 / 1.49 | 26.2 / 102.1 / 171.3 | 0.006 / 0.014 | −2.8 / +1.3 | 0.200 |
| T1 s0 | 0.197 / 0.277 / 0.786 / 1.39 / 1.20 | 24.9 / 134.2 / 130.2 | 0.021 / 0.009 | −3.4 / +0.7 | 0.214 |
| E2+T0 s0 (r = 0.033) | 0.093 / 0.375 / 1.08 / 1.70 / 1.61 (E2 latent space) | 5.0 / 165.7 / 203.5 | 0.21 / 0.21 | −2.8 / +0.6 | 0.200 |
| E2+T3 s0 (r = 0.039) | 0.111 / 0.352 / 0.834 / 1.61 / 1.89 (E2 latent space) | 9.3 / 130.0 / 188.2 | 0.133 / 0.051 | −2.5 / +1.2 | 0.203 |
| E2+T0 s1 (r = 0.032) | 0.093 / 0.211 / 1.04 / 1.55 / 1.59 (E2 latent space) | 8.2 / 116.0 / 174.9 | 0.046 / 0.028 | −2.5 / +1.5 | 0.198 |
| E2+T0 s2 (r = 0.033) | 0.116 / 0.261 / 0.981 / 1.46 / 1.24 (E2 latent space) | 10.2 / 90.4 / 85.7 | 0.037 / 0.017 | −2.1 / +1.8 | 0.186 |
| E2+T3 s1 (r = 0.038) | 0.101 / 0.191 / 0.753 / 1.46 / 1.27 (E2 latent space) | 7.7 / 89.1 / 122.2 | 0.138 / 1.054 | −1.7 / +1.2 | 0.229 |
| E2+T3 s2 (r = 0.039) | 0.106 / 0.235 / 0.948 / 1.75 / 1.91 (E2 latent space) | 6.2 / 111.5 / 161.4 | 0.118 / 0.042 | −2.7 / +1.1 | 0.207 |
| transfer(E2+T3 enc)+T0 s0 (r = 0.032) | 0.097 / 0.367 / 0.942 / 1.53 / 1.48 (E2 latent space) | 11.2 / 155.9 / 195.0 | 0.035 / 0.013 | −1.9 / +0.8 | 0.197 |
| T2-v2 s0 | 0.208 / 0.262 / 0.604 / 1.43 / 1.32 | 32.1 / 114.2 / 136.6 | 0.004 / 0.006 | −3.3 / +0.9 | 0.210 |
| T3 s0 | 0.100 / 0.165 / 0.689 / 1.66 / 1.25 | 9.8 / 107.5 / 119.2 | 0.12 / 0.05 | −1.2 / +1.5 | 0.217 |

## Push-T divergence step（按组汇总，τ = c × T0 组的 step-1 MSE；括号为 horizon 内未发散比例）
| group | variant | c=3 | c=5 | c=10 |
|---|---|---|---|---|
| epoch 10 | T0 (3 seeds) | 6.4 | 9.0 | 11.9 (1 %) |
| epoch 10 | T1 (1 seed) | 4.6 | 9.0 | 14.1 |
| epoch 10 | T2 (3 seeds) | 3.9 | 8.5 | 10.0 |
| epoch 10 | T3 (1 seed) | 7.2 | 9.0 | 16.6 (2 %) |
| epoch 10 | E2+T0 (3 seeds; τ from E0 T0, latent spaces differ) | 7.7 | 9.0 | 11.0 |
| epoch 10 | E2+T3 (3 seeds; same caveat) | 7.6 | 9.0 | 12.0 |
| epoch 10 | transfer(E2+T3 enc)+T0 (1 seed; same caveat) | 7.3 | 9.0 | 9.0 |
| epoch 10 | T2-v2 (1 seed) | 4.8 | 8.9 | 9.1 |
| epoch 3 | T0 (3 seeds) | 6.2 | 9.0 | 12.5 |
| epoch 3 | T1 (1 seed) | 6.5 | 9.0 | 12.9 |
| epoch 3 | T2 (3 seeds) | 3.6 | 9.0 | 13.8 |
| epoch 3 | T3 (1 seed) | 9.0 | 9.0 | 13.0 |
| epoch 3 | E2+T0 (3 seeds) | 5.8 | 8.8 | 10.3 |
| epoch 3 | E2+T3 (3 seeds) | 6.3 | 9.0 | 12.5 |
| epoch 3 | transfer(E2+T3 enc)+T0 (1 seed) | 5.1 | 9.0 | 11.3 |
| epoch 3 | T2-v2 (1 seed) | 7.2 | 9.0 | 14.0 |

## Wall（valid，h8，n50，各 1 个 seed）
| run | latent MSE h1/2/4/8 | PSNR h8 | PSNR gain h8 | LPIPS h8 | action sens h4/h8 | state pos px h1/h8 | div. c=3 / 5 / 10 (未发散比例) |
|---|---|---|---|---|---|---|---|
| T0 e6 | 0.028 / 0.049 / 0.078 / 0.095 | 38.4 | +11.8 | 0.012 | 0.78 / 0.87 | 5.3 / 10.3 | 6.7 (50 %) / 7.8 (72 %) / 8.4 (88 %) |
| T2 e6 | 0.062 / 0.082 / 0.097 / 0.122 | 36.0 | +9.4 | 0.021 | 0.56 / 0.60 | 5.1 / 10.7 | 4.1 (20 %) / 6.7 (54 %) / 8.6 (92 %) |
| T0 e3 | 0.039 / 0.070 / 0.117 / 0.162 | 34.2 | +7.6 | 0.023 | 0.76 / 0.86 | 5.2 / 9.5 | 6.1 (36 %) / 7.6 (66 %) / 8.3 (86 %) |
| T2 e3 | 0.094 / 0.108 / 0.122 / 0.143 | 36.1 | +9.5 | 0.020 | 0.48 / 0.55 | 5.2 / 10.5 | 4.8 (26 %) / 7.6 (64 %) / 8.8 (94 %) |

Wall probe floor（真实 latent 上的位置误差）= 5.2 px；Push-T floor = 1.7 px（E0 probe）；E2 的 probe（每个 run 一个，在 E2 未见轨迹上拟合）floor：E2+T0 s0/s1/s2 = 5.1 / 4.5 / 2.0 px，E2+T3 s0/s1/s2 = 2.8 / 3.8 / 5.6 px。Wall 没有角度指标。

## 作者 checkpoint 在 valid（h20，n14，干净 held-out）
| latent MSE h1/5/10/20 | PSNR h1/h20 | PSNR gain h20 | action sens h20 | state pos h1/h20 | div. c=3/5/10 |
|---|---|---|---|---|---|
| 0.054 / 0.153 / 0.326 / 0.554 | 35.9 / 24.2 | +2.9 | 1.33 | 4.4 / 30.3 | 7.8 / 12.0 / 16.2 |

## Planning（upstream plan.py，每个模型 50 个目标，3 次 MPC 迭代封顶，goal_H=5，CEM 300 / topk 30；2026-11-15 ~ 11-16，A6000）
Success = 3 次迭代后的累计成功率（每个 Push-T 作业 ≈ 6 h，Wall ≈ 1.6 h）。日志：`outputs/server_logs/queues/gpu{4,5}.queue.state/<id>.log`，输出 `outputs/plan_outputs/2026111{5,6}_*`。

| 环境 | 变体 | seed 0 / 1 / 2 | 均值 ± 标准差 |
|---|---|---|---|
| Push-T | T0 | 0.54 / 0.54 / 0.48 | 0.52 ± 0.03 |
| Push-T | T2 | 0.10 / 0.10 / 0.08 | 0.09 ± 0.01 |
| Push-T | T1 | 0.22 | — |
| Push-T | T3 | 0.50 | — |
| Wall | T0 (e6) | 0.78 | — |
| Wall | T2 (e6) | 0.86 | — |

作者 Push-T checkpoint（全量数据 × 100 epochs）在同样设置下第 1 次迭代就是 0.90（experiments.md 2026-11-08）。Push-T 上 planning 成功率与 h20 位置误差同序：T0 ≈ T3 > T1 > T2；塌缩的 T2/T1 几乎不能规划。Wall 上 T2 不比 T0 差（T2 在 Wall 没塌缩，eval_tables Wall 表）。

## 动作敏感度随 horizon（E0+T0 vs E2+T0，各 3 seeds；fig6_action_sens_horizon.png，2026-11-17）
值 = 每个 seed 在该集合上的逐轨迹均值，再对 3 个 seed 取 mean ± std（括号内为逐 seed）。h1 恒为 0：产生第 1 帧的动作属于共享的上下文，
只有从第 n_ctx 帧起的动作被换掉，所以 h1 不含信息。valid 划分只有 14 条 rollout 够 20 步（最长 167 原始步），没有 h40。

| 集合 | 变体 | h2 | h5 | h10 | h20 | h40 |
|---|---|---|---|---|---|---|
| held-out（train idx ≥ 1000，n50） | E0+T0 | 0.067 ± 0.027 | 0.147 ± 0.085 (0.13/0.24/0.07) | 0.177 ± 0.050 (0.23/0.13/0.18) | 0.82 ± 0.83 (1.72/0.09/0.66) | 1.43 ± 1.11 |
| held-out | E2+T0 | 0.075 ± 0.034 | 0.131 ± 0.024 (0.15/0.13/0.11) | 0.084 ± 0.035 (0.07/0.06/0.12) | 0.049 ± 0.010 (0.05/0.04/0.06) | 0.10 ± 0.03 |
| valid（n14） | E0+T0 | 0.147 ± 0.007 | 0.350 ± 0.020 (0.36/0.36/0.33) | 0.615 ± 0.020 (0.63/0.59/0.62) | 0.99 ± 0.10 (0.89/0.99/1.10) | — |
| valid | E2+T0 | 0.141 ± 0.009 | 0.329 ± 0.027 (0.30/0.36/0.33) | 0.620 ± 0.055 (0.64/0.66/0.56) | 1.00 ± 0.13 (1.12/1.02/0.85) | — |

读法：(1) h2–h5 两个集合上 E0 与 E2 都重合；(2) valid 上两者整条曲线重合，h20 都到 1.0 且 seed 间稳定（± 0.1）；(3) held-out 上 E2 从第 8 步起
平在 0.05–0.1，三个 seed 很紧（± 0.01），而 E0 在第 10 步后升到 1 以上且 seed 间差 20 倍（0.09–1.7）——E0 的 held-out 值由少数预测发散
（预测的分叉大于真实分叉）的轨迹主导。所以 E2+T0 的 h20 低值不是随 horizon 单调褪色（valid 上它随 horizon 上升到 1），而是 held-out 集合特有的；
held-out 的 h20 动作敏感度不能用来区分 E0 和 E2。两个集合的轨迹分布不同（held-out 要求 ≥ 211 原始步，valid 的 rollout 都 ≤ 167 步）。
