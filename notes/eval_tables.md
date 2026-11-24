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
*Annotation 2026-11-17 (RQ1 step 1, experiments.md): the step-9 crossing is a property of the evaluation set, not of the runs — all 50 trajectories are replays of one scene (idx 2929–2978 = scene 29) in which the T block starts moving at step 8; every under-trained predictor crosses τ one step later. The divergence-step column therefore carries no information about the variants. Scene-level results with a copy-last-frame baseline are in the RQ1 section at the end.*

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
| Push-T | 作者公开 checkpoint，参数更新 123 858 次（本文 61 929 的 2 倍；看过的样本数不可从 payload 确定） | – | 参数更新 123 858 次 | – | train-heldout h40 n50；valid h20 n14 | latest |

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

作者 Push-T checkpoint（作者公开 checkpoint，参数更新 123 858 次（本文 61 929 的 2 倍；看过的样本数不可从 payload 确定））在同样设置下第 1 次迭代就是 0.90（experiments.md 2026-11-08）。Push-T 上 planning 成功率与 h20 位置误差同序：T0 ≈ T3 > T1 > T2；塌缩的 T2/T1 几乎不能规划。Wall 上 T2 不比 T0 差（T2 在 Wall 没塌缩，eval_tables Wall 表）。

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

## RQ1（11-17，扩大 eval 集 + baseline-relative）
Branch `rq1-eval`; `python -m rswm.eval.rq1_report` → `outputs/figures/rq1/` (fig_curves_h20/h40, fig_skill_horizon_h20/h40, fig_forest, fig_cross_env, rq1_tables.md; step-1 diagnosis diag1–3). Epoch 10 (e6 for Wall) for every run; nothing re-trained (PointMaze probe fitted on 400 train-split trajectories, val pos err 0.032 env units, R² 0.999).

**Eval sets.** `pusht_noise/train` = 185 scenes × 101 noisy replays (contiguous index; same episode length inside a scene) — the old
held-out set (idx 2929–2978, "n50") is 50 replays of scene 29 (step-1 diagnosis). New sets (`configs/eval_sets/`, idx ≥ 1010 so no
training scene leaks in): **h20 = 108 scenes × 2 replays = 216 trajectories** (every scene with ≥ 111 raw steps; replays 0 and 50),
**h40 = all 202 trajectories with ≥ 211 raw steps = scenes 29 + 160 × 101 replays**. Cross-env: Wall valid split (192 trajectories,
h9 = max for 50-step episodes with 1 context frame), PointMaze valid split (200 trajectories, h17 = max for 100-step episodes with
3 context frames), Push-T h20/h40 as above (h40 = max for the longest episodes; 2 scenes only).

**Metrics.** copy-last = the last true context frame (latent / true state) as the prediction for every step. `latent ratio` = per-trajectory
latent MSE(model) / MSE(copy-last) (same encoder, so E0 and E2 are comparable through their own baselines); `latent_gain` = baseline − model
(curves). `skill_h` = first step with model ≥ baseline (never = within the horizon the model always beats copying; mean counts never as
T + 1). Stats: seeds averaged per trajectory first, then paired Δ per trajectory, 95 % CI from 10 000 bootstrap resamples of **scenes** (h20 set).
The h40 set has 2 scenes, so its CI is a trajectory-level bootstrap over replays and is **not** a scene-level CI (per-scene means listed).

**Per seed, h20 set (h20 pos px; action sens h20; latent skill never):** T0 77.8 / 71.6 / 72.9 (0.71 / 0.82 / 0.96; 73 / 70 / 71 %);
T2 76.4 / 81.1 / 88.3 (0.28 / 0.36 / 0.33); E2+T0 68.2 / 92.5 / 75.3 (0.70 / 0.68 / 0.61); E2+T3 83.4 / 64.3 / 61.0 (0.63 / 0.82 / 0.67).
**h40 set (h20 / h40 px):** T0 58.9/81.4, 90.5/117.5, 68.7/97.3; T2 159/217, 149/186, 123/149; E2+T0 66/91, 93/126, 80/125; E2+T3 93/133, 103/130, 67/76.
Note the T0 seed spread: ± 3 px on 108 scenes vs 44/90/101 on the single old scene.


### h20 set: `scenes_h20_n216_elatest`, n = 216 trajectories from 108 scene(s); CI = 95 % bootstrap over scenes (10000 resamples)

| variant | seeds | latent MSE h1/5/10/20/40 | copy-last MSE | latent ratio h10/20/40 | pos err px h1/10/20/40 [95 % CI at h20] | copy-last pos | skill_h latent mean/median/never | skill_h pos mean/median/never | action sens h10/h20 |
|---|---|---|---|---|---|---|---|---|---|
| authors | 1 | 0.031 / 0.117 / 0.306 / 0.543 | 0.309 / 0.874 / 1.368 / 1.414 | 0.22 / 0.40 | 3.4 / 16.1 / 32.1 [28.0, 36.4] | 40.0 / 144.7 / 155.0 | 20.7 / 21 / 94% | 20.9 / 21 / 97% | 0.70 / 1.27 |
| T0 | 3 | 0.100 / 0.422 / 0.785 / 0.943 | 0.309 / 0.874 / 1.368 / 1.414 | 0.59 / 0.68 | 8.1 / 49.2 / 74.1 [68.3, 79.8] | 40.0 / 144.7 / 155.0 | 17.8 / 21 / 71% | 20.1 / 21 / 85% | 0.42 / 0.83 |
| T1 | 1 | 0.188 / 0.450 / 0.722 / 0.914 | 0.309 / 0.874 / 1.368 / 1.414 | 0.55 / 0.67 | 20.5 / 61.9 / 80.9 [73.6, 88.6] | 40.0 / 144.7 / 155.0 | 14.6 / 21 / 59% | 17.0 / 21 / 71% | 0.24 / 0.46 |
| T2 | 3 | 0.209 / 0.456 / 0.688 / 0.797 | 0.309 / 0.874 / 1.368 / 1.414 | 0.52 / 0.58 | 28.3 / 65.4 / 81.9 [74.9, 89.3] | 40.0 / 144.7 / 155.0 | 14.9 / 21 / 62% | 14.6 / 21 / 58% | 0.17 / 0.32 |
| T2-v2 | 1 | 0.192 / 0.464 / 0.733 / 0.888 | 0.309 / 0.874 / 1.368 / 1.414 | 0.55 / 0.65 | 26.7 / 64.5 / 84.1 [75.7, 92.9] | 40.0 / 144.7 / 155.0 | 15.8 / 21 / 64% | 15.7 / 21 / 61% | 0.24 / 0.43 |
| T3 | 1 | 0.107 / 0.443 / 0.810 / 0.919 | 0.309 / 0.874 / 1.368 / 1.414 | 0.61 / 0.66 | 9.1 / 50.0 / 71.2 [63.4, 79.2] | 40.0 / 144.7 / 155.0 | 17.9 / 21 / 74% | 19.8 / 21 / 83% | 0.36 / 0.66 |
| E2+T0 | 3 | 0.098 / 0.415 / 0.789 / 0.966 | 0.311 / 0.886 / 1.381 / 1.425 | 0.58 / 0.70 | 10.8 / 51.6 / 78.6 [73.1, 84.5] | 40.0 / 144.7 / 155.0 | 18.6 / 21 / 76% | 19.7 / 21 / 83% | 0.37 / 0.66 |
| E2+T3 | 3 | 0.103 / 0.413 / 0.764 / 0.906 | 0.314 / 0.894 / 1.391 / 1.432 | 0.56 / 0.65 | 10.9 / 48.7 / 69.6 [64.1, 75.1] | 40.0 / 144.7 / 155.0 | 18.9 / 21 / 77% | 19.9 / 21 / 85% | 0.37 / 0.71 |
| transfer(E2+T3)+T0 | 1 | 0.109 / 0.434 / 0.801 / 0.880 | 0.314 / 0.895 / 1.392 / 1.434 | 0.58 / 0.62 | 11.4 / 52.1 / 72.3 [65.7, 79.1] | 40.0 / 144.7 / 155.0 | 19.4 / 21 / 86% | 19.6 / 21 / 85% | 0.34 / 0.62 |

Paired Δ (A − B, per trajectory after averaging seeds; negative = A better; 95 % CI over scenes):

| A − B | seeds A/B | metric | h | Δ [95 % CI] | A mean | B mean |
|---|---|---|---|---|---|---|
| T0 − authors | 3/1 | state_pos | 10 | +33.12 [+28.69, +37.70] | 49.17 | 16.05 |
| T0 − authors | 3/1 | state_pos | 20 | +42.01 [+35.38, +48.52] | 74.07 | 32.05 |
| T0 − authors | 3/1 | latent_ratio | 10 | +0.36 [+0.33, +0.40] | 0.59 | 0.22 |
| T0 − authors | 3/1 | latent_ratio | 20 | +0.28 [+0.22, +0.34] | 0.68 | 0.40 |
| T0 − authors | 3/1 | skill_horizon_pos | 20 | -0.85 [-1.21, -0.53] | 20.10 | 20.95 |
| T0 − authors | 3/1 | skill_horizon_latent | 20 | -2.89 [-3.83, -2.01] | 17.79 | 20.69 |
| T3 − T0 | 1/3 | state_pos | 10 | +0.81 [-2.88, +4.56] | 49.98 | 49.17 |
| T3 − T0 | 1/3 | state_pos | 20 | -2.83 [-8.77, +3.09] | 71.24 | 74.07 |
| T3 − T0 | 1/3 | latent_ratio | 10 | +0.02 [-0.01, +0.05] | 0.61 | 0.59 |
| T3 − T0 | 1/3 | latent_ratio | 20 | -0.02 [-0.07, +0.02] | 0.66 | 0.68 |
| T3 − T0 | 1/3 | skill_horizon_pos | 20 | -0.27 [-0.83, +0.23] | 19.82 | 20.10 |
| T3 − T0 | 1/3 | skill_horizon_latent | 20 | +0.11 [-0.69, +0.90] | 17.91 | 17.79 |
| T1 − T0 | 1/3 | state_pos | 10 | +12.74 [+8.00, +17.70] | 61.91 | 49.17 |
| T1 − T0 | 1/3 | state_pos | 20 | +6.80 [+0.31, +14.18] | 80.87 | 74.07 |
| T1 − T0 | 1/3 | latent_ratio | 10 | -0.03 [-0.07, +0.01] | 0.55 | 0.59 |
| T1 − T0 | 1/3 | latent_ratio | 20 | -0.01 [-0.07, +0.05] | 0.67 | 0.68 |
| T1 − T0 | 1/3 | skill_horizon_pos | 20 | -3.12 [-4.37, -1.95] | 16.97 | 20.10 |
| T1 − T0 | 1/3 | skill_horizon_latent | 20 | -3.18 [-4.47, -1.96] | 14.62 | 17.79 |
| T2 − T0 | 3/3 | state_pos | 10 | +16.24 [+11.92, +20.88] | 65.41 | 49.17 |
| T2 − T0 | 3/3 | state_pos | 20 | +7.86 [+1.80, +14.30] | 81.93 | 74.07 |
| T2 − T0 | 3/3 | latent_ratio | 10 | -0.07 [-0.10, -0.04] | 0.52 | 0.59 |
| T2 − T0 | 3/3 | latent_ratio | 20 | -0.11 [-0.15, -0.06] | 0.58 | 0.68 |
| T2 − T0 | 3/3 | skill_horizon_pos | 20 | -5.50 [-6.70, -4.33] | 14.60 | 20.10 |
| T2 − T0 | 3/3 | skill_horizon_latent | 20 | -2.87 [-4.09, -1.71] | 14.92 | 17.79 |
| T2-v2 − T0 | 1/3 | state_pos | 10 | +15.29 [+9.95, +20.92] | 64.46 | 49.17 |
| T2-v2 − T0 | 1/3 | state_pos | 20 | +10.00 [+2.26, +18.19] | 84.07 | 74.07 |
| T2-v2 − T0 | 1/3 | latent_ratio | 10 | -0.04 [-0.08, +0.00] | 0.55 | 0.59 |
| T2-v2 − T0 | 1/3 | latent_ratio | 20 | -0.04 [-0.09, +0.02] | 0.65 | 0.68 |
| T2-v2 − T0 | 1/3 | skill_horizon_pos | 20 | -4.37 [-5.82, -3.00] | 15.73 | 20.10 |
| T2-v2 − T0 | 1/3 | skill_horizon_latent | 20 | -2.02 [-3.22, -0.89] | 15.77 | 17.79 |
| E2+T0 − T0 | 3/3 | state_pos | 10 | +2.41 [-0.31, +5.33] | 51.58 | 49.17 |
| E2+T0 − T0 | 3/3 | state_pos | 20 | +4.58 [+0.69, +8.41] | 78.65 | 74.07 |
| E2+T0 − T0 | 3/3 | latent_ratio | 10 | -0.01 [-0.03, +0.02] | 0.58 | 0.59 |
| E2+T0 − T0 | 3/3 | latent_ratio | 20 | +0.01 [-0.02, +0.04] | 0.70 | 0.68 |
| E2+T0 − T0 | 3/3 | skill_horizon_pos | 20 | -0.43 [-0.98, +0.04] | 19.67 | 20.10 |
| E2+T0 − T0 | 3/3 | skill_horizon_latent | 20 | +0.78 [+0.27, +1.31] | 18.58 | 17.79 |
| E2+T3 − T3 | 3/1 | state_pos | 10 | -1.23 [-4.63, +2.20] | 48.75 | 49.98 |
| E2+T3 − T3 | 3/1 | state_pos | 20 | -1.65 [-7.52, +4.22] | 69.59 | 71.24 |
| E2+T3 − T3 | 3/1 | latent_ratio | 10 | -0.05 [-0.08, -0.03] | 0.56 | 0.61 |
| E2+T3 − T3 | 3/1 | latent_ratio | 20 | -0.01 [-0.05, +0.02] | 0.65 | 0.66 |
| E2+T3 − T3 | 3/1 | skill_horizon_pos | 20 | +0.10 [-0.49, +0.67] | 19.93 | 19.82 |
| E2+T3 − T3 | 3/1 | skill_horizon_latent | 20 | +0.94 [+0.20, +1.74] | 18.85 | 17.91 |
| transfer(E2+T3)+T0 − T0 | 1/3 | state_pos | 10 | +2.94 [-0.10, +6.16] | 52.11 | 49.17 |
| transfer(E2+T3)+T0 − T0 | 1/3 | state_pos | 20 | -1.74 [-6.29, +2.95] | 72.33 | 74.07 |
| transfer(E2+T3)+T0 − T0 | 1/3 | latent_ratio | 10 | -0.00 [-0.03, +0.02] | 0.58 | 0.59 |
| transfer(E2+T3)+T0 − T0 | 1/3 | latent_ratio | 20 | -0.06 [-0.10, -0.03] | 0.62 | 0.68 |
| transfer(E2+T3)+T0 − T0 | 1/3 | skill_horizon_pos | 20 | -0.53 [-1.20, +0.05] | 19.56 | 20.10 |
| transfer(E2+T3)+T0 − T0 | 1/3 | skill_horizon_latent | 20 | +1.63 [+0.86, +2.47] | 19.43 | 17.79 |

### h40 set: `scenes_h40_n202_elatest`, n = 202 trajectories from 2 scene(s); CI = 95 % bootstrap over trajectories (10000 resamples)

| variant | seeds | latent MSE h1/5/10/20/40 | copy-last MSE | latent ratio h10/20/40 | pos err px h1/10/20/40 [95 % CI at h20] | copy-last pos | skill_h latent mean/median/never | skill_h pos mean/median/never | action sens h10/h20 |
|---|---|---|---|---|---|---|---|---|---|
| authors | 1 | 0.034 / 0.066 / 0.158 / 0.469 / 0.905 | 0.288 / 0.321 / 0.927 / 1.216 / 1.477 | 0.18 / 0.41 / 0.61 | 3.1 / 13.3 / 27.7 / 52.5 [24.8, 30.8] | 44.0 / 130.3 / 151.0 / 141.2 | 38.6 / 41 / 86% | 40.2 / 41 / 93% | 0.81 / 0.79 |
| T0 | 3 | 0.087 / 0.188 / 0.642 / 1.046 / 1.233 | 0.288 / 0.321 / 0.927 / 1.216 / 1.477 | 0.69 / 0.85 / 0.87 | 9.4 / 33.9 / 72.7 / 98.7 [70.5, 74.9] | 44.0 / 130.3 / 151.0 / 141.2 | 17.1 / 13 / 16% | 36.3 / 38 / 48% | 0.38 / 0.57 |
| T1 | 1 | 0.178 / 0.293 / 0.411 / 0.808 / 0.783 | 0.288 / 0.321 / 0.927 / 1.216 / 1.477 | 0.45 / 0.65 / 0.57 | 31.4 / 41.8 / 72.8 / 63.1 [68.4, 77.3] | 44.0 / 130.3 / 151.0 / 141.2 | 20.0 / 6 / 42% | 38.4 / 41 / 87% | 0.14 / 0.14 |
| T2 | 3 | 0.193 / 0.310 / 0.683 / 1.216 / 1.362 | 0.288 / 0.321 / 0.927 / 1.216 / 1.477 | 0.74 / 1.00 / 0.94 | 47.1 / 81.2 / 143.6 / 183.8 [141.0, 146.0] | 44.0 / 130.3 / 151.0 / 141.2 | 12.9 / 6 / 4% | 10.2 / 8 / 0% | 0.04 / 0.04 |
| T2-v2 | 1 | 0.180 / 0.266 / 0.823 / 1.394 / 1.592 | 0.288 / 0.321 / 0.927 / 1.216 / 1.477 | 0.87 / 1.13 / 1.15 | 51.5 / 76.8 / 133.1 / 168.2 [129.0, 137.0] | 44.0 / 130.3 / 151.0 / 141.2 | 8.1 / 6 / 0% | 7.5 / 1 / 0% | 0.20 / 0.27 |
| T3 | 1 | 0.087 / 0.203 / 0.581 / 0.841 / 0.940 | 0.288 / 0.321 / 0.927 / 1.216 / 1.477 | 0.63 / 0.71 / 0.62 | 10.6 / 38.5 / 83.3 / 113.3 [77.9, 88.6] | 44.0 / 130.3 / 151.0 / 141.2 | 22.5 / 14 / 46% | 31.6 / 38 / 48% | 0.25 / 0.27 |
| E2+T0 | 3 | 0.082 / 0.150 / 0.578 / 1.139 / 1.209 | 0.290 / 0.329 / 0.939 / 1.231 / 1.489 | 0.61 / 0.90 / 0.86 | 8.3 / 31.2 / 79.6 / 113.7 [76.0, 83.3] | 44.0 / 130.3 / 151.0 / 141.2 | 24.0 / 18 / 29% | 36.8 / 38 / 40% | 0.23 / 0.22 |
| E2+T3 | 3 | 0.098 / 0.173 / 0.576 / 1.172 / 1.270 | 0.294 / 0.335 / 0.946 / 1.239 / 1.498 | 0.61 / 0.94 / 0.90 | 9.8 / 44.0 / 87.7 / 112.8 [85.7, 89.7] | 44.0 / 130.3 / 151.0 / 141.2 | 20.4 / 18 / 20% | 33.4 / 38 / 36% | 0.34 / 0.32 |
| transfer(E2+T3)+T0 | 1 | 0.083 / 0.174 / 0.684 / 1.092 / 1.213 | 0.294 / 0.336 / 0.946 / 1.240 / 1.498 | 0.71 / 0.88 / 0.83 | 8.0 / 36.3 / 83.0 / 116.1 [80.9, 85.1] | 44.0 / 130.3 / 151.0 / 141.2 | 22.2 / 18 / 19% | 36.8 / 38 / 30% | 0.24 / 0.17 |

Per-scene mean probe position error (px) at h20 / h40 (scenes 29, 160); the trajectory-level CI above ignores this spread:

- authors: scene 29: 21.0 / 51.6; scene 160: 34.4 / 53.4
- T0: scene 29: 79.8 / 102.4; scene 160: 65.6 / 95.1
- T1: scene 29: 99.9 / 86.4; scene 160: 45.7 / 39.8
- T2: scene 29: 139.5 / 162.7; scene 160: 147.7 / 204.9
- T2-v2: scene 29: 151.9 / 173.9; scene 160: 114.2 / 162.5
- T3: scene 29: 50.7 / 59.3; scene 160: 115.9 / 167.3
- E2+T0: scene 29: 102.7 / 131.9; scene 160: 56.5 / 95.5
- E2+T3: scene 29: 93.9 / 112.4; scene 160: 81.5 / 113.3
- transfer(E2+T3)+T0: scene 29: 84.6 / 106.4; scene 160: 81.5 / 125.8

Paired Δ (A − B, per trajectory after averaging seeds; negative = A better; 95 % CI over trajectories):

| A − B | seeds A/B | metric | h | Δ [95 % CI] | A mean | B mean |
|---|---|---|---|---|---|---|
| T0 − authors | 3/1 | state_pos | 10 | +20.66 [+19.90, +21.41] | 33.95 | 13.29 |
| T0 − authors | 3/1 | state_pos | 20 | +45.02 [+41.53, +48.46] | 72.70 | 27.68 |
| T0 − authors | 3/1 | state_pos | 40 | +46.25 [+41.61, +50.73] | 98.73 | 52.48 |
| T0 − authors | 3/1 | latent_ratio | 10 | +0.51 [+0.49, +0.53] | 0.69 | 0.18 |
| T0 − authors | 3/1 | latent_ratio | 20 | +0.44 [+0.40, +0.48] | 0.85 | 0.41 |
| T0 − authors | 3/1 | latent_ratio | 40 | +0.26 [+0.21, +0.31] | 0.87 | 0.61 |
| T0 − authors | 3/1 | skill_horizon_pos | 40 | -3.97 [-4.45, -3.52] | 36.26 | 40.23 |
| T0 − authors | 3/1 | skill_horizon_latent | 40 | -21.51 [-22.98, -19.94] | 17.14 | 38.64 |
| T3 − T0 | 1/3 | state_pos | 10 | +4.55 [+2.88, +6.20] | 38.50 | 33.95 |
| T3 − T0 | 1/3 | state_pos | 20 | +10.62 [+4.34, +16.84] | 83.31 | 72.70 |
| T3 − T0 | 1/3 | state_pos | 40 | +14.57 [+4.93, +23.90] | 113.30 | 98.73 |
| T3 − T0 | 1/3 | latent_ratio | 10 | -0.06 [-0.08, -0.04] | 0.63 | 0.69 |
| T3 − T0 | 1/3 | latent_ratio | 20 | -0.14 [-0.17, -0.11] | 0.71 | 0.85 |
| T3 − T0 | 1/3 | latent_ratio | 40 | -0.26 [-0.31, -0.21] | 0.62 | 0.87 |
| T3 − T0 | 1/3 | skill_horizon_pos | 40 | -4.69 [-5.98, -3.41] | 31.56 | 36.26 |
| T3 − T0 | 1/3 | skill_horizon_latent | 40 | +5.38 [+3.29, +7.48] | 22.52 | 17.14 |
| T1 − T0 | 1/3 | state_pos | 10 | +7.90 [+4.43, +11.42] | 41.84 | 33.95 |
| T1 − T0 | 1/3 | state_pos | 20 | +0.11 [-3.45, +3.74] | 72.81 | 72.70 |
| T1 − T0 | 1/3 | state_pos | 40 | -35.65 [-40.13, -30.94] | 63.08 | 98.73 |
| T1 − T0 | 1/3 | latent_ratio | 10 | -0.24 [-0.27, -0.21] | 0.45 | 0.69 |
| T1 − T0 | 1/3 | latent_ratio | 20 | -0.19 [-0.21, -0.17] | 0.65 | 0.85 |
| T1 − T0 | 1/3 | latent_ratio | 40 | -0.30 [-0.33, -0.27] | 0.57 | 0.87 |
| T1 − T0 | 1/3 | skill_horizon_pos | 40 | +2.15 [+1.20, +2.97] | 38.41 | 36.26 |
| T1 − T0 | 1/3 | skill_horizon_latent | 40 | +2.89 [+0.58, +5.22] | 20.03 | 17.14 |
| T2 − T0 | 3/3 | state_pos | 10 | +47.24 [+45.62, +48.85] | 81.19 | 33.95 |
| T2 − T0 | 3/3 | state_pos | 20 | +70.90 [+67.74, +74.01] | 143.59 | 72.70 |
| T2 − T0 | 3/3 | state_pos | 40 | +85.09 [+80.21, +89.88] | 183.82 | 98.73 |
| T2 − T0 | 3/3 | latent_ratio | 10 | +0.05 [+0.03, +0.06] | 0.74 | 0.69 |
| T2 − T0 | 3/3 | latent_ratio | 20 | +0.15 [+0.13, +0.18] | 1.00 | 0.85 |
| T2 − T0 | 3/3 | latent_ratio | 40 | +0.07 [+0.05, +0.09] | 0.94 | 0.87 |
| T2 − T0 | 3/3 | skill_horizon_pos | 40 | -26.07 [-27.15, -24.95] | 10.19 | 36.26 |
| T2 − T0 | 3/3 | skill_horizon_latent | 40 | -4.26 [-5.65, -2.95] | 12.87 | 17.14 |
| T2-v2 − T0 | 1/3 | state_pos | 10 | +42.82 [+39.65, +46.09] | 76.77 | 33.95 |
| T2-v2 − T0 | 1/3 | state_pos | 20 | +60.36 [+56.40, +64.09] | 133.06 | 72.70 |
| T2-v2 − T0 | 1/3 | state_pos | 40 | +69.50 [+65.10, +73.75] | 168.24 | 98.73 |
| T2-v2 − T0 | 1/3 | latent_ratio | 10 | +0.18 [+0.13, +0.22] | 0.87 | 0.69 |
| T2-v2 − T0 | 1/3 | latent_ratio | 20 | +0.28 [+0.25, +0.31] | 1.13 | 0.85 |
| T2-v2 − T0 | 1/3 | latent_ratio | 40 | +0.28 [+0.24, +0.33] | 1.15 | 0.87 |
| T2-v2 − T0 | 1/3 | skill_horizon_pos | 40 | -28.72 [-29.90, -27.50] | 7.54 | 36.26 |
| T2-v2 − T0 | 1/3 | skill_horizon_latent | 40 | -9.02 [-10.04, -8.02] | 8.12 | 17.14 |
| E2+T0 − T0 | 3/3 | state_pos | 10 | -2.80 [-3.91, -1.67] | 31.15 | 33.95 |
| E2+T0 − T0 | 3/3 | state_pos | 20 | +6.92 [+4.22, +9.74] | 79.62 | 72.70 |
| E2+T0 − T0 | 3/3 | state_pos | 40 | +14.98 [+11.95, +17.99] | 113.71 | 98.73 |
| E2+T0 − T0 | 3/3 | latent_ratio | 10 | -0.08 [-0.10, -0.07] | 0.61 | 0.69 |
| E2+T0 − T0 | 3/3 | latent_ratio | 20 | +0.05 [+0.03, +0.07] | 0.90 | 0.85 |
| E2+T0 − T0 | 3/3 | latent_ratio | 40 | -0.02 [-0.03, +0.00] | 0.86 | 0.87 |
| E2+T0 − T0 | 3/3 | skill_horizon_pos | 40 | +0.50 [-0.09, +1.07] | 36.75 | 36.26 |
| E2+T0 − T0 | 3/3 | skill_horizon_latent | 40 | +6.91 [+5.22, +8.60] | 24.05 | 17.14 |
| E2+T3 − T3 | 3/1 | state_pos | 10 | +5.49 [+3.11, +7.92] | 43.99 | 38.50 |
| E2+T3 − T3 | 3/1 | state_pos | 20 | +4.35 [-1.72, +10.60] | 87.66 | 83.31 |
| E2+T3 − T3 | 3/1 | state_pos | 40 | -0.45 [-9.11, +8.43] | 112.84 | 113.30 |
| E2+T3 − T3 | 3/1 | latent_ratio | 10 | -0.02 [-0.04, -0.01] | 0.61 | 0.63 |
| E2+T3 − T3 | 3/1 | latent_ratio | 20 | +0.23 [+0.20, +0.26] | 0.94 | 0.71 |
| E2+T3 − T3 | 3/1 | latent_ratio | 40 | +0.28 [+0.22, +0.35] | 0.90 | 0.62 |
| E2+T3 − T3 | 3/1 | skill_horizon_pos | 40 | +1.82 [+0.83, +2.82] | 33.39 | 31.56 |
| E2+T3 − T3 | 3/1 | skill_horizon_latent | 40 | -2.08 [-4.57, +0.37] | 20.44 | 22.52 |
| transfer(E2+T3)+T0 − T0 | 1/3 | state_pos | 10 | +2.31 [+1.33, +3.25] | 36.26 | 33.95 |
| transfer(E2+T3)+T0 − T0 | 1/3 | state_pos | 20 | +10.34 [+8.30, +12.36] | 83.04 | 72.70 |
| transfer(E2+T3)+T0 − T0 | 1/3 | state_pos | 40 | +17.33 [+13.69, +20.87] | 116.06 | 98.73 |
| transfer(E2+T3)+T0 − T0 | 1/3 | latent_ratio | 10 | +0.02 [+0.00, +0.04] | 0.71 | 0.69 |
| transfer(E2+T3)+T0 − T0 | 1/3 | latent_ratio | 20 | +0.03 [+0.01, +0.06] | 0.88 | 0.85 |
| transfer(E2+T3)+T0 − T0 | 1/3 | latent_ratio | 40 | -0.04 [-0.07, -0.01] | 0.83 | 0.87 |
| transfer(E2+T3)+T0 − T0 | 1/3 | skill_horizon_pos | 40 | +0.59 [+0.08, +1.11] | 36.85 | 36.26 |
| transfer(E2+T3)+T0 − T0 | 1/3 | skill_horizon_latent | 40 | +5.07 [+3.21, +6.94] | 22.21 | 17.14 |

### Cross-environment (authors' checkpoints; our Wall runs on the same Wall set)

| eval | n | T | latent MSE h1/5/10/20/T | latent ratio | pos err | copy-last pos | skill_h latent mean/median/never | skill_h pos | 
|---|---|---|---|---|---|---|---|---|
| Push-T (authors, 108 scenes, h20) | 216 | 20 | 0.031 / 0.117 / 0.306 / 0.543 / 0.543 | 0.11 / 0.15 / 0.22 / 0.40 / 0.40 | 3.4 / 8.0 / 16.1 / 32.1 / 32.1 | 40.0 / 110.3 / 144.7 / 155.0 / 155.0 | 20.7 / 21 / 94% | 20.9 / 21 / 97% |
| Push-T (authors, 2 scenes, h40) | 202 | 40 | 0.034 / 0.066 / 0.158 / 0.469 / 0.905 | 0.12 / 0.25 / 0.18 / 0.41 / 0.61 | 3.1 / 6.7 / 13.3 / 27.7 / 52.5 | 44.0 / 114.5 / 130.3 / 151.0 / 141.2 | 38.6 / 41 / 86% | 40.2 / 41 / 93% |
| Wall (authors, valid, h9) | 192 | 9 | 0.015 / 0.038 / 0.060 / 0.060 | 0.05 / 0.08 / 0.13 / 0.13 | 5.2 / 8.5 / 11.4 / 11.4 | 4.1 / 11.4 / 14.8 / 14.8 | 9.8 / 10 / 94% | 3.3 / 1 / 18% |
| PointMaze (authors, valid, h17) | 200 | 17 | 0.007 / 0.045 / 0.087 / 0.107 / 0.107 | 0.14 / 0.81 / 0.73 / 0.75 / 0.75 | 0.1 / 0.2 / 0.5 / 0.7 / 0.7 | 0.5 / 1.3 / 1.6 / 1.8 / 1.8 | 12.1 / 13 / 34% | 13.4 / 18 / 50% |
| Wall (ours T0 e6) | 192 | 9 | 0.032 / 0.096 / 0.121 / 0.121 | 0.11 / 0.23 / 0.30 / 0.30 | 5.4 / 8.1 / 10.5 / 10.5 | 4.1 / 11.4 / 14.8 / 14.8 | 9.5 / 10 / 89% | 3.1 / 1 / 16% |
| Wall (ours T2 e6) | 192 | 9 | 0.065 / 0.106 / 0.134 / 0.134 | 0.24 / 0.33 / 0.33 / 0.33 | 5.1 / 8.5 / 11.1 / 11.1 | 4.1 / 11.4 / 14.8 / 14.8 | 9.5 / 10 / 90% | 3.1 / 1 / 16% |
**Reading (Push-T, h20 scene set).** (1) Authors vs ours: T0 − authors = +42 px [+35, +49] at h20, +33 [+29, +38] at h10; the authors'
model stays below copy-last on 94 % (latent) / 97 % (position) of trajectories, T0 on 71 / 85 %. (2) T3 ≈ T0: −2.8 px [−8.8, +3.1]
(the old "45 vs 78 px" was scene 29 only; on the h40 set T3 is 51 px on scene 29 and 116 px on scene 160). (3) T1, T2, T2-v2 are worse
than T0 at h10 (+13 / +16 / +15 px, CIs exclude 0) and at h20 (+7 / +8 / +10 px, CIs exclude 0), with h1 20–28 px vs 8 px = the
collapse; their **latent** ratio is lower than T0's (T2 − T0 = −0.11 [−0.15, −0.06]) — a blurred mean latent is closer in MSE than a sharp
wrong one, so the latent skill horizon rewards collapse (T1 "never" 59 %) while the position skill horizon punishes it (T2 median 21 but
58 % never vs T0 85 %; Δ skill_h pos T2 − T0 = −5.5 steps [−6.7, −4.3]). (4) E2+T0 − T0 = +4.6 px [+0.7, +8.4] at h20 (+2.4 [−0.3, +5.3] at
h10), latent ratio Δ +0.01 [−0.02, +0.04]: the trainable bypass does not reduce error accumulation (H5 as before, now with a CI).
(5) E2+T3 − T3 = −1.7 px [−7.5, +4.2]; transfer − T0 = −1.7 [−6.3, +3.0]: no difference. (6) Action sensitivity on the scene set is
stable across seeds (T0 0.71–0.96 at h20) — the 20× seed spread of the old set (0.09–1.7) was a scene-29 effect, like the divergence step.
**h40 set (2 scenes):** the same ordering except T1 (63 px at h40 < T0 99 px) because T1 predicts the mean and this scene set returns
to the goal pose (step-1 diagnosis); T3 is 113 px vs T0 99 — scene 160 is hard for T3. Treat every h40 CI as "within these two scenes".

**Cross-environment (authors' checkpoints).** Push-T: latent MSE 0.03 → 0.31 → 0.54 → 0.91 (h1/10/20/40; super-linear up to the
contact onset, then ≈ linear, no plateau), latent ratio 0.22 → 0.40 → 0.61, position 16 → 32 → 53 px vs copy-last 145 → 155 → 141 px;
skill_h never 94 % (h20) / 86 % (h40). Wall: latent MSE 0.015 → 0.038 → 0.060 (h1/5/9), ratio 0.05 → 0.13, plateau-like, never 94 %;
position 5 → 11 px vs copy-last 4 → 15 px, the probe floor (5.3 px) is above copy-last at h1, so `skill_h pos` is meaningless there
(never 18 %). PointMaze: latent MSE 0.007 → 0.045 → 0.087 → 0.107 (h1/5/10/17), concave/plateau; but copy-last is only 0.10 → 0.17 (the
ball is a few pixels in a static maze), so the ratio is 0.73–0.81 from h5 on and the latent skill horizon is "never" for only 34 % —
in position the model is clearly better (0.7 vs 1.8 units, never 50 %). Our Wall T0/T2 e6 on the same set: ratio 0.11 → 0.30 and
0.24 → 0.33, never 89 / 90 %, positions 10.5 / 11.1 px at h9 vs authors 11.4 (all at the probe floor).

## 主实验 E0-T0 vs E2-T0（11-18，全量 train split，32 920 步，valid 滑动起点，场景级统计，单 seed）
Setup: whole Push-T train split (185 scenes × 101 replays), 32 920 steps × batch 32 (≈ 0.54 epoch), identical batch sequence and
identical predictor / decoder init for both runs (patches.md #10); E2 = `e2_dino_ctrl` with ρ = 0.1; seed 0. Evaluation: valid split
(21 scenes, scene-disjoint from train), sliding starts every 10 raw steps (229 windows; n_scenes(t) = 21 up to t = 13, 19 at 15, 14 at
20), mean over scenes, 95 % bootstrap over scenes (10 000), Δ = E2 − E0 paired per scene. Probes: n* = 1600 train trajectories
(165 scenes, 20 scenes held out, all frames; learning curves below), E0 one probe (`probes/pusht_e0_n1600`), E2 one probe per
checkpoint on its own encoder. Source: `outputs/figures/e0_vs_e2/{step10973,step21947,}/e0e2_tables.md`, fig_curves / fig_delta /
fig_skill / fig_onset_contact; experiments.md 2026-11-17 22:10 → 2026-11-18 10:00.

**Probe learning curves** (held-out 20 scenes, position px; valid floor in brackets): E0 6.79 / 5.26 / 4.88 / 3.79 / 2.98 (2.94) at
100 / 200 / 400 / 800 / 1600; E2 @ step 10 973: 6.26 / 4.92 / 4.21 / 3.22 / 2.76 (2.78). Neither plateaus by 1600 (gain 800 → 1600:
0.81 / 0.46 px) → n* = 1600 = largest level for both. **Floors on valid (true latents, n* probes)**: E0 3.02 px; E2 2.58 / 2.50 / 2.50 px
at steps 10 973 / 21 947 / 32 920 (difference ≤ 0.5 px < 1 px → h1–h5 comparisons are not floor-limited).

**Probe position error on valid (px, scene mean [95 % CI]; authors' checkpoint on the same windows and the same E0 probe):**
| checkpoint | model | h1 (21) | h5 (21) | h10 (21) | h15 (19) | h20 (14) |
|---|---|---|---|---|---|---|
| step 10 973 (1/3) | E0 | 5.1 [4.7, 5.5] | 14.3 [12.6, 16.2] | 29.1 [24.5, 33.9] | 49.2 [41.3, 58.0] | 61.9 [50.9, 73.2] |
| | E2 (res 0.073) | 4.4 [4.0, 4.8] | 11.7 [10.4, 13.1] | 20.6 [16.7, 25.4] | 31.7 [23.4, 42.4] | 40.5 [27.2, 56.4] |
| | Δ E2 − E0 | −0.6 [−1.0, −0.3] | −2.6 [−3.8, −1.4] | −8.5 [−12.2, −5.2] | −17.5 [−25.7, −10.0] | −21.4 [−37.1, −6.9] |
| step 21 947 (2/3) | E0 | 4.4 [4.1, 4.8] | 13.5 [11.7, 15.4] | 24.7 [20.8, 29.0] | 41.8 [34.3, 49.8] | 53.5 [40.4, 71.1] |
| | E2 (res 0.060) | 4.0 [3.7, 4.4] | 9.7 [8.3, 11.5] | 20.2 [16.4, 24.4] | 32.7 [25.0, 41.7] | 47.3 [33.4, 63.3] |
| | Δ | −0.4 [−0.6, −0.1] | −3.8 [−5.3, −2.3] | −4.5 [−8.4, −0.8] | −9.1 [−16.8, −1.3] | −6.2 [−21.2, +8.9] |
| **step 32 920 (final)** | **E0** | 4.0 [3.7, 4.3] | 9.3 [8.0, 10.7] | 18.8 [14.9, 23.0] | 30.8 [23.1, 40.2] | 41.9 [31.5, 53.3] |
| | **E2 (res 0.056)** | 3.6 [3.3, 4.0] | 11.9 [10.4, 13.6] | 26.3 [21.9, 31.1] | 44.8 [35.2, 55.4] | 56.7 [43.9, 70.2] |
| | **Δ E2 − E0** | −0.4 [−0.6, −0.2] | +2.6 [+1.8, +3.3] | **+7.5 [+4.6, +10.7]** | +14.0 [+6.3, +24.0] | **+14.8 [+6.8, +23.1]** |
| authors' public checkpoint, 123 858 parameter updates (2× our 61 929; samples seen not determinable from the payload) | | 3.3 [3.0, 3.6] | 7.6 [6.8, 8.4] | 14.6 [11.7, 18.2] | 25.8 [17.4, 36.0] | 28.0 [18.4, 40.7] |

**Other metrics at the final checkpoint** (h5 / h10 / h20): latent MSE / copy-last ratio E0 0.21 / 0.29 / 0.48, E2 0.23 / 0.37 / 0.65,
authors 0.19 / 0.26 / 0.40; Δ ratio +0.02 [+0.00, +0.03] / +0.08 [+0.03, +0.12] / +0.17 [+0.06, +0.30]. Action sensitivity (foreign-scene
actions) E0 0.65 / 0.96 / 1.35, E2 0.64 / 0.90 / 1.62, authors 0.68 / 1.03 / 1.46; Δ −0.01 [−0.04, +0.01] / −0.06 [−0.11, −0.01] /
+0.28 [+0.02, +0.54]. Skill-horizon survival (fraction of windows still beating copy-last) at h10 / h20: position E0 0.99 / 1.00,
E2 1.00 / 0.97, authors 1.00 / 1.00; latent E0 0.96 / 0.94, E2 0.96 / 0.86, authors 0.97 / 1.00. E2 collapse monitor: residual 0.076 →
0.060 → 0.056, between-frame latent variance 0.434 → 0.425 → 0.419 (E0 0.406), h1 position always ≤ E0's → no collapse.

**Onset / contact analysis (final checkpoints, 101 windows with a block-motion onset, 21 scenes).** Position error at onset −1 / 0 /
+2 / +5 / +10 steps: E0 5.4 / 6.8 / 11.5 / 18.3 / 29.3 px, E2 6.3 / 7.9 / 14.9 / 23.5 / 36.9, authors 4.6 / 5.5 / 9.0 / 13.4 / 21.0.
Position-error growth per step, contact vs non-contact: E0 1.28 [0.96, 1.60] vs 0.69 [0.54, 0.85] (Δ +0.59 [+0.27, +0.94]); E2 2.78
[2.12, 3.52] vs 1.27 [1.08, 1.46] (Δ +1.51 [+0.82, +2.28]); authors 0.96 [0.64, 1.32] vs 0.56 [0.32, 0.79] (Δ +0.40 [−0.04, +0.84]).
Latent MSE growth contact / non-contact: E0 0.040 / 0.019, E2 0.055 / 0.025, authors 0.037 / 0.016 (all Δ CIs exclude 0).

**Reading.** (1) One seed, so every Δ is "this pair of runs". (2) At the full budget E2-T0 is worse than E0-T0 from h5 on (h10 +7.5 px
[+4.6, +10.7]; latent ratio +0.08 [+0.03, +0.12]), equal or slightly better at h1, and its latent survival drops after step 12. (3) The
ordering flipped during training: E2 led at 1/3 (−8.5 px at h10) and 2/3 (−4.5), then regressed in the last third (h10 20.2 → 26.3 px,
h20 47.3 → 56.7) while E0 kept improving (24.7 → 18.8, 53.5 → 41.9). The trainable bypass keeps moving the targets the predictor
regresses on (residual still changing), which is the natural suspect for the late regression; a second seed and a ρ sweep would be
needed to separate this from run-to-run variability. (4) Contact doubles the per-step error growth for every model; E2's contact-phase
growth is the largest (2.8 px/step), i.e. its extra error is concentrated in the pushing phases. (5) Full-data E0-T0 at 0.54 epoch is
still 4–14 px behind the authors' public checkpoint, 123 858 parameter updates (2× our 61 929; samples seen not determinable from the payload) (h10 18.8 vs 14.6; h20 41.9 vs 28.0).

**旧设置 E0-T0 vs 全量 E0-T0（valid，同一滑动起点流水线，同一 E0 probe n* = 1600；11-18 15:30 UTC 补测）.** 旧设置 = 前 1000 条
轨迹（场景 0–9）× 10 epoch，seeds 0/1/2，ckpt latest（epoch 10）；新 = 全量 32 920 步 seed 0。位置误差 px，场景均值 [场景 bootstrap 95 % CI]，
n_scenes 21/21/21/19/14（h1/5/10/15/20）。来源 `outputs/figures/e0_vs_e2/old_vs_new_tables.md`（`rswm.eval.old_vs_new_report`）。
| model | h1 | h5 | h10 | h15 | h20 |
|---|---|---|---|---|---|
| old s0 | 6.4 [5.7, 7.1] | 17.9 [15.5, 20.4] | 31.4 [26.1, 37.4] | 45.1 [37.7, 54.7] | 55.0 [42.2, 69.2] |
| old s1 | 6.3 [5.6, 6.9] | 17.0 [14.6, 19.4] | 29.3 [24.1, 34.8] | 45.1 [36.5, 54.4] | 51.0 [38.8, 64.0] |
| old s2 | 6.3 [5.7, 7.0] | 19.0 [16.6, 21.4] | 32.7 [28.1, 37.4] | 47.6 [40.8, 54.7] | 56.7 [47.2, 65.9] |
| new full33k s0 | 4.0 [3.7, 4.3] | 9.3 [8.0, 10.7] | 18.8 [14.9, 23.0] | 30.8 [23.1, 40.2] | 41.9 [31.5, 53.3] |
| authors | 3.3 [3.0, 3.6] | 7.6 [6.8, 8.4] | 14.6 [11.7, 18.2] | 25.8 [17.4, 36.0] | 28.0 [18.4, 40.7] |
| Δ new − mean(old s0–s2) | −2.3 [−2.9, −1.8] | −8.7 [−10.1, −7.2] | −12.3 [−13.9, −10.8] | −15.1 [−19.4, −10.9] | −12.3 [−18.1, −6.3] |
latent / copy-last ratio：old 0.44 / 0.39 / 0.45 / 0.56 / 0.55（s0；s1、s2 相近），new 0.27 / 0.21 / 0.29 / 0.42 / 0.48，authors 0.22 / 0.19 / 0.26 /
0.40 / 0.40；Δ new − mean(old) −0.18 / −0.18 / −0.16 / −0.16 / −0.08 [−0.16, +0.01]。读法：全量训练把 E0-T0 的 valid 误差降了约 1/3–1/2
（h10 31 → 19 px），覆盖了旧 3 个 seed 之间的差异（29–33 px），但仍高于作者模型（14.6 px）。

## 主实验 E0-T0 vs E2-T0，预算更正为 1 个完整 epoch（61 929 步；11-19，valid 滑动起点，场景级统计，单 seed）
预算更正：32 920 步只是 0.53 epoch；两个 run 从各自的 step-32 920 checkpoint 续跑到 61 929 步（1 981 721 切片 / 32，最后一个 batch 25 个切片，
保留），续跑点的 batch 哈希与置换位置一致、E0/E2 一致、optimizer 状态恢复（experiments.md 11-18 16:00 / 16:05）。新 checkpoint 每 3 300 步
一个（36 220 … 59 320）+ 61 929，每个都按前面的流水线在 valid 上评估（E0 复用 `probes/pusht_e0_n1600`，E2 每个 checkpoint 重新拟合 n* = 1600
的 probe）。来源：`outputs/figures/e0_vs_e2/step<N>/`、`outputs/figures/e0_vs_e2/steps/`（steps_tables.md, fig_steps / fig_delta_steps /
fig_e2_monitor / fig_loss）。续跑 16:01 → E0 02:17、E2 02:26 UTC（GPU 0 / 4，10.3 / 10.4 h，无失败、无续跑）。

**主结果，step 61 929（probe 位置误差 px，场景均值 [95 % 场景 bootstrap CI]）**
| model | h1 (21) | h5 (21) | h10 (21) | h15 (19) | h20 (14) |
|---|---|---|---|---|---|
| E0-T0 | 3.4 [3.1, 3.7] | 8.8 [7.8, 10.0] | 19.0 [15.5, 23.7] | 35.1 [25.5, 47.3] | 50.6 [35.2, 69.7] |
| E2-T0（残差 0.200，见下） | 4.2 [3.8, 4.6] | 12.7 [11.6, 14.0] | 25.5 [21.3, 30.4] | 47.1 [36.5, 58.6] | 64.7 [45.9, 85.5] |
| Δ E2 − E0 | +0.8 [+0.5, +1.1] | +3.9 [+2.8, +5.1] | +6.5 [+3.0, +10.3] | +12.1 [+4.6, +20.5] | +14.2 [+2.4, +26.7] |
| 作者公开 checkpoint，参数更新 123 858 次（本文 61 929 的 2 倍；看过的样本数不可从 payload 确定） | 3.3 [3.0, 3.6] | 7.6 [6.8, 8.4] | 14.6 [11.7, 18.2] | 25.8 [17.4, 36.0] | 28.0 [18.4, 40.7] |
其他指标（61 929）：latent / copy-last 比值 E0 0.24 / 0.20 / 0.32 / 0.65（h1/5/10/20），E2 0.32 / 0.27 / 0.37 / 0.63，Δ +0.08 [+0.07, +0.08] /
+0.07 [+0.04, +0.09] / +0.06 [+0.01, +0.12] / −0.02 [−0.14, +0.11]；动作敏感度 Δ h5 −0.04 [−0.06, −0.02]、h10 −0.04 [−0.13, +0.05]、h20 −0.31
[−0.54, −0.06]；skill_horizon 位置版两者 20.7（98 % 从未输给 copy-last），latent 版 E0 20.5（93 %）vs E2 19.8（88 %）；latent 存活率 h20
E0 0.71、E2 0.77。probe floor（valid 真实 latent）E0 3.02 px，E2 2.50–2.70（61 929：2.59）。接触 vs 非接触的每步位置误差增长：E0 1.77 vs 0.70
（Δ +1.07 [+0.63, +1.54]），E2 2.47 vs 1.53（+0.94 [+0.33, +1.69]），authors 0.96 vs 0.56（+0.40 [−0.04, +0.84]）。

**全部 12 个 checkpoint（h5 / h10 / h20 位置误差 px；Δ = E2 − E0 [CI]；n_scenes 21 / 21 / 14）**
| step | E0 h10 | E2 h10 | Δ h5 | Δ h10 | Δ h20 |
|---|---|---|---|---|---|
| 10 973 | 29.1 | 20.6 | −2.6 [−3.8, −1.4] | −8.5 [−12.2, −5.2] | −21.4 [−37.1, −6.9] |
| 21 947 | 24.7 | 20.2 | −3.8 [−5.3, −2.3] | −4.5 [−8.4, −0.8] | −6.2 [−21.2, +8.9] |
| 32 920 | 18.8 | 26.3 | +2.6 [+1.8, +3.3] | +7.5 [+4.6, +10.7] | +14.8 [+6.8, +23.1] |
| 36 220 | 30.7 | 26.9 | −1.5 [−2.8, −0.2] | −3.8 [−8.0, +0.5] | −9.4 [−25.7, +8.5] |
| 39 520 | 24.9 | 24.1 | −1.3 [−2.1, −0.5] | −0.8 [−4.0, +2.8] | +16.3 [+4.9, +30.5] |
| 42 820 | 23.6 | 30.6 | +3.3 [+2.4, +4.2] | +7.0 [+4.0, +9.9] | +23.0 [+5.2, +45.0] |
| 46 120 | 25.5 | 35.9 | +3.4 [+1.9, +5.1] | +10.4 [+5.5, +16.2] | +34.6 [+17.3, +54.6] |
| 49 420 | 28.7 | 25.2 | −0.1 [−1.2, +0.9] | −3.5 [−6.6, −0.6] | −13.3 [−27.3, −1.0] |
| 52 720 | 38.7 | 37.3 | −0.6 [−2.5, +1.4] | −1.4 [−6.4, +3.4] | −6.3 [−16.4, +3.8] |
| 56 020 | 19.8 | 15.9 | −0.2 [−1.0, +0.6] | −3.9 [−6.7, −1.4] | −4.0 [−12.9, +5.0] |
| 59 320 | 26.4 | 26.0 | +0.1 [−1.3, +1.5] | −0.4 [−4.6, +4.0] | +10.4 [−13.0, +29.2] |
| **61 929** | 19.0 | 25.5 | +3.9 [+2.8, +5.1] | +6.5 [+3.0, +10.3] | +14.2 [+2.4, +26.7] |
E0 h20：61.9 / 53.5 / 41.9 / 69.5 / 44.7 / 52.8 / 50.4 / 65.5 / 83.6 / 41.8 / 57.4 / 50.6；E2 h20：40.5 / 47.3 / 56.7 / 60.1 / 60.9 / 75.8 / 84.9 /
52.2 / 77.2 / 37.8 / 67.8 / 64.7。续跑段 9 个 checkpoint 的 Δ h10 均值 +1.1 px（5 个为负、3 个为正、1 个 ≈ 0），E0 h10 中位数 25.5、E2 26.0。

**E2 残差 / latent 方差 / 损失随步数**（残差 = valid 上 ‖Δ‖/‖z_dino‖，监控 20 条轨迹；one-step 验证 loss = 整个 valid split，`rswm.eval.val_loss`）
| step | E2 残差 | E2 latent 方差（E0 0.406） | E0 val loss | E2 val loss | E0 train（前 1000 步均值） | E2 train |
|---|---|---|---|---|---|---|
| 10 973 | 0.076 | 0.434 | 0.0992 | 0.1001 | 0.104 | 0.106 |
| 21 947 | 0.063 | 0.425 | 0.0878 | 0.0889 | 0.086 | 0.088 |
| 32 920 | 0.058 | 0.419 | 0.0780 | 0.0800 | 0.081 | 0.085 |
| 36 220 | 0.059 | 0.417 | 0.0778 | 0.0820 | 0.080 | 0.084 |
| 39 520 | 0.053 | 0.417 | 0.0763 | 0.0784 | 0.075 | 0.079 |
| 42 820 | 0.053 | 0.416 | 0.0760 | 0.0812 | 0.076 | 0.079 |
| 46 120 | 0.073 | 0.415 | 0.0754 | 0.0784 | 0.076 | 0.093 |
| 49 420 | 0.056 | 0.410 | 0.0746 | 0.0847 | 0.073 | 0.105 |
| 52 720 | 0.045 | 0.412 | 0.0758 | 0.0751 | 0.077 | 0.080 |
| 56 020 | 0.042 | 0.412 | 0.0709 | 0.0758 | 0.072 | 0.076 |
| 59 320 | 0.052 | 0.414 | 0.0720 | 0.0783 | 0.071 | 0.132 |
| 61 929 | **0.201** | 0.407 | 0.0701 | **0.0962** | 0.069 | 0.083 |
trainer 的 epoch 末验证 loss：E0 0.0775 → 0.0697，E2 0.0796 → 0.0958。E2 的训练 loss 全程有 14 次孤立尖峰（每 100 步记录一次的值 > 0.15；
E0 一次没有），每次下一条记录即恢复；最后两次在 59 100（0.60）和 61 900 步（0.18）。61 929 步的 checkpoint 落在 61 900 尖峰之后、尚未恢复：
残差 0.20（此前 0.04–0.08）、E0-probe 下的 h1 误差 8.6 px（此前 4.7–5.5）、one-step 验证 loss 0.096（此前 0.075–0.085）。59 320 → 61 929 的权重
变化不大（bypass 2.3 %、predictor 13 %，E0 predictor 10 %）。

**Reading.** (1) 单 seed。(2) 1 个 epoch 的最终 checkpoint 上 E2-T0 比 E0-T0 差（h10 +6.5 px [+3.0, +10.3]，h20 +14.2 [+2.4, +26.7]），方向与
32 920 步一致；但 E2 的最终状态正处在一次训练 loss 尖峰之后（残差 0.20、验证 loss 0.096），这个数字对 E2 偏不利。(3) 32 920 步之后 E2 的
变差**不是持续趋势而是波动**：续跑段 9 个 checkpoint 里 Δ h10 有 5 个为负、3 个为正，均值 +1.1 px；相邻 checkpoint 之间的摆动（E0 h10 在
18.8–38.7 px 之间）远大于 E0–E2 之差，而且两个模型同涨同落（52 720 步两者都最差、56 020 步都最好），说明摆动主要由最近吃到的批次决定
（两者批次序列相同）。(4) E0 的 one-step 验证 loss 单调下降（0.0780 → 0.0701）；E2 的不单调，在 42 820、49 420、61 929 步上升，而这些正是它
rollout 误差上升的 checkpoint——所以不存在"one-step loss 仍在降而 rollout 误差在升"的分离，E2 的不稳定（尖峰）同时推高两者。(5) E2 的
latent 方差从 0.434 单调降到 0.407（E0 0.406），残差在尖峰外从 0.076 降到 0.04–0.05：旁路的输出在逐渐变小，表征向冻结的 DINO 靠拢。
(6) 对 H5 的判定不变：可训练旁路没有减少误差累积；"E2 明显更差"只在落于尖峰的 checkpoint 上成立，按续跑段平均两者相当。
(7) 全量 1 epoch 的 E0-T0 仍比作者模型（作者公开 checkpoint，参数更新 123 858 次（本文 61 929 的 2 倍；看过的样本数不可从 payload 确定））差（h10 19.0 vs 14.6，h20 50.6 vs 28.0）。

## 2×2 主实验：E0/E2 × T0/T3，各 1 个 epoch（11-20；valid 滑动起点，场景级；单 seed）
四个格子：E0+T0、E2+T0（`0_full33k`，续到 61 929 步）、E0+T3、E2+T3（`0_full1ep`，T3 = noise_std 0.1 on visual+proprio）。同一切片置换（sha1
5448f5df757f7fba）、同一初始权重、相同的 12 个 checkpoint；E0 格子共用 `probes/pusht_e0_n1600`，E2 格子每个 checkpoint 重拟 n* = 1600 的 probe。
**主指标 = 最后 5 个 checkpoint（49 420 / 52 720 / 56 020 / 59 320 / 61 929）的 valid h10 位置误差均值，CI = 场景 × checkpoint 两层 bootstrap
（10 000）**，预注册于 experiments.md 2026-11-19 03:30 UTC。来源 `outputs/figures/2x2/`（tables_2x2.md, fig_2x2_h10 / fig_2x2_contrasts /
fig_2x2_valloss_monitor）；各档的 T3 格内配对报告在 `outputs/figures/e0e2_t3/step<N>/`。

**位置误差 px，最后 5 档均值 [两层 bootstrap 95 % CI]（n_scenes h1/h5/h10 = 21，h20 = 14）**
| cell | h1 | h5 | h10（主） | h20 |
|---|---|---|---|---|
| E0+T0 | 3.6 [3.3, 3.9] | 11.8 [9.4, 14.6] | 26.5 [19.9, 34.3] | 59.8 [44.2, 76.9] |
| E2+T0 | 3.8 [3.5, 4.1] | 12.5 [10.3, 14.7] | 26.0 [19.5, 33.1] | 60.0 [43.6, 76.3] |
| E0+T3 | 3.7 [3.4, 4.0] | 11.1 [8.9, 13.4] | 24.8 [18.4, 31.6] | 52.1 [39.8, 65.9] |
| **E2+T3** | 3.5 [3.2, 3.8] | 9.2 [7.7, 11.0] | **18.8 [14.7, 23.2]** | 42.4 [30.2, 56.7] |
| 作者公开 checkpoint，参数更新 123 858 次（本文 61 929 的 2 倍；看过的样本数不可从 payload 确定） | 3.3 | 7.6 | 14.6 | 28.0 |

| 配对对比（按场景 × checkpoint 配对） | h1 | h5 | h10（主） | h20 |
|---|---|---|---|---|
| (a) T3 − T0 \| E0 | +0.1 [−0.1, +0.3] | −0.8 [−2.7, +1.0] | −1.7 [−7.3, +3.6] | −7.6 [−23.0, +4.6] |
| (b) T3 − T0 \| E2 | −0.3 [−0.6, +0.0] | −3.2 [−4.9, −1.6] | **−7.2 [−13.7, −0.9]** | −17.5 [−35.8, +0.6] |
| (c) E2 − E0 \| T3 | −0.2 [−0.4, +0.0] | −1.8 [−3.1, −0.5] | **−6.0 [−9.6, −2.2]** | −9.7 [−17.2, −1.6] |
| (c0，补充) E2 − E0 \| T0 | +0.2 [−0.1, +0.5] | +0.6 [−0.8, +2.4] | −0.6 [−4.1, +3.6] | +0.2 [−11.2, +13.4] |
| (d) 交互 (E2T3 − E2T0) − (E0T3 − E0T0) | −0.4 [−0.8, +0.0] | −2.5 [−4.0, −0.9] | **−5.5 [−9.9, −0.6]** | −9.9 [−25.4, +5.2] |

辅助指标（最后 5 档均值）：latent/copy-last 比值 h10：E0T0 0.40、E2T0 0.36、E0T3 0.37、E2T3 0.31；(b) −0.056 [−0.135, +0.022]，(c) −0.066
[−0.113, −0.018]，(d) −0.029 [−0.089, +0.029]。动作敏感度 h10 四格 0.97–1.00，所有对比的 CI 都含 0。E2 残差（valid 监控）：E2T0 0.04–0.08
（61 929 尖峰 0.20），E2T3 0.07–0.18（最终 0.136，训练均值 0.100）；latent 方差 E2T3 0.438 → 0.414（E2T0 0.434 → 0.407，E0 0.406）。训练 loss 尖峰
（> 2 × 前 20 条中位数）：E0T0 0、E2T0 13、E0T3 0、E2T3 3（步 9 500 / 10 800 / 11 400），E2T0 与 E2T3 的尖峰步数**没有一个重合**。
probe floor：E0 3.02 px；E2T3 各档 2.49–2.70，E2T0 2.50–2.70。

**权重平均版本（最后 5 档权重的算术平均，E2 含 bypass；valid，场景 bootstrap）**
| cell | h1 | h5 | h10 | h20 | 备注 |
|---|---|---|---|---|---|
| E0+T0 avg5 | 3.3 [3.0, 3.6] | 6.7 [5.8, 7.8] | 12.9 [9.7, 16.8] | 26.7 [17.5, 38.6] | 优于任一单档和作者模型 |
| E2+T0 avg5 | 8.6 [8.0, 9.2] | 26.0 [22.2, 29.9] | 45.5 [36.8, 54.5] | 78.8 [62.5, 94.9] | 平均 encoder 残差 0.52，不可用（avg4 去掉尖峰档：残差 0.12，h10 39.6） |
| **E0+T3 avg5** | 3.4 [3.1, 3.7] | 5.7 [4.9, 6.5] | **8.9 [7.1, 11.0]** | **13.6 [10.4, 16.8]** | 全部模型中最好；h20 为作者模型的一半 |
| E2+T3 avg5 | 3.2 [2.9, 3.6] | 6.0 [5.1, 7.1] | 10.5 [8.6, 12.5] | 24.4 [16.5, 33.3] | 平均 encoder 残差 0.13，可用 |
| (a) T3 − T0 \| E0（avg5） | +0.1 [−0.0, +0.3] | −1.1 [−1.7, −0.5] | −4.0 [−7.5, −1.5] | −13.1 [−24.1, −4.4] | |
| (c) E2 − E0 \| T3（avg5） | −0.2 [−0.4, +0.0] | +0.3 [−0.4, +0.9] | +1.6 [+0.2, +3.1] | +10.8 [+3.3, +18.5] | |
（b）(d) 在 avg5 上由 E2+T0 avg5 的失效主导（−35 / −31 px），不作解读。

**权重平均的窗口检查（2026-11-23；分支 exp/planning-curve；`rswm/eval/avg_windows.py` → `outputs/figures/avg_windows/`）**

E0+T0 `0_full33k` 四个窗口、E0+T3 `0_full1ep` 两个窗口，同一平均算法（`rswm.eval.avg_ckpt`）、同一 steps 评估链（valid、stride 10、h20、探针 probes/pusht_e0_n1600）；成员单档数来自现有 eval 目录。探针位置误差 px，场景均值 [场景 bootstrap 95% CI]；"− 最小 / − 中位"= 窗口平均 − 成员单档的最小值 / 中位数（点估计）。

| 格 | 窗口 | 成员 | h1 | h5 | h10 | h20 | h10：− 最小（最小成员） / − 中位 |
|---|---|---|---|---|---|---|---|
| E0+T0 | W1 | 36220/39520/42820/46120/49420 | 3.5 [3.2, 3.8] | 7.3 [6.4, 8.4] | 13.1 [10.3, 16.4] | 23.3 [17.4, 29.9] | −10.5（23.6 @42820） / −12.4（25.5） |
| | W2 | 56020/59320/61929 | 3.3 [3.0, 3.5] | 7.4 [6.4, 8.5] | 14.1 [10.6, 18.2] | 29.1 [20.3, 40.4] | −5.0（19.0 @61929） / −5.7（19.8） |
| | W3 | 36220 … 61929（八档） | 3.4 [3.1, 3.7] | 7.2 [6.4, 8.1] | 13.2 [10.5, 16.3] | 23.5 [17.1, 30.9] | −5.8（19.0 @61929） / −12.3（25.5） |
| | W4 | 39520/46120/52720/59320 | 3.5 [3.2, 3.8] | 7.9 [7.1, 8.8] | 15.1 [12.0, 18.5] | 24.1 [18.3, 30.6] | −9.8（24.9 @39520） / −10.9（26.0） |
| | avg5（已有） | 49420 … 61929 | 3.3 [3.0, 3.6] | 6.7 [5.8, 7.8] | 12.9 [9.7, 16.8] | 26.7 [17.5, 38.6] | −6.1（19.0 @61929） / −13.5（26.4） |
| E0+T3 | W1 | 36220/39520/42820/46120/49420 | 3.6 [3.4, 3.9] | 6.9 [6.1, 8.0] | 11.9 [9.0, 15.3] | 18.0 [14.8, 21.6] | −5.4（17.3 @46120） / −13.8（25.8） |
| | W2 | 56020/59320/61929 | 3.4 [3.1, 3.6] | 7.1 [6.2, 8.1] | 14.0 [11.3, 17.1] | 29.6 [22.6, 37.0] | −3.4（17.5 @61929） / −5.1（19.1） |
| | avg5（已有） | 49420 … 61929 | 3.4 [3.1, 3.7] | 5.7 [4.9, 6.5] | 8.9 [7.1, 11.0] | 13.6 [10.4, 16.8] | −8.6（17.5 @61929） / −12.9（21.8） |

成员单档的 h1/h5/h10/h20 全表（E0+T0 九档、E0+T3 九档）在 avg_windows.md；h5、h20 的"− 最小 / − 中位"在 avg_windows.csv。六个窗口在 h5 / h10 / h20 都低于各自成员的最小值，h1 差 −0.0 … −0.2 px。预先规则（hypotheses.md）判为"平均收益与窗口无关"；E0+T0 W1 的 h10 低于成员最小值 → 触发规划臂 L（avgW1，协议同 A）。

**规划臂 L：E0+T0 avgW1（2026-11-24；协议与 A 完全相同：plan_pusht.yaml 默认、seed 99、50 目标、goal_H 5、max_iter 3；`outputs/figures/planning_2x2/plan_report.{md,json}`，12 臂）**

avgW1 = 36220/39520/42820/46120/49420 五档权重平均（没有任何一档晚于 49 420 步）。50 个目标逐字段与 A–K 一致（plan_targets.pkl 六字段 sha1 全同）。

| 臂 | iter 0 / 1 / 2 | 成功数 | 逐目标 0/1 | wall-clock | GPU | 峰值显存 | rc |
|---|---|---|---|---|---|---|---|
| L E0+T0 avgW1 | 0.92 / 0.94 / 0.94 [0.84, 0.98] | 47/50 | 11111111111111111111111111001111111111111111111110 | 6.89 h（05:46 → 12:39 UTC） | 7 | 45.4 GB | 0 |
| A E0+T0 avg5（对照） | 0.90 / 0.90 / 0.92 [0.81, 0.97] | 46/50 | 11111111111111111111111111001101111111111111111110 | 6.82 h | 4 | 45.4 GB | 0 |
| I E0+T0 step49420（W1 中唯一跑过规划的成员） | 0.56 / 0.64 / 0.66 [0.52, 0.78] | 33/50 | 见上节 | 9.31 h | 0 | 45.4 GB | None |

配对差（最终迭代；仅 X 成功 / 仅 Y 成功 / 都成功）：

| 配对 | Δ | 95% CI | 仅前者 / 仅后者 / 都成功 |
|---|---|---|---|
| L avgW1 − A avg5 | +0.02 | [+0.00, +0.06] | 1 / 0 / 46 |
| L avgW1 − I 49420 | +0.28 | [+0.14, +0.42] | 16 / 2 / 31 |
| L avgW1 − E 61929 | +0.04 | [−0.04, +0.14] | 4 / 2 / 43 |
| L avgW1 − J 56020 | +0.02 | [−0.04, +0.08] | 2 / 1 / 45 |
| L avgW1 − K 59320 | +0.06 | [+0.00, +0.14] | 3 / 0 / 44 |
| L avgW1 − B E0+T3 avg5 | +0.00 | [+0.00, +0.00] | 0 / 0 / 47（逐目标完全相同） |
| L avgW1 − D 作者 | +0.02 | [−0.04, +0.08] | 2 / 1 / 45 |

**Reading.** (1) 单 seed，50 个目标的分辨率约 ±7 个百分点。(2) 只用前五档（≤ 49 420 步，成员单档 h10 23.6–28.7 px、唯一跑过规划的成员 I 只有 0.66）做权重平均，规划成功率 0.94，与全部 12 臂里最好的 B（E0+T3 avg5）逐目标完全相同，比晚期 avg5 的 A 多 1 个目标（目标 33），比 I 多 14 个净目标（CI 不含 0）。(3) 探针侧 avgW1 h10 13.1 px 与 avg5 12.9 px 相当，规划侧 0.94 与 0.92 也相当：权重平均的收益在规划上同样"与窗口无关"，不依赖于把最后几档包含进去。(4) L 与 A、J、E、D 的差都在 1–2 个目标内，CI 含 0 或下限为 0，不能说 avgW1 优于 avg5；能说的是：五个单档 h10 都在 23 px 以上的早期窗口，平均后规划到达了与最终档及作者 checkpoint 相同的水平。

**12 档 h10 训练动态（px；(a)(b)(d) 为该档的场景级配对差）**：见 tables_2x2.md 的 "Training dynamics" 表与 fig_2x2_h10 / fig_2x2_contrasts。
E2+T3 从 32 920 步起在 12 档中有 9 档是四格里最低的，最后两档 15.2 / 14.4 px 到达作者模型水平（14.6）；E0+T3 相对 E0+T0 的 (a) 在前半段 ±5 px 摆动，
46 120 步之后 5 档里 4 档为负。one-step 干净验证 loss：E0T0 与 E0T3 几乎重合（0.070 / 0.070），E2T3 全程 0.13–0.17（在它自己的 latent 空间里，
不与其他格子直接可比），但其 rollout 误差最低——one-step loss 不是 rollout 质量的代理。

**Reading.** (1) 单 seed；h20 只有 14 个场景。(2) 主指标上 E2+T3 是唯一显著优于其配对格子的格子：T3 在 E2 上把 h10 降 7.2 px [0.9, 13.7]，
E2 在 T3 下比 E0 低 6.0 px [2.2, 9.6]，交互 −5.5 px [−9.9, −0.6]——噪声注入和可训练旁路**合用**才有收益，单用任一（(a)、(c0)）CI 都含 0。
(3) T3 没有改变动作敏感度，也没有让 E2 塌缩（方差、floor 正常）；它使 E2 的训练尖峰从 13 次降到 3 次，残差升到 0.10 左右。(4) 权重平均对冻结
encoder 的格子是"免费"的大幅改进（E0+T0 12.9、E0+T3 8.9 px），对 E2+T0 无效、对 E2+T3 有效；avg5 下 T3 对 E0 的收益显著（−4.0 / −13.1 px），
而 E2 的优势消失（+1.6 / +10.8 px）。(5) 两种统计口径的结论不同处要如实写：按预注册主指标 E2+T3 最好；按权重平均 E0+T3 最好。

## Planning，2026-11-20 ~ 11-21：全量数据 1 epoch 的四格 + E2+T3 + 作者 checkpoint，同一套 50 个目标
设置与 11-15 那张表相同（upstream plan.py，plan_pusht.yaml：seed 99、n_evals 50、goal_source dset、goal_H 5、CEM 300 / topk 30 / opt_steps 30、alpha 1、
`planner.max_iter=3`），区别是模型：**11-15 那张表（T0 0.52 ± 0.03 等）是 r1000e10 预算（前 1000 条轨迹 × 10 epochs）的单档 checkpoint**，
本节是全量数据 1 个 epoch（61 929 步）的 checkpoint，两批数字不可混排。6 个臂的 50 个目标逐字段一致（plan_targets.pkl 的
obs_0 / obs_g / state_0 / state_g / gt_actions / goal_H 六个字段 sha1 全同；文件级 sha1 不同只因 gt_actions 是 torch 张量，pickle 里带 storage id）。
全部单 seed（训练 seed 0，规划 seed 99）。来源：`outputs/figures/planning_2x2/plan_report.{md,json}`（`python -m rswm.eval.plan_report`），
输出目录 `outputs/plan_outputs/2026112{0,1}_*`，作业日志 `outputs/server_logs/sched/plan_<arm>.1.log`。

臂定义：A = E0+T0 `0_full33k` avg5；B = E0+T3 `0_full1ep` avg5；C = E2+T3 `0_full1ep` step61929；D = 作者 `pusht` latest（作者公开 checkpoint，参数更新 123 858 次（本文 61 929 的 2 倍；看过的样本数不可从 payload 确定））；
E = E0+T0 `0_full33k` step61929（A 的平均前对照）；F = E0+T3 `0_full1ep` step61929（B 的平均前对照）。avg5 = 最后 5 档（49 420 … 61 929）权重平均。

### 2×2（每格：MPC 迭代 0 累计 / 迭代 2 累计，Wilson 95% CI，50 个目标；50 个目标的分辨率约 ±7 个百分点）

| | T0 | T3 |
|---|---|---|
| 单档 step61929 | E：0.88 [0.76, 0.94] / **0.90** [0.79, 0.96] | F：0.74 [0.60, 0.84] / **0.78** [0.65, 0.87] |
| avg5 | A：0.90 [0.79, 0.96] / **0.92** [0.81, 0.97] | B：0.90 [0.79, 0.96] / **0.94** [0.84, 0.98] |
| C  E2+T3 单档 step61929 | 0.90 [0.79, 0.96] / **0.92** [0.81, 0.97] | |
| D  作者 checkpoint | 0.90 [0.79, 0.96] / **0.92** [0.81, 0.97] | |

### 逐臂：三次迭代累计成功率、逐目标 0/1（最终迭代，目标 0–49）、资源

| 臂 | iter 0 / 1 / 2 | 成功数 | 逐目标 0/1 | wall-clock | GPU | 峰值显存 | rc |
|---|---|---|---|---|---|---|---|
| A E0+T0 avg5 | 0.90 / 0.90 / 0.92 | 46/50 | 11111111111111111111111111001101111111111111111110 | 6.82 h | 4 | 45.4 GB | 0 |
| B E0+T3 avg5 | 0.90 / 0.92 / 0.94 | 47/50 | 11111111111111111111111111001111111111111111111110 | 6.85 h | 0 | 45.4 GB | 0 |
| C E2+T3 step61929 | 0.90 / 0.92 / 0.92 | 46/50 | 11111111111111111111111111101101111011111111111110 | 6.99 h | 6 | 46.3 GB | 0 |
| D 作者 latest | 0.90 / 0.92 / 0.92 | 46/50 | 11111111111111111111111111010111111111111111111010 | 6.13 h | 4 | 45.4 GB | 0 |
| E E0+T0 step61929 | 0.88 / 0.90 / 0.90 | 45/50 | 11111111111110111111111101101101101111111111111111 | 6.85 h | 1 | 45.4 GB | 0 |
| F E0+T3 step61929 | 0.74 / 0.78 / 0.78 | 39/50 | 11101111011100111111011111001111111011111001111110 | 6.83 h | 0 | 45.4 GB | 0 |

峰值显存是 30 s 采样的 nvidia-smi 读数，出现在最后一次解码（`scripts/server/gpu_peak.sh`）；规划阶段为 28.9 GB（E2 为 26.6 GB）。
作业启动时的 commit：A–D b2171c3，E、F ddabb39（plan.py / planning/ 自 11-15 以来未改动）。

### 两两差值（最终迭代；配对 bootstrap 95% CI，50 个目标 × 10 000 次；"只赢"= 仅该臂成功的目标数）

| 对比 | Δ | 95% CI | 只赢 / 只输 / 都成功 | 是否超出 ±7 pt 噪声 |
|---|---|---|---|---|
| B − A（T3 − T0 \| avg5） | +0.02 | [+0.00, +0.06] | 1 / 0 / 46 | 否 |
| F − E（T3 − T0 \| 单档） | −0.12 | [−0.26, +0.00] | 3 / 9 / 36 | 是（CI 触 0） |
| A − E（avg5 − 单档 \| T0） | +0.02 | [−0.06, +0.10] | 3 / 2 / 43 | 否 |
| B − F（avg5 − 单档 \| T3） | +0.16 | [+0.06, +0.26] | 8 / 0 / 39 | 是 |
| C − F（E2 − E0 \| T3 单档） | +0.14 | [+0.04, +0.26] | 8 / 1 / 38 | 是 |
| C − E（E2+T3 − E0+T0，单档） | +0.02 | [−0.06, +0.10] | 3 / 2 / 43 | 否 |
| C − B（E2+T3 单档 − E0+T3 avg5） | −0.02 | [−0.10, +0.04] | 1 / 2 / 45 | 否 |
| A − D、B − D、C − D、E − D（与作者 checkpoint） | 0.00 / +0.02 / 0.00 / −0.02 | 均含 0 | — | 否 |
| F − D | −0.14 | [−0.26, −0.02] | 2 / 9 / 37 | 是 |

全部 15 对两两差值见 plan_report.md。

### 追加（2026-11-22）：G、H 两个单档臂并入；2×2 的"单档"行拆成两行，avg5 行不变
G = E0+T0 `0_full33k` step52720（最后 5 档里 h10 最差的一档，38.7 px）；H = E0+T3 `0_full1ep` step59320（倒数第二档，h10 21.8 px）。
设置、目标与 A–F 完全相同（plan_targets.pkl 六字段 sha1 与 A–F 全同）。作业启动 commit e01e92c。来源同上（plan_report 已重跑，现含 8 臂、28 对差值）。

| | T0 | T3 |
|---|---|---|
| 单档 61929 | E：0.88 [0.76, 0.94] / **0.90** [0.79, 0.96] | F：0.74 [0.60, 0.84] / **0.78** [0.65, 0.87] |
| 单档次档（G 52720 / H 59320） | G：0.38 [0.26, 0.52] / **0.46** [0.33, 0.60] | H：0.82 [0.69, 0.90] / **0.92** [0.81, 0.97] |
| avg5 | A：0.90 [0.79, 0.96] / **0.92** [0.81, 0.97] | B：0.90 [0.79, 0.96] / **0.94** [0.84, 0.98] |

| 臂 | iter 0 / 1 / 2 | 成功数 | 逐目标 0/1 | wall-clock | GPU | 峰值显存 | rc |
|---|---|---|---|---|---|---|---|
| G E0+T0 step52720 | 0.38 / 0.42 / 0.46 | 23/50 | 00001111010001100111000010000001011111101100010110 | 7.02 h | 0 | 45.4 GB | 0 |
| H E0+T3 step59320 | 0.82 / 0.92 / 0.92 | 46/50 | 11111111111111111111111111001111111111111011111110 | 7.02 h | 1 | 45.4 GB | 0 |

| 对比 | Δ | 配对 bootstrap 95% CI | 只赢 / 只输 / 都成功 | 是否超出 ±7 pt 噪声 |
|---|---|---|---|---|
| G − E（T0 次档 − T0 61929） | −0.44 | [−0.60, −0.28] | 3 / 25 / 20 | 是 |
| H − F（T3 次档 − T3 61929） | +0.14 | [+0.06, +0.24] | 7 / 0 / 39 | 是 |
| H − B（T3 次档 − T3 avg5） | −0.02 | [−0.06, +0.00] | 0 / 1 / 46 | 否 |
| G − A（T0 次档 − T0 avg5） | −0.46 | [−0.60, −0.32] | 0 / 23 / 23 | 是 |
| G − H | −0.46 | [−0.60, −0.30] | 1 / 24 / 22 | 是 |
| H − A、H − C、H − D | 0.00 | 均含 0 | — | 否 |

### 追加（2026-11-23）：I、J、K 三个 E0+T0 单档臂并入；最后 5 档的规划曲线
I = step49420、J = step56020、K = step59320（E0+T0 `0_full33k` 最后 5 档里还没跑规划的三档；G 52720、E 61929 已有）。设置、目标与 A–H 完全相同（plan_targets.pkl 六字段 sha1 与 A–H 全同；作业启动 commit 171d085，plan_report 现含 11 臂、55 对差值）。协议：`scripts/upstream.py plan`、plan_pusht.yaml 默认、seed 99、n_evals 50、goal_source dset、goal_H 5、planner.max_iter 3、不用半精度；I、J 传显式 hydra.run.dir（同秒启动会撞目录），K 用自动目录。

| 臂 | iter 0 / 1 / 2 | 成功数 | 最终 [Wilson 95% CI] | 逐目标 0/1 | wall-clock | GPU | 峰值显存 | rc |
|---|---|---|---|---|---|---|---|---|
| I E0+T0 step49420 | 0.56 / 0.64 / 0.66 | 33/50 | 0.66 [0.52, 0.78] | 11111010111110111011101100101000010100111011111101 | 9.31 h¹ | 0 | 45.4 GB | 0¹ |
| J E0+T0 step56020 | 0.84 / 0.92 / 0.92 | 46/50 | 0.92 [0.81, 0.97] | 11111111111101111111111111001101111111111111111111 | 6.85 h | 6 | 45.4 GB | 0 |
| K E0+T0 step59320 | 0.70 / 0.88 / 0.88 | 44/50 | 0.88 [0.76, 0.94] | 11111111111111110111111111001011111111110111111110 | 9.02 h¹ | 4 | 46.7 GB | 0¹ |

¹ I、K 与 visual_bench_random 的两个 shard 同卡到 08:5x UTC，wall-clock 比单独占卡（6.8–7.0 h）长；wrapper rc 0，调度器因 08:18 重启后按 pid 接管而记 rc None（plan_report.md 的 rc 列）。

E0+T0 五档 + avg5 的配对差（Δ = 行 − 列，配对 bootstrap 95% CI；来源 plan_report.md）：

| 对比 | Δ | 95% CI | 只赢 / 只输 / 都成功 |
|---|---|---|---|
| E 61929 − I 49420 | +0.24 | [+0.12, +0.38] | 13 / 1 / 32 |
| E 61929 − J 56020 | −0.02 | [−0.10, +0.06] | 2 / 3 / 43 |
| E 61929 − K 59320 | +0.02 | [−0.10, +0.14] | 5 / 4 / 40 |
| A avg5 − I 49420 | +0.26 | [+0.12, +0.40] | 15 / 2 / 31 |
| A avg5 − J 56020 | +0.00 | [−0.06, +0.06] | 1 / 1 / 45 |
| A avg5 − K 59320 | +0.04 | [−0.04, +0.12] | 3 / 1 / 43 |
| G 52720 − I 49420 | −0.20 | [−0.42, +0.02] | 11 / 21 / 12 |
| G 52720 − J 56020 | −0.46 | [−0.60, −0.32] | 0 / 23 / 23 |
| K 59320 − J 56020 | −0.04 | [−0.14, +0.06] | 2 / 4 / 42 |
| I 49420 − J 56020 | −0.26 | [−0.40, −0.12] | 2 / 15 / 31 |

规划曲线（`rswm/eval/planning_curve.py` → `outputs/figures/planning_curve/`；planning_curve.{md,json}）：

| 档 | step | 最终成功率 [95% CI] | h10 探针位置误差 px（valid 场景均值 [95% CI]） |
|---|---|---|---|
| I | 49420 | 0.66 [0.52, 0.78] | 28.7 [25.1, 33.1] |
| G | 52720 | 0.46 [0.33, 0.60] | 38.7 [33.4, 44.3] |
| J | 56020 | 0.92 [0.81, 0.97] | 19.8 [16.1, 23.9] |
| K | 59320 | 0.88 [0.76, 0.94] | 26.4 [22.7, 30.4] |
| E | 61929 | 0.90 [0.79, 0.96] | 19.0 [15.5, 23.7] |
| A | avg5 | 0.92 [0.81, 0.97] | 12.9 [9.7, 16.8] |

- `fig_success_vs_step.png`：x = 训练步，y = 最终成功率（Wilson CI），avg5 为水平线 0.92 带 [0.81, 0.97] 阴影。五档为 0.66 / 0.46 / 0.92 / 0.88 / 0.90；后三档的 CI 都含 avg5 的 0.92，前两档的 CI 上限（0.78、0.60）低于 avg5 的 CI 下限 0.81。
- `fig_success_vs_h10.png`：x = 该档的 h10 探针误差（E0 列，`outputs/figures/e0_vs_e2/steps/steps_tables.md`；avg5 取 tables_2x2.md），y = 同一成功率，六点。Spearman ρ = −0.899（n = 6，p = 0.015）；只看五个单档 ρ = −0.900（n = 5，p = 0.037）。
