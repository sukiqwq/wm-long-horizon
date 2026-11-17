# Presentation data (plan of 2026-11-11 §6; rows are appended by scripts/server/e2_chain.sh / rswm.eval.report)

Four numbers per run, Push-T, train-heldout set (50 trajectories, horizon 40): probe position error at h20 (px, 512-px
world frame), action sensitivity at h20, divergence step for c = 5 with τ = 5 × mean step-1 latent MSE of the T0 runs
of the same epoch group, relative residual norm ‖Δ‖/‖z_dino‖ (E2 only). Multi-seed variants: mean ± std over seeds.
"(epoch 3)" rows are the equal-wall-clock group / preliminary numbers for unfinished runs. Data cut-off 2026-11-17 12:00 UTC.
Figures: outputs/figures/presentation/ (rswm/eval/presentation.py). Hypotheses and verdicts: notes/hypotheses.md.

## Baseline rows (2026-11-12, from the runs finished before the E2 plan)

<!-- 2026-11-12 02:58 UTC; tau c=5 from T0 = 0.3938; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t0_onestep/0_r1000e10/eval/train_h40_n50_elatest,/home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t0_onestep/1_r1000e10/eval/train_h40_n50_elatest,/home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t0_onestep/2_r1000e10/eval/train_h40_n50_elatest -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E0+T0 (3 seeds) (epoch 10) | 78 ± 30 px | 0.82 ± 0.83 | 9.0 ± 0.1 | — |

<!-- 2026-11-12 02:58 UTC; tau c=5 from T0 = 0.3938; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t2_consistency/0_r1000e10/eval/train_h40_n50_elatest,/home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t2_consistency/1_r1000e10/eval/train_h40_n50_elatest -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E0+T2 (2 seeds) (epoch 10) | 147 ± 3 px | 0.008 ± 0.004 | 9.0 ± 0.0 | — |

<!-- 2026-11-12 02:58 UTC; tau c=5 from T0 = 0.4866; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t0_onestep/0_r1000e10/eval/train_h40_n50_e3,/home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t0_onestep/1_r1000e10/eval/train_h40_n50_e3,/home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t0_onestep/2_r1000e10/eval/train_h40_n50_e3 -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E0+T0 (3 seeds) (epoch 3) | 84 ± 9 px | 0.11 ± 0.09 | 9.0 ± 0.0 | — |

<!-- 2026-11-12 02:58 UTC; tau c=5 from T0 = 0.4866; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t2_consistency/0_r1000e10/eval/train_h40_n50_e3,/home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t2_consistency/1_r1000e10/eval/train_h40_n50_e3 -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E0+T2 (2 seeds) (epoch 3) | 115 ± 1 px | 0.001 ± 0.000 | 9.0 ± 0.0 | — |

<!-- 2026-11-12 02:58 UTC; tau c=5 from T0 = 0.3938; dirs: /home/rl12687/wm-long-horizon/data/checkpoints/dino_wm/outputs/pusht/eval/train_h40_n50_elatest -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| authors' ckpt (100 ep, all data) | 12 px | 0.52 | 15.9 | — |

<!-- 2026-11-12 02:58 UTC; tau c=5 from T0 = 0.3938; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t3_perturb/0_r1000e10/eval/train_h40_n50_elatest -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E0+T3 s0 (epoch 10) | 45 px | 0.17 | 9.0 | — |

<!-- 2026-11-12 02:59 UTC; tau c=5 from T0 = 0.4866; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t3_perturb/0_r1000e10/eval/train_h40_n50_e3 -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E0+T3 s0 (epoch 3) | 108 px | 0.045 | 9.0 | — |

<!-- 2026-11-13 03:11 UTC; tau c=5 from T0 = 0.3938; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t1_unroll/0_r1000e10/eval/train_h40_n50_elatest -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E0+T1 s0 (epoch 10) | 104 px | 0.088 | 9.0 | — |

<!-- 2026-11-13 03:11 UTC; tau c=5 from T0 = 0.4866; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t1_unroll/0_r1000e10/eval/train_h40_n50_e3 -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E0+T1 s0 (epoch 3) | 134 px | 0.009 | 9.0 | — |

<!-- 2026-11-13 03:11 UTC; tau c=5 from T0 = 0.3938; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t2_consistency/0_r1000e10/eval/train_h40_n50_elatest,/home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t2_consistency/1_r1000e10/eval/train_h40_n50_elatest,/home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t2_consistency/2_r1000e10/eval/train_h40_n50_elatest -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E0+T2 s0-2 (epoch 10) | 144 ± 4 px | 0.007 ± 0.004 | 8.5 ± 0.9 | — |

<!-- 2026-11-13 03:12 UTC; tau c=5 from T0 = 0.4866; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t2_consistency/0_r1000e10/eval/train_h40_n50_e3,/home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t2_consistency/1_r1000e10/eval/train_h40_n50_e3,/home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t2_consistency/2_r1000e10/eval/train_h40_n50_e3 -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E0+T2 s0-2 (epoch 3) | 111 ± 7 px | 0.005 ± 0.008 | 9.0 ± 0.0 | — |

<!-- 2026-11-14 01:51 UTC; tau c=5 from T0 = 0.3938; dirs: outputs/pusht/e2_dino_ctrl/t0_onestep/0_r1000e10/eval/train_h40_n50_elatest -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E2+T0 s0 (epoch 10) | 106 px | 0.050 | 9.0 | 0.025 |

<!-- 2026-11-14 01:51 UTC; tau c=5 from T0 = 0.4866; dirs: outputs/pusht/e2_dino_ctrl/t0_onestep/0_r1000e10/eval/train_h40_n50_e3 -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E2+T0 s0 (epoch 3) | 166 px | 0.21 | 9.0 | 0.033 |

<!-- 2026-11-14 02:04 UTC; tau c=5 from T0 = 0.3938; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e2_dino_ctrl/t3_perturb/0_r1000e10/eval/train_h40_n50_elatest -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E2+T3 s0 (epoch 10) | 87 px | 0.38 | 9.0 | 0.032 |

<!-- 2026-11-14 02:04 UTC; tau c=5 from T0 = 0.4866; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e2_dino_ctrl/t3_perturb/0_r1000e10/eval/train_h40_n50_e3 -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E2+T3 s0 (epoch 3) | 130 px | 0.051 | 9.0 | 0.039 |

<!-- 2026-11-14 11:41 UTC; tau c=5 from T0 = 0.3938; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e2frozen_t3/t0_onestep/0_r1000e10/eval/train_h40_n50_elatest -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| transfer(t3)+T0 s0 (epoch 10) | 86 px | 0.042 | 9.0 | 0.032 |

<!-- 2026-11-14 11:42 UTC; tau c=5 from T0 = 0.4866; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e2frozen_t3/t0_onestep/0_r1000e10/eval/train_h40_n50_e3 -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| transfer(t3)+T0 s0 (epoch 3) | 156 px | 0.013 | 9.0 | 0.032 |

<!-- 2026-11-14 11:42 UTC; tau c=5 from T0 = 0.3938; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e2_dino_ctrl/t0_onestep/0_r1000e10/eval/train_h40_n50_elatest -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E2+T0 s0 (epoch 10) | 106 px | 0.050 | 9.0 | 0.025 |

<!-- 2026-11-14 11:42 UTC; tau c=5 from T0 = 0.4866; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e2_dino_ctrl/t0_onestep/0_r1000e10/eval/train_h40_n50_e3 -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E2+T0 s0 (epoch 3) | 166 px | 0.21 | 9.0 | 0.033 |

<!-- 2026-11-14 16:05 UTC; tau c=5 from T0 = 0.3938; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t2v2_consistency/0_r1000e10/eval/train_h40_n50_elatest -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E0+T2-v2 s0 (epoch 10) | 156 px | 0.009 | 8.9 | — |

<!-- 2026-11-14 16:05 UTC; tau c=5 from T0 = 0.4866; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e0_dino/t2v2_consistency/0_r1000e10/eval/train_h40_n50_e3 -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E0+T2-v2 s0 (epoch 3) | 114 px | 0.006 | 9.0 | — |

<!-- 2026-11-14 23:30 UTC; tau c=5 from T0 = 0.3938; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e2_dino_ctrl/t0_onestep/1_r1000e10/eval/train_h40_n50_elatest -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E2+T0 s1 (epoch 10) | 110 px | 0.039 | 9.0 | 0.026 |

<!-- 2026-11-14 23:31 UTC; tau c=5 from T0 = 0.4866; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e2_dino_ctrl/t0_onestep/1_r1000e10/eval/train_h40_n50_e3 -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E2+T0 s1 (epoch 3) | 116 px | 0.028 | 9.0 | 0.032 |

<!-- 2026-11-15 11:17 UTC; tau c=5 from T0 = 0.3938; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e2_dino_ctrl/t3_perturb/1_r1000e10/eval/train_h40_n50_elatest -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E2+T3 s1 (epoch 10) | 99 px | 0.39 | 9.0 | 0.031 |

<!-- 2026-11-15 11:17 UTC; tau c=5 from T0 = 0.4866; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e2_dino_ctrl/t3_perturb/1_r1000e10/eval/train_h40_n50_e3 -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E2+T3 s1 (epoch 3) | 89 px | 1.05 | 9.0 | 0.038 |

<!-- 2026-11-15 11:57 UTC; tau c=5 from T0 = 0.3938; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e2_dino_ctrl/t0_onestep/2_r1000e10/eval/train_h40_n50_elatest -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E2+T0 s2 (epoch 10) | 103 px | 0.059 | 9.0 | 0.027 |

<!-- 2026-11-15 11:57 UTC; tau c=5 from T0 = 0.4866; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e2_dino_ctrl/t0_onestep/2_r1000e10/eval/train_h40_n50_e3 -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E2+T0 s2 (epoch 3) | 90 px | 0.017 | 8.5 | 0.033 |

<!-- 2026-11-15 23:48 UTC; tau c=5 from T0 = 0.3938; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e2_dino_ctrl/t3_perturb/2_r1000e10/eval/train_h40_n50_elatest -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E2+T3 s2 (epoch 10) | 110 px | 0.034 | 9.0 | 0.031 |

<!-- 2026-11-15 23:49 UTC; tau c=5 from T0 = 0.4866; dirs: /home/rl12687/wm-long-horizon/outputs/pusht/e2_dino_ctrl/t3_perturb/2_r1000e10/eval/train_h40_n50_e3 -->
| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |
|---|---|---|---|---|
| E2+T3 s2 (epoch 3) | 112 px | 0.042 | 9.0 | 0.039 |
