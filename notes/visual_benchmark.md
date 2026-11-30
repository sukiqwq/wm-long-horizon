# Visual challenge suite v1

This is a custom, small robustness suite built on local PushT and Wall environments. It is not an established external benchmark, a full DINO-WM reproduction, or evidence from many independent environments. The purpose is to separate visual difficulty from physical difficulty, then compare observation adaptation with a fixed world model.

## First experiment

Configuration: `configs/experiment/visual_bench_pilot.yaml`. Runner: `python -m rswm.visual_bench`, with `PYTHONPATH=third_party/dino_wm:.` and `SDL_VIDEODRIVER=dummy`. Outputs: `outputs/visual_bench_pilot_v1`. All methods use the same initial/goal states, actions or planner budget, clean teacher, and environment-specific frozen dynamics checkpoint. Source files, selected tasks, layouts, configuration, and checkpoints are hashed before evaluation.

| Environment | Sample | Evaluation | Metric |
|---|---|---|---|
| PushT | Six new reachable tasks, two per translation/rotation/combined stratum | 7 visual conditions × 3 methods = 126 closed-loop controls; 50 raw control steps plus 50 stationary hold steps | Final block overlap; custom joint-position/angle success and >=95% overlap success reported separately |
| Wall | First 30 trajectories of the existing held-out test split | 6 visual conditions × 3 methods = 540 open-loop forecasts; horizons 1/3/5/9 at stride 5; additional teacher-forced one-step diagnostic | Euclidean position error, fixed-clean-target latent MSE, input feature MSE |

Wall uses a reused test split with newly constructed corruptions, not a new independent study population. No train or validation trajectory overlaps the test set. PushT uses newly generated seeds beginning at 14800000; selection uses physical criteria only. Goal images remain clean.

## Visual conditions

| Condition | Change | Training exposure | Boundary |
|---|---|---|---|
| Clean | Identity | Yes | Measures clean-scene regression |
| Static T | Opaque T anchored in image coordinates | Yes, 20%/40% initial foreground coverage | Does not move with or collide with the physical object |
| Moving T | Same T follows a fixed sinusoidal image-plane path | No temporal sequence training | PushT only; Wall H=1 observes no temporal occlusion context |
| Clutter | Two/five similar T shapes in PushT, red decoy dots in Wall | Yes | Rendered behind existing nonwhite pixels; no extra physical objects |
| Texture | Low/high contrast periodic colored background | Yes | Existing nonwhite object/wall pixels preserved |
| Blur | Gaussian blur, radius 1.2/2.8 image pixels | Yes | Does not alter state or action labels |
| Composed | Texture + static T + blur | No combinations in training | Tests a held-out combination, not entirely unseen corruption components |

Test planning/prediction uses strong severity; validation feature diagnostics include both mild and strong. Strong does not imply equal perceptual difficulty across corruption types or environments. Foreground for occluder calibration is the gray block in PushT, and central wall geometry plus red agent in Wall. These image-derived masks are available to the corruption renderer only, never to the learned models. Actual occlusion changes with motion and is logged for PushT.

All masks, clutter positions, texture phases, and time paths are seeded and shared across methods. Moving-T starts at the static-T position at the first controlled observation (raw step 10), but previous and future observations can differ. Layouts never follow the current object state. The original unmodified simulator generates physical transitions and metrics.

## Compared methods

1. Original frozen DINO representation.
2. Frozen DINO plus a contextual residual head: local, fixed 3×3 neighborhood, and global patch information; rank 8 bottleneck.
3. Dual-branch rank-4 Q/V LoRA in the final two DINO blocks, with a frozen reference branch.

The two adapters have exactly 12,288 trainable parameters, residual weight 0.1, and identical initial outputs. Both use 400 AdamW updates, batch 8, learning rate 3e-4, one training seed, and the same sampled examples. Their target is the original frozen DINO feature of the paired clean frame. Dynamics is not retrained. Matching parameters and update counts does not match FLOPs or function classes.

PushT adaptation uses 200 training trajectories × two frames; Wall uses 128 × two frames. Each frame supplies clean/static-T/clutter/texture/blur examples, with mild/strong severity balanced by frame and trajectory. Validation uses 20 separate trajectories in each environment, two frames, and both severities. The fixed final checkpoint is evaluated; no test-based checkpoint or hyperparameter choice is made.

## Wall position measurement

The frozen proprio embedding is affine: `e = W p + b`, with `W` of shape 10×2. Check that W has rank 2, then recover normalized position with `pinv(W) @ (e-b)` and undo train-set normalization. For a true embedded position this is exact up to floating-point error; the run asserts maximum coordinate roundtrip error below 1e-4. For a predicted embedding, it is the least-squares position. Patch predictions are averaged before this affine readout.

This reads the model's predicted proprio channel. It is not a visual probe and is not assumed to recover physical state from arbitrary visual features. Initial real proprioception is available, as in the original model; future proprioception comes from autoregressive prediction. Consequently Wall here measures robustness of prediction with visual scene context, not visual-only agent localization. Repeat-last-position and fixed-target feature errors accompany position error. No metric is subtracted by a probe floor.

## Execution and interpretation

Use no more than two healthy GPUs; GPU2 is excluded due to the known hardware fault. Each process has a 15% CUDA memory cap and an external 2100-second timeout. Before training, idle GPU7 became available; the recorded hardware amendment uses GPUs0/7 instead of initially listed0/1. Scientific settings and layouts did not change. Run training once per environment, then independent PushT evaluation shards and the Wall forecast evaluation. No unrelated jobs are stopped.

Commands after initialization/training:

```bash
python -m rswm.visual_bench pusht --shard 0
python -m rswm.visual_bench pusht --shard 1
python -m rswm.visual_bench wall
python -m rswm.visual_bench summarize
```

Evaluate each corruption separately, with paired changes relative to the frozen baseline and clean conditions. Do not pool repeated visual variants as independent task samples. Do not combine PushT overlap and Wall position error into a global score. Six PushT tasks, thirty Wall trajectories, and one adapter seed are a coverage pilot, not a robust generalization claim. Confirm interesting effects on fresh tasks and additional seeds before expanding training or choosing a method.


## First-run observations (after all evaluation, not selection rules)

The full v1 matrix completed and passed the independent audit. See `outputs/visual_bench_pilot_v1/report_zh.txt` and `benchmark_table.csv`. PushT static-T overlap improves65.27→82.03% with LoRA; texture improves50.03→75.24% with the head; held-out composition improves48.47→65.59% with the head. Each of these effects improves five of six tasks. Both methods have lower mean overlap under moving-T than the frozen baseline. Strong clutter remains difficult for every method and merits a prespecified mild/medium ladder in a separate follow-up.

Wall LoRA has small mean error reductions in all conditions, but this pilot predictor's clean error11.70 (LoRA11.53) is worse than repeat-last-position10.70. Treat this environment as a robustness diagnostic until a more competent clean baseline is established. Texture and blur do not increase its mean error, so those conditions should not be advertised as verified harder Wall tasks. These findings do not change the completed v1 protocol or remove unfavorable conditions.

## e2pred 臂与 fp32 复跑（seed 0/1）

分支 `exp/visual-bench-e2`（自 ec469fc）。配置 `configs/experiment/visual_bench_e2_s{0,1}.yaml`：与 pilot 相同的任务（task_seed 14800000，六个任务 id 14800002/05/08/13/26/53，与 pilot 的 paired_audit.json 一致；两个 seed 的 tasks.json、layouts.json 逐字节相同；按同一 seed 重新生成的任务与保存的初始/历史/目标状态一致），相同的 7 个条件和规划预算，`envs: [pusht]`（Wall 未跑），四臂 [baseline, head, lora, e2pred]，training_seed 0 / 1（batch_seed 8361 不变），规划全部 `RSWM_PLAN_FP32=1`（`rswm/pusht_control.plan` 的 fp16 autocast 关闭；controls_*.json 每行记 precision=fp32）。predictor 和 tail 在本机从作者 checkpoint 重建（`scripts/convert_official_pusht.py`，上游一步输出逐元素差 0.0；tail.pt sha256 与 pilot 报告一致，dynamics.pt 前 8 位一致、末 7 位不一致，见 experiments.md 2026-11-22）。

e2pred：与 lora 同构的 DualDinoLoRA（rank 4，blend 0.1，12 288 参数，同一初始化、同一 batch 索引流，batch_sha256 三臂一致），训练信号 = 冻结官方 predictor 的 teacher-forced 一步预测损失（`rswm.pilot.prediction_loss`，目标是适配后的下一帧特征，detach）+ 0.1 × 相对残差平方；输入为单帧例子对应的 4 帧窗口（间隔 5），4 帧同 layout、同 severity 施加干扰；不使用干净帧特征。400 步、batch 8、lr 3e-4。

PushT 平均最终块重合度 %（6 任务；括号内为改善任务数 /6，相对冻结基线）：

| 条件 | seed | 冻结基线 | head | lora | e2pred | e2pred−frozen | e2pred−lora |
|---|---|---|---|---|---|---|---|
| 干净 | 0 | 78.08 | 80.50 (3) | 81.83 (4) | 72.16 (2) | −5.92 | −9.67 |
| | 1 | 78.08 | 84.54 (4) | 79.28 (3) | 71.33 (2) | −6.75 | −7.95 |
| 静态 T | 0 | 66.63 | 69.94 (3) | 82.22 (5) | 71.65 (3) | +5.02 | −10.57 |
| | 1 | 66.63 | 76.22 (4) | 78.46 (4) | 61.50 (3) | −5.14 | −16.96 |
| 移动 T | 0 | 69.03 | 65.61 (3) | 66.06 (3) | 55.70 (2) | −13.33 | −10.36 |
| | 1 | 69.03 | 66.34 (4) | 58.40 (2) | 58.68 (3) | −10.34 | +0.29 |
| 相似物 | 0 | 20.12 | 18.50 (3) | 10.94 (1) | 29.18 (4) | +9.06 | +18.24 |
| | 1 | 20.12 | 18.44 (2) | 18.13 (2) | 36.99 (4) | +16.87 | +18.86 |
| 背景纹理 | 0 | 54.75 | 73.89 (4) | 61.83 (3) | 49.44 (3) | −5.31 | −12.39 |
| | 1 | 54.75 | 73.51 (4) | 61.63 (3) | 45.19 (3) | −9.56 | −16.44 |
| 模糊 | 0 | 74.72 | 74.28 (3) | 78.68 (4) | 66.18 (1) | −8.54 | −12.50 |
| | 1 | 74.72 | 74.59 (4) | 75.24 (4) | 56.71 (0) | −18.01 | −18.53 |
| 组合 | 0 | 51.57 | 64.08 (5) | 52.50 (3) | 39.88 (1) | −11.69 | −12.61 |
| | 1 | 51.57 | 62.73 (5) | 51.50 (3) | 40.36 (2) | −11.20 | −11.13 |

冻结基线不含训练 seed，两个 seed 的 168 次 control 里 baseline 的 42 次逐次相同。逐任务差在 `outputs/visual_bench_e2_s{0,1}/paired_e2pred.json` 和 report_zh.txt。

与 pilot 的 fp16 数并排（pilot 的 head / lora 是他训练的适配器；本次是 fp32 规划 + 重训适配器，两处差异不可拆分）：冻结基线 pilot 78.52 / 65.27 / 69.03 / 15.54 / 50.03 / 72.88 / 48.47 vs 本次 78.08 / 66.63 / 69.03 / 20.12 / 54.75 / 74.72 / 51.57（顺序同表）；head pilot 80.50 / 69.18 / 65.79 / 19.31 / 75.24 / 72.69 / 65.59 vs 本次 seed 0 80.50 / 69.94 / 65.61 / 18.50 / 73.89 / 74.28 / 64.08；lora pilot 80.59 / 82.03 / 64.72 / 10.75 / 61.70 / 79.77 / 52.09 vs 本次 seed 0 81.83 / 82.22 / 66.06 / 10.94 / 61.83 / 78.68 / 52.50。

e2pred 训练诊断（两个 seed 几乎相同）：相对残差 0.12 (step 100) → 0.175 / 0.176 (step 400)；step 400 的同 batch 预测损失 0.430 / 0.432，冻结特征为 0.390；验证集"干扰输入 → 干净特征" MSE 1.129 → 1.269 / 1.273（head 1.129 → 0.692 / 0.707，lora → 0.916 / 0.902）；塌缩检查（20 条验证轨迹帧间方差比）干净 0.871 / 0.867，4 种训练干扰 0.859–0.879，均未低于 0.5。

运行：调度器 `scripts/server/sched.sh`，GPU 0/4/5（1、3 被他人占用，2 排除），每进程 15 % 显存上限，实际 0.9 GB；训练 145 s（峰值 3.2 GB），每个 shard 84 次 control、每次 35–39 s、50–61 min；两个 seed 共 2026-11-22 22:11 → 11-23 00:09 UTC。pilot 的 results.json 没有每次 control 的 seconds，时长估计来自本次冒烟跑（35.7 s/次）。s0 shard 1（GPU 0）和 s1 shard 0（GPU 4）运行期间，同卡被他人的进程占到 44.8 / 45.0 GB（gpu_peak 采样），我们的作业未受影响（rc 0，用时略长：61 / 57 min vs 50 min）。


## 探针：干扰对信息的破坏与适配器的修复

分支 `exp/visual-bench-probe`（自 4adf7f8）。代码 `rswm/visual_bench_probe.py`，配置 `configs/experiment/visual_bench_probe.yaml`，输出 `outputs/visual_bench_probe/`（report.md、results.json、table_{A,B}_{valid,heldout}.csv、scatter_{A,B}.png、cells/*.json、adapters.json、prepare.json）。
适配器权重：visual_bench_e2_s0 / s1 本地训好的 head / lora / e2pred 六个 tail.pt 都在，sha256 与各自 training.json 的 checkpoint_sha256 一致（adapters.json），没有重训。
特征 = 适配后进入 predictor 的 z（196 × 384），与规划时 `rswm.pusht_control.visual` 同一条链（冻结 DINOv2 ViT-S/14 前 10 块 → tail / 适配器），取 `data/pusht_noise` 的数据集帧（frameskip-5 网格）。
帧集按主线探针协议：拟合 = `configs/eval_sets/probe_setting.json` 的 n* = 1600 条 train 轨迹（165 场景，全部网格帧，41 119 帧）；留出 = 其 100 条 check 轨迹（20 场景，2 340 帧）；评估 = valid 21 条轨迹（21 场景，512 帧）。每帧一个 layout（seed = 基数 + tid × 256 + 帧序号）和一个严重度：拟合帧 mild/strong 按固定 seed 83000000 各半（20 743 / 20 376），留出与 valid 帧一律 strong（与 visual_bench 的 eval_severity 相同）；同一帧在七个臂下的干扰逐字节相同（cells/*.json 记录了干扰帧的 sha256）。moving_t 的时间参数 = 原始帧序号。
核对：frozen 在 clean valid 512 帧上的特征喂 `probes/pusht_e0_n1600`，位置误差 3.167 px；用主线自己的 encode 路径（作者 VWorldModel.encode_obs + 数据集 transform）在同一组帧上也是 3.167 px（差 9e-6 px，fp16 特征最大差 0.016），token 格式与归一化一致。eval_tables 里的 2.94 / 3.02 px 分别是曲线探针（另一次拟合）和滑动窗口帧上的值，不是这 512 帧；pusht_e0_n1600 这个探针在全部 valid 网格帧上的底线就是 3.17 px。
协议 A = 该干净探针不重训直接套用；协议 B = 每个 臂 × 条件 在自己的拟合帧特征上重拟（probe.py 默认：60 epoch、batch 256、lr 1e-3、hidden/patch 128、内部 10 % 轨迹留出、torch seed 0）。位置误差 px（512 px 世界坐标，agent 与 block 两关键点平均欧氏距离），角度误差 rad；场景均值，[ ] 为 10 000 次场景 bootstrap 95 % CI（seed 0）。

**表 1（协议 B，逐格重拟，valid，位置误差 px）**

| 条件 | frozen | head_s0 | lora_s0 | e2pred_s0 | head_s1 | lora_s1 | e2pred_s1 |
|---|---|---|---|---|---|---|---|
| clean | 3.04 [2.77, 3.33] | 3.05 [2.81, 3.29] | 2.99 [2.78, 3.20] | 2.97 [2.75, 3.19] | 2.97 [2.75, 3.20] | 2.94 [2.74, 3.15] | 3.04 [2.78, 3.33] |
| static_t | 6.21 [5.69, 6.79] | 6.32 [5.84, 6.82] | 6.26 [5.77, 6.78] | 6.29 [5.80, 6.80] | 6.18 [5.70, 6.70] | 6.32 [5.86, 6.79] | 6.33 [5.83, 6.83] |
| moving_t | 6.03 [5.59, 6.53] | 5.87 [5.44, 6.30] | 5.95 [5.53, 6.39] | 5.93 [5.47, 6.41] | 5.89 [5.48, 6.30] | 5.93 [5.52, 6.34] | 5.96 [5.49, 6.46] |
| clutter | 4.55 [4.25, 4.84] | 4.50 [4.19, 4.80] | 4.50 [4.19, 4.77] | 4.36 [4.08, 4.62] | 4.55 [4.20, 4.88] | 4.46 [4.17, 4.74] | 4.29 [3.99, 4.58] |
| texture | 3.31 [3.11, 3.50] | 3.34 [3.16, 3.51] | 3.30 [3.08, 3.52] | 3.26 [3.05, 3.46] | 3.30 [3.08, 3.51] | 3.23 [3.04, 3.42] | 3.30 [3.09, 3.51] |
| blur | 2.95 [2.66, 3.25] | 3.02 [2.72, 3.33] | 3.04 [2.75, 3.35] | 2.99 [2.72, 3.29] | 2.96 [2.65, 3.31] | 2.99 [2.74, 3.25] | 3.05 [2.74, 3.41] |
| composed | 7.03 [6.52, 7.57] | 6.83 [6.23, 7.45] | 7.05 [6.52, 7.63] | 6.84 [6.28, 7.40] | 6.86 [6.24, 7.51] | 6.90 [6.32, 7.53] | 6.84 [6.27, 7.40] |

frozen 行相对 clean 底线 3.04 px 的倍数：static_t 2.05×、moving_t 1.99×、clutter 1.50×、texture 1.09×、blur 0.97×、composed 2.32×。同一条件下七个臂的 B 误差差不到 0.3 px，CI 全部重叠。

**表 2（协议 A，干净探针直接套用，valid，位置误差 px）**

| 条件 | frozen | head_s0 | lora_s0 | e2pred_s0 | head_s1 | lora_s1 | e2pred_s1 |
|---|---|---|---|---|---|---|---|
| clean | 3.15 [2.96, 3.34] | 3.43 [3.19, 3.69] | 3.47 [3.27, 3.66] | 5.31 [5.02, 5.59] | 3.51 [3.27, 3.77] | 3.31 [3.09, 3.53] | 5.20 [4.90, 5.48] |
| static_t | 13.19 [12.40, 14.03] | 12.98 [12.11, 13.89] | 13.47 [12.61, 14.38] | 14.28 [13.34, 15.30] | 13.13 [12.25, 14.05] | 12.97 [12.11, 13.82] | 14.12 [13.15, 15.19] |
| moving_t | 13.44 [12.48, 14.42] | 13.27 [12.29, 14.29] | 13.80 [12.86, 14.76] | 14.41 [13.44, 15.45] | 13.42 [12.46, 14.42] | 13.30 [12.34, 14.25] | 14.34 [13.38, 15.38] |
| clutter | 44.67 [41.04, 48.29] | 33.93 [31.15, 36.85] | 40.68 [37.35, 44.21] | 41.42 [38.25, 44.62] | 37.05 [34.09, 40.17] | 38.48 [35.27, 41.86] | 41.80 [38.48, 45.13] |
| texture | 6.72 [6.26, 7.20] | 6.63 [6.17, 7.10] | 7.47 [6.89, 8.09] | 8.82 [8.26, 9.41] | 6.82 [6.34, 7.30] | 7.26 [6.69, 7.87] | 8.55 [7.96, 9.18] |
| blur | 8.06 [7.53, 8.69] | 7.54 [6.99, 8.21] | 7.44 [6.98, 7.99] | 8.90 [8.38, 9.51] | 7.57 [7.03, 8.22] | 7.27 [6.78, 7.87] | 8.77 [8.27, 9.38] |
| composed | 27.29 [25.85, 28.72] | 22.04 [20.83, 23.23] | 24.36 [23.17, 25.56] | 27.10 [25.37, 28.86] | 22.07 [20.87, 23.29] | 25.19 [23.98, 26.45] | 27.60 [25.78, 29.44] |

相对 frozen 的变化（协议 A，valid，%）：

| 条件 | head_s0 | lora_s0 | e2pred_s0 | head_s1 | lora_s1 | e2pred_s1 |
|---|---|---|---|---|---|---|
| clean | +9.0 | +10.0 | +68.4 | +11.5 | +5.1 | +64.9 |
| static_t | -1.6 | +2.1 | +8.3 | -0.5 | -1.7 | +7.0 |
| moving_t | -1.3 | +2.7 | +7.2 | -0.2 | -1.1 | +6.6 |
| clutter | -24.0 | -8.9 | -7.3 | -17.1 | -13.8 | -6.4 |
| texture | -1.4 | +11.2 | +31.3 | +1.4 | +8.0 | +27.2 |
| blur | -6.4 | -7.7 | +10.4 | -6.0 | -9.8 | +8.8 |
| composed | -19.3 | -10.8 | -0.7 | -19.1 | -7.7 | +1.1 |

角度误差（rad）、留出 20 场景的同一组表在 report.md；留出场景与 valid 的数字走向一致（例如协议 A clutter：frozen 48.4，head 37.7 / 40.9，lora 44.5 / 42.2，e2pred 44.5 / 44.9）。

**散点（探针误差 valid vs visual_bench_e2 最终重合度；49 点 = frozen 7 条件 + 3 适配器 × 2 seed × 7 条件；点 bootstrap 10 000 次）**：协议 A Spearman ρ = -0.758，95 % CI [-0.882, -0.560]；协议 B ρ = -0.399，CI [-0.618, -0.115]（scatter_A.png / scatter_B.png）。协议 A 的散点里 clutter 的七个点（探针误差 34–45 px，重合度 11–37 %）和 composed 的七个点（22–28 px）在右下，其余五个条件集中在 3–15 px、45–85 %。

**e2pred 在相似物（clutter）条件下（只记录）**：协议 A frozen 44.67 [41.04, 48.29]，e2pred_s0 41.42 [38.25, 44.62]，e2pred_s1 41.80 [38.48, 45.13]；协议 B frozen 4.55 [4.25, 4.84]，e2pred_s0 4.36 [4.08, 4.62]，e2pred_s1 4.29 [3.99, 4.58]。

预注册规则的对号在 hypotheses.md（同名小节）。

运行：调度器 `scripts/server/sched.sh`，作业 `scripts/server/jobs_visual_bench_probe.json`（prepare → 7 个条件作业 → analyze），GPU 0/1/4（2 排除，3/5 被他人占用），同时最多两张卡；prepare 4 min（解码 + layout 32 进程 + 核对），每个条件作业 650–709 s（七个臂：特征 + 拟合 + 评估各 85–93 s），显存峰值 13.3 GB（35 % 上限），全部 rc 0 无重试；2026-11-23 04:00 → 04:52 UTC。冒烟（40 条轨迹、3 条件、5 epoch）先跑通一次，analyze 因冒烟配置没有 clutter 条件失败过一次，改成条件判断后以新作业 id 重跑通过。特征缓存、干扰帧缓存和协议 B 的探针权重在 outputs/visual_bench_probe/cache/，不提交。

## random_t 条件与重训（seed 0/1）

分支 `exp/visual-bench-random`（自 exp/visual-bench-probe 7de57a7）。新条件 random_t：static/moving T 的同一遮挡物（同一 layout 的形状、角度、尺度），中心按高斯随机游走移动：每个 env 步 x_{t+1} = x_t + N(0, σ²)（两个坐标独立），越界在 [16, 224−16] px 内反射；σ = strong 尺度遮挡物尺寸（多边形包围盒长宽均值）的一半 / √5，即一个 frameskip（5 步）内的位移标准差 = 遮挡物尺寸的一半。每个 episode 的 RNG 由 (task id, task seed) 派生（walk_seed = (id·1000003 + seed) mod (2³¹−1)），数据集帧按 layout seed 派生，训练窗口（e2pred 的 3+1 帧、步长 5）内沿同一游走；目标帧与 moving_t 同样处理（干净）。六个任务的 σ（px / env 步；括号内为 strong 遮挡物尺寸 px，5 步位移标准差 px）：14800002 11.48 (51.4, 25.7)、14800005 8.97 (40.1, 20.1)、14800008 9.73 (43.5, 21.8)、14800013 12.63 (56.5, 28.2)、14800026 12.49 (55.8, 27.9)、14800053 10.13 (45.3, 22.7)。两个 episode（任务 14800002、14800008）的 raw 步 10–55（每 5 步）帧图在 `outputs/visual_bench_random_s{0,1}/pusht/random_t_preview/`（`random_t_preview.png` 拼图、`walk.json` 中心轨迹），两个 seed 的 layout 和 walk_seed 完全相同（analysis.json：layouts_identical_to_other_seed = true；与 e2 的 layout 除新增 walk_seed 外相同，任务 id 相同）。

配置 `configs/experiment/visual_bench_random_s{0,1}.yaml`：训练混合 = clean / static_t / clutter / texture / blur / random_t 等比例（e2 为前五种），head / lora / e2pred 各用 training seed 0、1 重训（400 步，12 288 参数，三臂 batch_sha256 一致；e2pred 的预测器与冻结权重核对 unchanged），八个条件 × 4 臂 × 6 任务 = 192 次 fp32 规划每 seed，其余与 visual_bench_e2 相同。冒烟配置 `visual_bench_random_smoke.yaml`（任务 seed 14900000，三条件三臂）先跑通：frozen clean 84.95 与 e2 冒烟一致。

PushT 平均最终块重合度 %（6 任务；括号内为改善任务数 /6，相对冻结基线；两个 seed 分开看）：

| 条件 | seed | 冻结基线 | head | lora | e2pred | e2pred−frozen | e2pred−lora |
|---|---|---|---|---|---|---|---|
| 干净 | 0 | 78.08 | 78.92 (3) | 81.77 (4) | 72.56 (2) | −5.53 | −9.21 |
|  | 1 | 78.08 | 82.02 (3) | 80.86 (4) | 74.19 (2) | −3.89 | −6.67 |
| 静态 T | 0 | 66.63 | 76.35 (2) | 67.97 (4) | 66.67 (4) | +0.04 | −1.30 |
|  | 1 | 66.63 | 69.15 (5) | 71.37 (3) | 62.96 (2) | −3.67 | −8.41 |
| 移动 T | 0 | 69.03 | 61.80 (4) | 62.70 (2) | 55.94 (3) | −13.09 | −6.76 |
|  | 1 | 69.03 | 61.97 (3) | 64.70 (2) | 57.33 (2) | −11.69 | −7.36 |
| 相似物 | 0 | 20.12 | 25.38 (4) | 11.82 (1) | 27.82 (3) | +7.70 | +16.00 |
|  | 1 | 20.12 | 23.07 (2) | 16.92 (4) | 25.48 (3) | +5.36 | +8.56 |
| 背景纹理 | 0 | 54.75 | 72.51 (4) | 60.98 (3) | 48.57 (3) | −6.18 | −12.41 |
|  | 1 | 54.75 | 72.92 (5) | 61.09 (3) | 45.74 (3) | −9.00 | −15.34 |
| 模糊 | 0 | 74.72 | 73.95 (3) | 79.71 (4) | 60.24 (0) | −14.48 | −19.46 |
|  | 1 | 74.72 | 75.77 (3) | 73.61 (3) | 62.54 (1) | −12.18 | −11.08 |
| 组合 | 0 | 51.57 | 59.06 (4) | 52.22 (3) | 38.71 (1) | −12.86 | −13.51 |
|  | 1 | 51.57 | 61.53 (4) | 61.05 (4) | 33.55 (0) | −18.01 | −27.50 |
| 随机游走 T | 0 | 46.21 | 48.82 (3) | 42.27 (2) | 44.10 (2) | −2.11 | +1.83 |
|  | 1 | 46.21 | 41.66 (1) | 44.25 (1) | 41.28 (1) | −4.92 | −2.96 |

冻结基线不含训练 seed，与 visual_bench_e2 同条件逐次相同（最大差 1.4e−14）。逐任务差在 `outputs/visual_bench_random_s{0,1}/paired_e2pred.json` 和 report_zh.txt。random_t 逐任务 e2pred−frozen：seed 0 为 −2.5 / −3.9 / −1.9 / +32.7 / +2.3 / −39.4（任务 02/05/08/13/26/53），seed 1 为 −5.5 / −13.9 / −2.5 / +23.0 / −0.1 / −30.6；e2pred−lora：seed 0 +6.1 / +9.7 / −7.0 / +17.2 / +13.9 / −29.0，seed 1 +1.7 / −12.8 / −1.5 / +2.6 / +12.4 / −20.2。

原六条件与 visual_bench_e2 同 seed 并排（任务、layout、规划器、精度、适配器结构、训练步数、batch 索引流都相同；唯一差异来源是训练混合多了 random_t）：

| 条件 | seed | head 本次 / e2 / 差 | lora 本次 / e2 / 差 | e2pred 本次 / e2 / 差 |
|---|---|---|---|---|
| 干净 | 0 | 78.92 / 80.50 / −1.58 | 81.77 / 81.83 / −0.06 | 72.56 / 72.16 / +0.39 |
|  | 1 | 82.02 / 84.54 / −2.52 | 80.86 / 79.28 / +1.58 | 74.19 / 71.33 / +2.86 |
| 静态 T | 0 | 76.35 / 69.94 / +6.41 | 67.97 / 82.22 / −14.25 | 66.67 / 71.65 / −4.98 |
|  | 1 | 69.15 / 76.22 / −7.07 | 71.37 / 78.46 / −7.09 | 62.96 / 61.50 / +1.47 |
| 移动 T | 0 | 61.80 / 65.61 / −3.81 | 62.70 / 66.06 / −3.36 | 55.94 / 55.70 / +0.24 |
|  | 1 | 61.97 / 66.34 / −4.36 | 64.70 / 58.40 / +6.30 | 57.33 / 58.68 / −1.35 |
| 相似物 | 0 | 25.38 / 18.50 / +6.88 | 11.82 / 10.94 / +0.88 | 27.82 / 29.18 / −1.36 |
|  | 1 | 23.07 / 18.44 / +4.63 | 16.92 / 18.13 / −1.21 | 25.48 / 36.99 / −11.51 |
| 背景纹理 | 0 | 72.51 / 73.89 / −1.39 | 60.98 / 61.83 / −0.86 | 48.57 / 49.44 / −0.87 |
|  | 1 | 72.92 / 73.51 / −0.59 | 61.09 / 61.63 / −0.55 | 45.74 / 45.19 / +0.55 |
| 模糊 | 0 | 73.95 / 74.28 / −0.33 | 79.71 / 78.68 / +1.03 | 60.24 / 66.18 / −5.93 |
|  | 1 | 75.77 / 74.59 / +1.18 | 73.61 / 75.24 / −1.62 | 62.54 / 56.71 / +5.82 |
| 组合 | 0 | 59.06 / 64.08 / −5.03 | 52.22 / 52.50 / −0.27 | 38.71 / 39.88 / −1.17 |
|  | 1 | 61.53 / 62.73 / −1.20 | 61.05 / 51.50 / +9.56 | 33.55 / 40.36 / −6.81 |
FROZEN_MAXDIFF 1.42e-14

e2pred 训练诊断（两个 seed）：相对残差 0.119 / 0.122 (step 100) → 0.176 / 0.178 (step 400)；step 400 同 batch 预测损失 0.5101 / 0.5108，冻结特征 0.4818（e2 的 batch 为 0.430 / 0.432 vs 0.390；本次 batch 含 random_t 窗口，不能直接比）；残差惩罚 0.0031 / 0.0032；验证集"干扰输入 → 干净特征" MSE 1.013 → 1.164 / 1.168（e2pred 不优化此量；head 1.013 → 0.640 / 0.646，lora → 0.829 / 0.823）。塌缩检查（20 条验证轨迹，适配特征帧间方差 / 冻结特征帧间方差）：clean 0.869 / 0.867，static_t 0.868 / 0.866，clutter 0.879 / 0.876，texture 0.859 / 0.856，blur 0.870 / 0.866，random_t 0.868 / 0.866，均未标红（阈值 0.5）。

运行：调度器 `scripts/server/sched.sh`，作业 `scripts/server/jobs_visual_bench_random.json`；init 1 min（CPU），训练 GPU 0 / 4 各 256 s（与规划臂同卡，gpu_peak 文件记的是整卡峰值 32.1 GB，不是本进程）；四个 pusht shard（每 shard 96 次 control）05:44–05:45 → 08:43–08:57 UTC，每次 control 114–117 s（每张卡同时有一个规划臂和两个 shard；e2 单独占卡时 35–39 s）；summarize + analyze 各 1 min。08:18 UTC 调度器重启（MAX_GPUS 2 → 4），四个 shard 按 pid 重新接管，完成时 rc 记为 None，以 success_file（pusht/DONE_0、DONE_1）判定完成；无失败、无重试。05:37 → 08:58 UTC。

## 预测器侧适应（predft / joint，seed 0/1）

分支 `exp/visual-bench-predft`（自 exp/visual-bench-random 2579002）。配置 `configs/experiment/visual_bench_predft_s{0,1}.yaml`：任务（task_seed 14800000）、layout、8 个条件、训练混合（clean / static_t / clutter / texture / blur / random_t 等比例）、batch 索引流、规划器、fp32 都与 visual_bench_random 相同；本次只跑 predft 和 joint 两臂，frozen / head / lora / e2pred 的数引用 `outputs/visual_bench_random_s{0,1}`（baseline_reference，同训练 seed，不重跑）。
- predft（`rswm/models/predictor_lora.py`，notes/dino_wm_patches.md §10）：编码器与 tail 冻结（特征与冻结基线逐位相同）；预测器 Dynamics.f 六个 block 的 to_qkv 的 Q、V 加 rank 4 LoRA（68 544 参数，B 零初始化，初始化时输出与冻结预测器逐位相同）+ 所有 LayerNorm 仿射参数（10 504），共 79 048 可训参数 / 20 191 304；损失 = rswm.pilot.prediction_loss（teacher-forced 一步），输入 = 训练混合的干扰 4 帧窗口（与 e2pred 同一窗口与 batch 流），目标 = 冻结编码器的下一帧特征；400 步、batch 8、lr 3e-4、AdamW、wd 0.01；预测器 eval 模式（dropout 关）。
- joint：predft 的预测器 LoRA + e2pred 的编码器 DualDinoLoRA（rank 4、blend 0.1，12 288 参数）联合训练（91 336 可训参数），损失 = 预测损失 + 0.1·‖z − z_frozen‖²/‖z_frozen‖²，目标 = 适配后下一帧特征（detach）。
- 评估时每臂加载自己的预测器（predft / joint）或冻结预测器（引用臂），predictor.pt / tail.pt 的 sha256 与 training.json 核对；规划前后 tensor_hash 不变（verification_*.json adapted_predictors_unchanged）。

PushT 平均最终块重合度 %（6 任务；括号内为相对冻结基线的改善任务数 /6；两个 seed 分开看；frozen / head / lora / e2pred 为 visual_bench_random 同 seed 的数）：

| 条件 | seed | 冻结基线 | head | lora | e2pred | predft | joint | predft−frozen | joint−predft | joint−frozen |
|---|---|---|---|---|---|---|---|---|---|---|
| 干净 | 0 | 78.08 | 78.92 | 81.77 | 72.56 | 75.83 (3) | 76.74 (2) | −2.25 | +0.91 | −1.35 |
|  | 1 | 78.08 | 82.02 | 80.86 | 74.19 | 74.72 (2) | 71.33 (2) | −3.37 | −3.38 | −6.75 |
| 静态 T | 0 | 66.63 | 76.35 | 67.97 | 66.67 | 54.79 (1) | 53.34 (1) | −11.85 | −1.45 | −13.29 |
|  | 1 | 66.63 | 69.15 | 71.37 | 62.96 | 50.28 (1) | 49.64 (1) | −16.36 | −0.64 | −17.00 |
| 移动 T | 0 | 69.03 | 61.80 | 62.70 | 55.94 | 43.57 (1) | 51.91 (1) | −25.46 | +8.34 | −17.12 |
|  | 1 | 69.03 | 61.97 | 64.70 | 57.33 | 44.11 (1) | 46.73 (0) | −24.92 | +2.62 | −22.30 |
| 相似物 | 0 | 20.12 | 25.38 | 11.82 | 27.82 | 24.65 (4) | 26.67 (5) | +4.53 | +2.02 | +6.55 |
|  | 1 | 20.12 | 23.07 | 16.92 | 25.48 | 20.02 (2) | 32.05 (5) | −0.10 | +12.03 | +11.93 |
| 背景纹理 | 0 | 54.75 | 72.51 | 60.98 | 48.57 | 29.50 (1) | 29.72 (1) | −25.25 | +0.22 | −25.03 |
|  | 1 | 54.75 | 72.92 | 61.09 | 45.74 | 21.82 (1) | 24.60 (1) | −32.93 | +2.78 | −30.14 |
| 模糊 | 0 | 74.72 | 73.95 | 79.71 | 60.24 | 39.31 (0) | 38.88 (0) | −35.41 | −0.44 | −35.84 |
|  | 1 | 74.72 | 75.77 | 73.61 | 62.54 | 40.35 (0) | 40.56 (0) | −34.37 | +0.21 | −34.16 |
| 组合 | 0 | 51.57 | 59.06 | 52.22 | 38.71 | 21.26 (1) | 22.69 (1) | −30.30 | +1.43 | −28.87 |
|  | 1 | 51.57 | 61.53 | 61.05 | 33.55 | 20.69 (1) | 21.94 (1) | −30.88 | +1.26 | −29.62 |
| 随机游走 T | 0 | 46.21 | 48.82 | 42.27 | 44.10 | 37.97 (3) | 45.17 (3) | −8.23 | +7.20 | −1.04 |
|  | 1 | 46.21 | 41.66 | 44.25 | 41.28 | 43.52 (3) | 47.76 (3) | −2.69 | +4.24 | +1.55 |

predft − head / lora / e2pred（只记录）：seed 0 在 static_t −21.6 / −13.2 / −11.9，texture −43.0 / −31.5 / −19.1，composed −37.8 / −31.0 / −17.5；seed 1 在 static_t −18.9 / −21.1 / −12.7，texture −51.1 / −39.3 / −23.9，composed −40.8 / −40.4 / −12.9；clean −3.1 / −5.9 / +3.3（seed 0）、−7.3 / −6.2 / +0.5（seed 1）。逐任务差在 `outputs/visual_bench_predft_s{0,1}/paired_predft.json` 与 report_zh.txt；predft−frozen 的逐任务差在 blur 六个任务全负（−14.6 … −45.6 / −21.8 … −43.0），在 texture / composed 各有一个任务为正（+34.3 / +6.3，+28.2 / +5.6），其余全负。

训练诊断（每 100 步；"同 batch 冻结预测器"= 同一干扰 batch 下冻结预测器的预测损失；"干净验证"= 20 条验证轨迹 × 2 锚点的干净 4 帧窗口）：

| 臂 | seed | step 100 / 200 / 300 / 400 训练预测损失 | 同 batch 冻结预测器 | 干净验证预测损失（本臂） | 干净验证冻结预测器+冻结特征 |
|---|---|---|---|---|---|
| predft | 0 | 0.1733 / 0.2546 / 0.2730 / 0.2617 | 0.1815 / 0.5927 / 0.7968 / 0.4818 | 0.0723 / 0.0727 / 0.0718 / 0.0717 | 0.0603 |
|  | 1 | 0.1730 / 0.2532 / 0.2723 / 0.2616 | 同上 | 0.0725 / 0.0727 / 0.0717 / 0.0717 | 0.0603 |
| joint | 0 | 0.1844 / 0.2593 / 0.2865 / 0.2703 | 同上 | 0.0830 / 0.0797 / 0.0845 / 0.0814 | 0.0603 |
|  | 1 | 0.1845 / 0.2593 / 0.2856 / 0.2677 | 同上 | 0.0835 / 0.0798 / 0.0835 / 0.0811 | 0.0603 |

predft 在干扰训练 batch 上的预测损失比冻结预测器低 46 %（step 400：0.262 vs 0.482），但干净验证窗口的预测损失比冻结预测器高 19 %（0.0717 vs 0.0603），且 400 步内几乎不再下降（0.0723 → 0.0717）：适应在干扰输入上拟合了什么，但在干净输入上是退化的。joint：相对残差 0.081 / 0.082 (step 100) → 0.082 / 0.080 (step 400)，残差惩罚约 0.0007；干净验证下"冻结预测器 + 适配特征"0.0901 / 0.0889、"适配预测器 + 冻结特征"0.0899 / 0.0888，都高于本臂 0.0814 / 0.0811，更高于冻结的 0.0603；帧间方差比（适配 / 冻结）clean 0.986 / 0.977、static_t 0.988 / 0.978、clutter 1.010 / 0.991、texture 1.001 / 0.987、blur 0.987 / 0.976、random_t 0.993 / 0.981，均未标红（阈值 0.5）；验证集"干扰输入 → 干净特征" MSE 1.013 → 1.051 / 1.053（不优化此量；e2pred 为 1.164 / 1.168）。

joint 特征的探针协议 A（`rswm/visual_bench_probe.py apply_a`，主线干净探针 pusht_e0_n1600 直接套用于 valid 的干扰帧，7 个原条件，帧与探针实验逐位相同；位置误差 px，21 场景均值 [场景 bootstrap 95 % CI]；e2pred 用 visual_bench_random 同 seed 的权重；完整表 `outputs/visual_bench_predft_probe/table_A.md`）：

| 条件 | frozen | joint s0 | joint s1 | e2pred(random) s0 | e2pred(random) s1 | joint−frozen s0 / s1 | joint−e2pred s0 / s1 |
|---|---|---|---|---|---|---|---|
| clean | 3.15 [2.96, 3.34] | 3.97 [3.76, 4.20] | 3.81 [3.61, 4.04] | 5.11 [4.81, 5.41] | 5.04 [4.73, 5.34] | +0.82 / +0.66 | −1.14 / −1.22 |
| static_t | 13.19 [12.39, 14.05] | 13.77 [12.93, 14.59] | 13.82 [13.01, 14.63] | 14.06 [13.09, 15.10] | 13.93 [12.97, 14.96] | +0.57 / +0.63 | −0.29 / −0.11 |
| moving_t | 13.44 [12.52, 14.41] | 13.92 [12.99, 14.88] | 14.05 [13.12, 15.03] | 14.19 [13.20, 15.21] | 14.16 [13.17, 15.19] | +0.48 / +0.61 | −0.26 / −0.11 |
| clutter | 44.67 [41.04, 48.31] | 47.94 [44.23, 51.71] | 47.70 [44.00, 51.41] | 41.32 [37.98, 44.58] | 41.86 [38.43, 45.25] | +3.27 / +3.03 | +6.62 / +5.84 |
| texture | 6.72 [6.26, 7.20] | 7.61 [7.03, 8.23] | 7.83 [7.25, 8.45] | 8.53 [7.98, 9.09] | 8.15 [7.58, 8.75] | +0.89 / +1.11 | −0.92 / −0.33 |
| blur | 8.06 [7.54, 8.68] | 7.86 [7.37, 8.42] | 8.24 [7.73, 8.82] | 8.77 [8.25, 9.42] | 8.55 [8.05, 9.21] | −0.20 / +0.19 | −0.91 / −0.31 |
| composed | 27.29 [25.88, 28.75] | 26.64 [25.18, 28.12] | 27.38 [25.95, 28.82] | 27.42 [25.69, 29.21] | 27.51 [25.71, 29.38] | −0.65 / +0.09 | −0.78 / −0.13 |

frozen 的复算与探针实验（outputs/visual_bench_probe）七个条件逐位一致（3.151 / 13.193 / 13.444 / 44.668 / 6.720 / 8.059 / 27.295）。joint 的编码器旁路把探针误差相对 frozen 抬高 0.5–1.1 px（clutter +3.0 / +3.3），比 random 的 e2pred 低 0.1–1.2 px（clutter 高 5.8 / 6.6）；它的旁路残差 0.08 比 e2pred 的 0.18 小一半，位置信息的损失也相应较小。

summarize 阶段的处理：`rswm.visual_bench.summarize` 要求本次 tasks.json 与引用 run 的文件完全相等；两 seed 的首次 summarize（作业 vbpred_s{0,1}_summarize，2026-11-23 20:36 UTC）都因任务 14800008 的派生指标 initial_metrics.coverage / physical.initial_coverage 浮点末位不同（0.4000509219067945 vs 0.40005092190679453；id、seed、初始 / 目标 / 历史状态、动作、参考轨迹、layout 全部相同）而断言失败（FAILED_summarize_None_None.txt 保留）。visual_bench.py 被协议哈希锁定，故新增 `rswm/visual_bench_compare.py`（任务定义字段精确相等、派生浮点指标 atol 1e-6，定义字段改动会被拒绝）和 `scripts/visual_bench_summarize_predft.py`（与原 summarize 逐行相同，只把该比较换成宽容版，哈希检查照旧，results.json 的 baseline_reference 记录 tasks_equivalent 报告），以新 id vbpred_s{0,1}_summarize_r2 重跑一次通过（2026-11-24 04:24 UTC）。`scripts/analyze_visual_bench_predft.py` 同样改用该比较，并只把 DONE 之后出现的 FAILED 文件视为失败。

运行：作业 `scripts/server/jobs_visual_bench_predft.json`（+ `jobs_visual_bench_predft_summarize_r2.json`）；冒烟（visual_bench_predft_smoke，任务 seed 14900000，两条件两臂）19:49–19:58 UTC 通过；正式：init 19:58–19:59（CPU），训练 19:59 → 20:03（GPU 0 / 4，各 400 步 predft + joint，峰值 4.6 GB），四个 pusht shard 20:03 → 20:35–20:37（GPU 5 / 6 / 7 / 0，每 shard 48 次 control，39.3–39.5 s 每次，峰值 1.3 GB），协议 A 20:36–20:40（GPU 4，43 s，1.3 GB），宽容 summarize 04:24 UTC 次日（CPU，10 s）。无 GPU 2。2026-11-23 19:49 → 20:40 UTC（不含 summarize 的停顿）。

## 诊断臂 predft_lowlr（predft，lr 3e-5、100 步；seed 0/1）

第二部分判定 predft "有害"后加入的诊断臂（用户指定）。配置 `configs/experiment/visual_bench_predft_lowlr_s{0,1}.yaml`：与 visual_bench_predft_s{0,1} 完全相同（任务、layout、8 个条件、训练混合含 random_t、同一 batch 索引流、rank 4 Q/V LoRA + LayerNorm 共 79 048 可训参数、AdamW wd 0.01、batch 8、fp32 规划），只把 lr 从 3e-4 改为 3e-5、训练步数从 400 改为 100；arms 只有 predft（本节称 predft_lowlr），training_seed 0 / 1；frozen / head / lora / e2pred 引用 visual_bench_random 同 seed，predft（lr 3e-4、400 步）引用 visual_bench_predft 同 seed；summarize 用 `scripts/visual_bench_summarize_predft.py`（这次两 seed 的 tasks.json 与引用 run 逐位相同，tolerated_tasks 为空，说明第二部分的末位差异不是系统性的）。step 100 的同 batch 冻结预测器损失与 predft 的 trace 逐位相同（0.1815），确认 batch 流一致。输出 `outputs/visual_bench_predft_lowlr_s{0,1}`（report_zh.txt、paired_lowlr.json、analysis.json、comparison.png）。

PushT 平均最终块重合度 %（6 任务；两个 seed 分开看；括号内为相对冻结基线的改善任务数 /6）：

| 条件 | seed | 冻结基线 | head | lora | e2pred | predft (3e-4, 400) | predft_lowlr (3e-5, 100) | lowlr−frozen | lowlr−predft |
|---|---|---|---|---|---|---|---|---|---|
| 干净 | 0 | 78.08 | 78.92 | 81.77 | 72.56 | 75.83 | 82.48 (4) | +4.40 | +6.65 |
|  | 1 | 78.08 | 82.02 | 80.86 | 74.19 | 74.72 | 83.90 (4) | +5.82 | +9.18 |
| 静态 T | 0 | 66.63 | 76.35 | 67.97 | 66.67 | 54.79 | 68.35 (4) | +1.72 | +13.56 |
|  | 1 | 66.63 | 69.15 | 71.37 | 62.96 | 50.28 | 69.56 (4) | +2.93 | +19.28 |
| 移动 T | 0 | 69.03 | 61.80 | 62.70 | 55.94 | 43.57 | 56.37 (0) | −12.66 | +12.80 |
|  | 1 | 69.03 | 61.97 | 64.70 | 57.33 | 44.11 | 54.42 (0) | −14.60 | +10.32 |
| 相似物 | 0 | 20.12 | 25.38 | 11.82 | 27.82 | 24.65 | 18.78 (2) | −1.34 | −5.87 |
|  | 1 | 20.12 | 23.07 | 16.92 | 25.48 | 20.02 | 20.70 (1) | +0.58 | +0.69 |
| 背景纹理 | 0 | 54.75 | 72.51 | 60.98 | 48.57 | 29.50 | 56.55 (3) | +1.80 | +27.05 |
|  | 1 | 54.75 | 72.92 | 61.09 | 45.74 | 21.82 | 55.80 (2) | +1.05 | +33.98 |
| 模糊 | 0 | 74.72 | 73.95 | 79.71 | 60.24 | 39.31 | 72.80 (2) | −1.92 | +33.49 |
|  | 1 | 74.72 | 75.77 | 73.61 | 62.54 | 40.35 | 73.63 (3) | −1.09 | +33.28 |
| 组合 | 0 | 51.57 | 59.06 | 52.22 | 38.71 | 21.26 | 42.52 (1) | −9.04 | +21.26 |
|  | 1 | 51.57 | 61.53 | 61.05 | 33.55 | 20.69 | 45.00 (2) | −6.57 | +24.31 |
| 随机游走 T | 0 | 46.21 | 48.82 | 42.27 | 44.10 | 37.97 | 42.41 (1) | −3.80 | +4.44 |
|  | 1 | 46.21 | 41.66 | 44.25 | 41.28 | 43.52 | 36.58 (1) | −9.63 | −6.94 |

逐任务 lowlr−frozen（任务 02/05/08/13/26/53）：composed seed 0 −17.8 / −3.9 / −28.9 / −2.7 / +34.0 / −35.0，seed 1 +11.1 / −5.1 / −19.8 / −0.8 / +0.9 / −25.7；moving_t 两 seed 六个任务全负（−2.4 … −33.7，−5.3 … −30.1）。lowlr − head / lora（只记录）：static_t −8.0 / +0.4（seed 0）、+0.4 / −1.8（seed 1）；texture −16.0 / −4.4、−17.1 / −5.3；composed −16.5 / −9.7、−16.5 / −16.1。

训练诊断（step 100；两 seed 的训练数几乎相同，因 batch 流相同且 100 步内随机性只来自 LoRA A 的初始化）：

| seed | 训练预测损失 lowlr / predft(3e-4) | 同 batch 冻结预测器 | 干净验证预测损失 lowlr / predft(3e-4) | 干净验证冻结预测器 |
|---|---|---|---|---|
| 0 | 0.1758 / 0.1733 | 0.1815 | 0.0600 / 0.0723 | 0.0603 |
| 1 | 0.1758 / 0.1730 | 0.1815 | 0.0600 / 0.0725 | 0.0603 |

lr 3e-5 的 100 步把干扰 batch 的预测损失只压低 3 %（0.1815 → 0.1758），干净验证预测损失 0.0600 与冻结预测器 0.0603 持平（略低）；lr 3e-4 在 step 100 时干扰 batch 低 4.5 % 但干净验证已高 19 %（0.0723）。

运行：作业 `scripts/server/jobs_visual_bench_predft_lowlr.json`；冒烟（visual_bench_predft_lowlr_smoke，任务 seed 14900000，两条件）04:30–04:35 UTC 通过；正式 init 04:36–04:37（CPU），训练 04:37–04:39 / 04:40–04:42（GPU 7 / 6，100 步，峰值 0.5 GB），四个 shard 04:40 → 04:56 / 04:59（seed 0，GPU 7 / 6）和 04:46 → 05:02 / 05:03 → 05:19（seed 1，GPU 5 / 5，shard 1 等待 GPU 配额 17 min），每次 control 39.0–39.5 s，峰值 1.2 GB；summarize 04:59 / 05:19（CPU）。无 GPU 2，无失败，无重试。2026-11-24 04:30 → 05:19 UTC（与 random_t_mild 链并行）。

## 可修版 random_t（random_t_mild，seed 0/1）

分支 `exp/visual-bench-predft`（第二部分之后，commit 31ff6aa 起）。新条件 random_t_mild（`rswm/visual_bench_corruptions.py` WALK_SIGMA_SCALE = {random_t: 1.0, random_t_mild: 0.5}）：与 random_t 完全相同的遮挡物、walk_seed、边界反射、每 episode 真随机、跨帧延续，只把随机游走的 σ 减半（同一 walk_seed 下路径形状相同、步长减半）。六个任务的 σ（px / env 步）= random_t 的一半：14800002 5.74、14800005 4.49、14800008 4.87、14800013 6.32、14800026 6.25、14800053 5.07；预览帧与 walk.json（含 condition、sigma_scale）在 `outputs/visual_bench_random_mild_s{0,1}/pusht/random_t_preview/`。两个 seed 的 tasks / layouts 相同（analysis.json）。

配置 `configs/experiment/visual_bench_random_mild_s{0,1}.yaml`：只跑 clean 和 random_t_mild 两个条件；臂 frozen、head、lora、e2pred、predft 全部重训，训练混合只含 clean 和 random_t_mild（等比例），1600 步（其余超参不变：batch 8、lr 3e-4、AdamW wd 0.01、ρ 0.1、predft rank 4）；任务、layout、规划器、fp32 与 visual_bench_random 相同；2 条件 × 5 臂 × 6 任务 = 60 次规划每 seed。冒烟 `visual_bench_random_mild_smoke.yaml`（任务 seed 14900000，100 步）先通过。

PushT 平均最终块重合度 %（6 任务；括号内为相对冻结基线的改善任务数 /6；两个 seed 分开看）：

| 条件 | seed | 冻结基线 | head | lora | e2pred | predft | head−frozen | lora−frozen | e2pred−frozen | predft−frozen |
|---|---|---|---|---|---|---|---|---|---|---|
| 干净 | 0 | 78.08 | 81.67 (3) | 79.24 (4) | 48.82 (1) | 80.64 (3) | +3.58 | +1.16 | −29.26 | +2.55 |
|  | 1 | 78.08 | 80.53 (3) | 77.91 (3) | 59.82 (1) | 85.42 (5) | +2.45 | −0.17 | −18.27 | +7.34 |
| 随机游走 T（σ 减半） | 0 | 56.76 | 62.19 (5) | 59.61 (5) | 51.51 (3) | 60.37 (2) | +5.43 | +2.84 | −5.25 | +3.61 |
|  | 1 | 56.76 | 66.10 (5) | 55.91 (3) | 47.17 (2) | 57.97 (3) | +9.34 | −0.86 | −9.59 | +1.20 |

冻结基线在 random_t_mild 为 56.76（random_t 为 46.21，static_t 66.63，moving_t 69.03）：σ 减半后冻结模型的损失从 −31.9 缩到 −21.3 个百分点。逐任务差（任务 02/05/08/13/26/53）：random_t_mild head−frozen seed 0 +5.7 / −3.6 / +0.9 / +3.2 / +24.1 / +2.4，seed 1 +2.3 / −2.9 / +0.5 / +15.7 / +37.4 / +3.0；e2pred−frozen seed 0 −18.5 / −57.6 / +7.5 / +51.9 / +30.2 / −45.0，seed 1 −21.2 / −52.7 / −2.1 / +17.8 / +18.1 / −17.5；predft−frozen seed 0 +39.7 / −27.0 / −12.2 / −3.6 / +40.0 / −15.2，seed 1 +3.5 / −26.2 / −14.1 / +11.2 / +39.0 / −6.2。e2pred−lora 在 random_t_mild −8.09 / −8.74。完整逐任务差在 `outputs/visual_bench_random_mild_s{0,1}/paired_mild.json` 与 report_zh.txt。

训练诊断（1600 步，两 seed）：head 验证集"干扰输入 → 干净特征" MSE 0.186 → 0.154 / 0.149，lora → 0.152 / 0.152（训练混合只有两个条件，起点 0.186 比六条件混合的 1.013 低）；e2pred 相对残差升到 0.357 / 0.367（400 步的 random 跑为 0.176 / 0.178），验证集 MSE 0.186 → 0.966 / 1.022，step 1600 同 batch 预测损失 0.560 / 0.598 而冻结特征只有 0.102，塌缩检查 clean 0.898 / 0.901、random_t_mild 0.888 / 0.889（未标红）；e2pred 在 clean 掉到 48.82 / 59.82（−29.3 / −18.3），1600 步的联合目标把特征带离了冻结特征。predft（预测器 LoRA，编码器冻结）step 1600 训练预测损失 0.083（同 batch 冻结预测器 0.102），干净验证预测损失 0.0678（冻结 0.0603）；两 seed 的训练数相同到小数点后四位（batch 流相同）。

运行：作业 `scripts/server/jobs_visual_bench_random_mild.json`；冒烟 04:30–04:45 UTC（GPU 0 训练 3.2 GB，shard GPU 5 / 6）通过；正式 init 04:46（CPU），训练 04:57 → 05:03 / 05:00 → 05:06（GPU 7 / 6，373 s，峰值 3.7 GB，四臂各 1600 步），shard 05:05 → 05:24 / 05:08 → 05:27（seed 0，GPU 7 / 6）和 05:20 → 05:38 / 05:25 → 05:44（seed 1，GPU 5 / 7），每次 control 35.4–39.6 s，峰值 1.2 GB；summarize 05:27 / 05:44（CPU，原版 summarize，arms 含 baseline）。与 predft_lowlr 链并行，GPU 配额 4（0/4/5/6/7 中选，无 GPU 2），无失败，无重试。2026-11-24 04:30 → 05:45 UTC。

## bisimulation 臂（JEPA-Bisim 信号，seed 0/1）

分支 `exp/visual-bench-bisim`（自 exp/visual-bench-predft 4b90e16）。检验 JEPA-Bisim（arXiv 2602.18639，Toso 等 2026）的 bisimulation 训练信号能否在本 bench 上驱动抗干扰适配。预注册见 hypotheses.md（2026-11-28 02:17 UTC）。

**损失与超参的来源**（参考代码 https://github.com/jd-anderson/dino_bsmpc，commit b5ba1a0，只读副本 `$RSWM_OUTPUT_DIR/external/dino_bsmpc`，未执行、未 import；论文 HTML 版方法节 2.3、3.2 与附录 A 由代理读取）：

| 量 | 论文 | 代码（文件:行） | 本实现（rswm/bisim_loss.py） |
|---|---|---|---|
| L_bisim 形式 | (‖w_t − w'_t‖₂ − γ‖T_ϕ(w_t,a_t) − T_ϕ(w'_t,a'_t)‖₂)²，Sec. 2.3 | models/bisim.py:472-475、505-511：(z_dist − γ·transition_dist)²，z_dist = smooth-L1 对特征维求和、transition = √(mean_t Σ_d Δ²) | 同代码形式 |
| 逐 token 还是先池化 | 3.2 节说展平 patch 后算 | models/bisim.py:472-473、273-274：先对 patch 取均值（mean(dim=2)）再算距离 | 先池化（照代码） |
| "下一状态" | T_ϕ(w,a)（预测） | visual_world_model.py:518-519：用观测到的下一帧嵌入 z_tgt，预测器不参与 bisim 损失 | **按本实验指定：当前适配中的预测器一步输出**（384 特征通道）；与代码的偏差记录在此 |
| γ | 未给 | models/bisim.py:458、visual_world_model.py:243 默认 0.99，train.py 不覆盖 | 0.99 |
| λ_bisim | 未给（Eq. 2 的 λ_bisim > 0） | conf/train.yaml:63 bisim_coef 1 | 1.0 |
| 配对 | 来自回放缓冲区 B 的两条轨迹，动作各自独立（2.3、3.2） | visual_world_model.py:263-305：缓冲区 1000（conf:69）、比较集 200（conf:70）；batch + 192 条缓冲样本合成后 randperm，损失只取前 batch 行；不足时 batch 内 randperm（:308）；缓冲区存 detach 的状态（:206-207），每步更新（:326） | 同代码：batch 8 + 192 条记忆，一次置换，取 batch 行；动作独立（配对方各用自己的动作） |
| detach | 未提 | 损失内无 detach（梯度流过两侧；缓冲样本本身是 detach 的副本） | 不 detach |
| 奖励项 | 省略（2.2） | conf/train.yaml:91 train_w_reward_loss False → models/bisim.py:508 | 无 |
| VC-Reg 方差项 | 附录 A.3 给 PCA-VC 形式；前几 epoch 用标准 VICReg（长度未给） | models/bisim.py:336-361、494：relu(VC_target − √(var+1e-4)) 对 (patch, dim) 取均值，对 cat(z, next_z) 沿 batch 算方差；VC_target 0.5（conf:66）、var_loss_coef 1（conf:64） | 同代码，目标 0.5、ε 1e-4、系数 1，作用于 cat(z_src, z_tgt)（适配特征 4 帧） |
| VC-Reg 协方差项 | A.3 | models/bisim.py:283-334、499：逐 patch (d×d) 协方差（N = 2·b·t 样本，+1e-6·I），(diag − VC_target)² 均值 + 非对角 Frobenius²/(d(d−1)) 均值 | 同代码（d = 384，N = 48） |
| PCA 截断 i₀ / σ_min / 预热步数 | 未给数值（i₀ 举例 2） | models/bisim.py:439-456、493-496：epoch > PCAloss_epoch 才切换；conf:68 PCAloss_epoch 2000 > epochs 100（conf:34）→ 从未启用；num_pcs 10、PCA1_loss_target 1e-4 无效 | 不启用（照代码配置） |
| 优化器 / lr / batch / 步数 | 附录（未逐字核对）：AdamW，bisim 编码器 lr 5e-7，batch 20 | conf/train.yaml:35-43：batch 40，bisim_lr 5e-5（Adam，train.py:404），predictor_lr 1e-5，epochs 100 | 本 bench 的统一设定：AdamW、lr 3e-4、wd 0.01、batch 8、400 步 |
| 被训练的编码器 | 独立 bisim 编码器 h_η：逐 patch Linear–ResMLP–Linear 384→32 + 位置嵌入 + LayerNorm，DINO 冻结 | models/bisim.py:80-93（latent_dim 64，conf:61） | 本 bench 的 joint 结构：DINO 上的 DualDinoLoRA（rank 4、blend 0.1）+ 预测器 Q/V LoRA + LayerNorm；特征空间仍是 196 × 384 |

缺的量与自选默认值：论文未给 γ、λ_bisim、VC 目标、预热长度、i₀、σ_min 的数值，全部取参考代码的配置值（上表）；代码里 bisim 比较集 200 对应 batch 40，这里 batch 8 → 192 条来自记忆（缓冲区在第 24 步后满足）。两条臂的 batch 索引流与 joint 完全相同（batch_seed 8361）。


**运行事实**（2026-11-28，全部走 sched.py，无 GPU 2，任何时刻 ≤ 2 张卡）：冒烟 vbbisim_smoke_train 02:19 UTC 因记忆配对整批过预测器 CUDA OOM 失败一次（日志与 FAILED 文件保留），bisim_loss.py 改为 16 条分块（数值不变）后以新目录 outputs/visual_bench_bisim_smoke_r2、新 id 重跑通过（02:23–02:38）。正式 run 02:39 → 04:19 UTC 全部 rc 0、无重试：s0 / s1 训练并行（GPU 3 / 4，400 步 × 两臂，峰值 6.4 GB，约 33 min 含缓存与诊断），shard 两两串行（每次 control 39 s，每 seed 96 次 fp32 control），summarize 宽容比较（visual_bench_compare）通过，输入 / 权重 sha256 核对通过。探针 vbbisim_probe_ab 04:19 → 16:19 UTC 在 GPU 5 单卡（峰值 13.4 GB）：7 个条件各 5 055–7 147 s，其中 9 个臂的拟合合计只有 843–857 s（每臂 88–101 s；clean 的 frozen 臂 6 091 s 含首次触页），其余时间是对 6.2 GB 帧缓存按 np.load(mmap_mode='r') 随机访问时经 FUSE（mergerfs）的缺页开销（进程内核态 37 193 s 对用户态 6 077 s），不是 GPU 计算；探针实验当年 12 min / 条件是页缓存热时的数。磁盘顺序读 579–721 MB/s，v2 的 fit_ab 已改为整文件读入内存。帧（fit / heldout / valid）与探针实验 sha256 逐位相同，本作业内重算的 frozen 行与 outputs/visual_bench_probe 的 frozen 行在 A / B 两协议、7 条件上完全一致。

**PushT 6 任务平均最终块重合度 %（fp32；frozen / head / lora / e2pred 引自 visual_bench_random_s{seed}，joint 引自 visual_bench_predft_s{seed}）**

seed 0：

| 条件 | frozen | head | lora | e2pred | joint | bisim | bisim_norho | bisim 改善任务 |
|---|---|---|---|---|---|---|---|---|
| clean | 78.08 | 78.92 | 81.77 | 72.56 | 76.74 | 25.09 | 25.09 | 0/6 |
| static_t | 66.63 | 76.35 | 67.97 | 66.67 | 53.34 | 33.10 | 33.10 | 1/6 |
| moving_t | 69.03 | 61.80 | 62.70 | 55.94 | 51.91 | 30.40 | 30.40 | 1/6 |
| clutter | 20.12 | 25.38 | 11.82 | 27.82 | 26.67 | 21.84 | 21.84 | 4/6 |
| texture | 54.75 | 72.51 | 60.98 | 48.57 | 29.72 | 26.73 | 26.73 | 1/6 |
| blur | 74.72 | 73.95 | 79.71 | 60.24 | 38.88 | 26.17 | 26.17 | 0/6 |
| composed | 51.57 | 59.06 | 52.22 | 38.71 | 22.69 | 25.66 | 25.66 | 1/6 |
| random_t | 46.21 | 48.82 | 42.27 | 44.10 | 45.17 | 32.21 | 32.21 | 3/6 |

seed 1：

| 条件 | frozen | head | lora | e2pred | joint | bisim | bisim_norho | bisim 改善任务 |
|---|---|---|---|---|---|---|---|---|
| clean | 78.08 | 82.02 | 80.86 | 74.19 | 71.33 | 13.61 | 13.61 | 0/6 |
| static_t | 66.63 | 69.15 | 71.37 | 62.96 | 49.64 | 11.01 | 11.01 | 0/6 |
| moving_t | 69.03 | 61.97 | 64.70 | 57.33 | 46.73 | 3.08 | 3.08 | 0/6 |
| clutter | 20.12 | 23.07 | 16.92 | 25.48 | 32.05 | 14.74 | 14.74 | 3/6 |
| texture | 54.75 | 72.92 | 61.09 | 45.74 | 24.60 | 28.96 | 28.96 | 1/6 |
| blur | 74.72 | 75.77 | 73.61 | 62.54 | 40.56 | 29.10 | 29.10 | 0/6 |
| composed | 51.57 | 61.53 | 61.05 | 33.55 | 21.94 | 22.36 | 22.36 | 1/6 |
| random_t | 46.21 | 41.66 | 44.25 | 41.28 | 47.76 | 13.38 | 13.38 | 1/6 |

bisim 与 bisim_norho 的 96 次 control 逐任务差 ≤ 0.1 点（两臂同 batch 流、同初始化，ρ 项 ~4×10⁻⁴ 对 bisim 项 10³–10⁴，梯度几乎完全相同），下面只列 bisim 的差；bisim_norho 的差与之相同到小数点后一位。

**逐条件差（百分点，seed 0 / seed 1；括号为改善任务数）**

| 条件 | bisim − frozen | bisim − joint | bisim − head | bisim − e2pred |
|---|---|---|---|---|
| clean | −52.99 (0/6) / −64.48 (0/6) | −51.64 / −57.73 | −53.83 / −68.42 | −47.46 / −60.58 |
| static_t | −33.53 (1/6) / −55.62 (0/6) | −20.24 / −38.63 | −43.25 / −58.14 | −33.57 / −51.95 |
| moving_t | −38.63 (1/6) / −65.95 (0/6) | −21.51 / −43.65 | −31.40 / −58.89 | −25.54 / −54.25 |
| clutter | +1.72 (4/6) / −5.38 (3/6) | −4.83 / −17.31 | −3.54 / −8.33 | −5.98 / −10.74 |
| texture | −28.02 (1/6) / −25.79 (1/6) | −2.99 / +4.35 | −45.78 / −43.96 | −21.84 / −16.79 |
| blur | −48.55 (0/6) / −45.62 (0/6) | −12.71 / −11.46 | −47.78 / −46.67 | −34.07 / −33.44 |
| composed | −25.91 (1/6) / −29.21 (1/6) | +2.97 / +0.41 | −33.40 / −39.17 | −13.05 / −11.20 |
| random_t | −14.00 (3/6) / −32.83 (1/6) | −12.96 / −34.38 | −16.62 / −28.28 | −11.89 / −27.91 |

**判读（按 hypotheses.md 2026-11-28 02:17 UTC 的预注册规则）**
1. bisim − frozen 在 static_t / texture / composed 两个 seed 都 ≤ −5（−33.5 / −55.6，−28.0 / −25.8，−25.9 / −29.2）→ **"有害"**；bisim_norho 同样的数 → **"有害"**。
2. bisim − joint 在三个条件都不满足两 seed ≥ +5（static_t −20.2 / −38.6，texture −3.0 / +4.4，composed +3.0 / +0.4）→ 不能说"bisim 项是与 joint 的关键差异"；texture、composed 两臂在 ±5 内，static_t 上 bisim 明显更差。
3. 干净条件 bisim − frozen −53.0 / −64.5 → 不满足"无退化"，是本 bench 迄今最大的干净退化（joint −1.3 / −6.8，predft −2.3 / −3.4）。
4. 只记录：bisim − head 在 8 个条件两 seed 都为负（clutter −3.5 / −8.3，其余 −16 ～ −68）；bisim − e2pred 全负。clutter 是唯一 bisim 接近 frozen 的条件（+1.7 / −5.4），但 clutter 上所有臂都在 12–32 之间。

**探针协议 A / B（valid 集，位置误差 px，场景均值；frozen 为本作业重算，与探针实验一致；e2pred 为 random 权重）**

协议 A（主线干净探针原样套用）bisim − frozen，seed 0 / seed 1，并排 joint − frozen：

| 条件 | frozen | bisim − frozen | joint − frozen | e2pred − frozen |
|---|---|---|---|---|
| clean | 3.15 | +0.76 / +0.86 | +0.82 / +0.66 | +1.96 / +1.88 |
| static_t | 13.19 | +0.62 / +0.85 | +0.57 / +0.63 | +0.87 / +0.74 |
| moving_t | 13.44 | +0.59 / +0.74 | +0.48 / +0.61 | +0.74 / +0.72 |
| clutter | 44.67 | +0.55 / +0.07 | +3.27 / +3.03 | −3.35 / −2.81 |
| texture | 6.72 | +1.17 / +1.67 | +0.89 / +1.11 | +1.81 / +1.43 |
| blur | 8.06 | +1.22 / +2.10 | −0.20 / +0.19 | +0.71 / +0.49 |
| composed | 27.29 | +1.11 / −1.39 | −0.65 / +0.09 | +0.13 / +0.22 |

协议 B（逐臂 × 条件重拟）bisim − frozen：clean −0.12 / −0.00，static_t +0.02 / +0.14，moving_t +0.05 / +0.02，clutter −0.04 / −0.14，texture −0.07 / −0.03，blur +0.16 / +0.03，composed −0.17 / +0.09；全部在 ±0.2 px 内，与 joint、e2pred 一样：线性可读出的位置信息没有被破坏。bisim_norho 与 bisim 在 A / B 两协议上差 ≤ 0.05 px。完整表（含 95 % 场景自助 CI、bisim − joint 的 A / B 差）在 outputs/visual_bench_bisim_probe/table_AB.md。

预注册关心的问题"协议 A 下 static_t / texture 的误差相对 frozen 是否收缩"：没有。两 seed 的 static_t +0.62 / +0.85、texture +1.17 / +1.67，与 joint 同向且略差，说明 bisim 没有把静态干扰方向压缩到干净探针能复用的程度；探针上的变化（≤ 2 px）与控制上的崩塌（−30 ～ −65 点）量级完全不匹配，控制的损失来自预测器而不是特征的线性可读性。

**训练诊断（每 100 步；bisim_norho 的数与 bisim 相同到 10⁻³）**

| seed | step | 预测损失 本臂 / joint | 同 batch 冻结预测器 | L_bisim（平方项） | d(z,z′) | γ·d_T | VC 方差 | VC 协方差 | 相对残差 本臂 / joint | 干净验证预测损失 本臂 / joint（冻结 0.0603） | 帧间方差比最小 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 100 | 0.291 / 0.184 | 0.182 | 5 458 | 81.8 | 15.4 | 0.064 | 2.54 | 0.080 / 0.081 | 0.174 / 0.083 | 0.834 |
| 0 | 200 | 1.324 / 0.259 | 0.593 | 7 671 | 101.6 | 26.9 | 0.024 | 2.62 | 0.087 / 0.079 | 0.298 / 0.080 | 0.824 |
| 0 | 300 | 3.279 / 0.287 | 0.797 | 10 196 | 127.7 | 40.8 | 0.028 | 3.73 | 0.090 / 0.082 | 1.131 / 0.085 | 0.822 |
| 0 | 400 | 3.973 / 0.270 | 0.482 | 4 557 | 108.2 | 54.9 | 0.032 | 3.04 | 0.096 / 0.082 | 2.422 / 0.081 | 0.830 |
| 1 | 100 | 0.321 / 0.185 | 0.182 | 4 405 | 54.9 | 12.9 | 0.064 | 2.53 | 0.081 / 0.082 | 0.197 / 0.084 | 0.835 |
| 1 | 200 | 1.376 / 0.259 | 0.593 | 11 998 | 118.0 | 27.2 | 0.024 | 2.62 | 0.087 / 0.081 | 0.325 / 0.080 | 0.826 |
| 1 | 300 | 3.371 / 0.286 | 0.797 | 2 715 | 69.2 | 28.8 | 0.031 | 3.21 | 0.115 / 0.082 | 1.490 / 0.084 | 0.828 |
| 1 | 400 | 3.010 / 0.268 | 0.482 | 2 027 | 69.2 | 34.5 | 0.035 | 2.85 | 0.129 / 0.080 | 1.574 / 0.081 | 0.829 |

要点：
- **损失量级失配**：L_bisim 在 196 × 384 的原特征空间上算，d(z,z′)（smooth-L1 对 384 维求和）55–128，平方后 2×10³–1.2×10⁴，而预测损失 0.2–0.3；λ = 1 时 bisim 项是预测项的 10⁴ 倍，优化器实际上只在最小化 bisim 项。参考代码在独立投影头（384 → 64 + LayerNorm）的潜变量上算距离，单位量级不同。
- bisim 项并未被有效降低（两 seed 都在 2×10³–1.2×10⁴ 间震荡），d(z,z′) 与 γ·d_T 同时增大：当前预测器的一步输出被拉大以匹配特征距离，预测损失从 0.29 升到 3–4（joint 0.27；同 batch 冻结预测器 0.48 说明适配特征本身也变得更难预测）。
- 干净验证预测损失 0.17 → 2.42（seed 0）/ 1.57（seed 1），冻结 0.060；冒烟时的拆分（"适配预测器 + 冻结特征"0.89 对"冻结预测器 + 适配特征"0.066）表明损害集中在预测器 LoRA 上，与控制的崩塌和探针的几乎不变一致。
- 没有特征塌缩：帧间方差比 0.82–0.84（joint 同量级），VC 方差项 0.02–0.06，验证"干扰 → 干净"MSE 1.013 → 0.960 / 0.947，相对残差 0.08–0.13（ρ = 0.1 的惩罚 ~10⁻³，对 10³ 量级的 bisim 项没有杠杆，所以 bisim_norho ≡ bisim）。
- 结论：本次 v1 的结果检验的是"λ = 1、原特征空间距离"这一具体实现，不能作为 bisim 信号本身有害的证据；量级失配的修正版（独立投影头、token 均值、λ 校准到两项比值 ≈ 1）在 exp/visual-bench-bisim-v2 跑。

文件：outputs/visual_bench_bisim_s{0,1}/{report_zh.txt, benchmark_table.csv, analysis.json, paired_bisim.json, comparison.png, training/*.json}，outputs/visual_bench_bisim_probe/{table_AB.md, table_AB.csv, table_AB.json, <condition>.json}，outputs/visual_bench_bisim_smoke{,_r2}/。

## bisimulation 臂 v2：投影头 + λ 校准，与 v1 并列（seed 0/1）

分支 `exp/visual-bench-bisim-v2`（自 exp/visual-bench-bisim e254cf8）。v1 的 L_bisim 算在 196 × 384 的原特征空间上，量级 10³–10⁴ 对预测损失 0.3（上一节）；v2 按参考代码的做法加独立投影头 BisimProjection = Linear(384, 64) + LayerNorm（正交初始化，24 768 参数，与编码器 LoRA、预测器 LoRA 同一 AdamW 训练，只进 bisim / VC 项，控制与探针不用），距离只在投影输出上逐 token 算，L_bisim 对 batch / t / 196 patch 取均值，总损失 = 预测损失 + λ·L_bisim + VC + ρ 残差项；λ 在第 0 步更新前对首个 batch 做一次 no_grad 前向取 预测损失 / L_bisim（两位有效数字），每 50 步把两项比值写进 ratio_trace。其余（任务、layout、8 条件、训练混合、batch 流 8361、400 步、lr 3e-4、seed 0 / 1、fp32 控制、判读规则）与 v1 逐项相同。预注册见 hypotheses.md（2026-11-28 16:23 UTC）。

**运行事实**：冒烟 16:23–16:41 UTC 通过（训练 GPU 3，峰值 5.5 GB；λ = 0.016，比值 0.28 → 0.83）。正式 run：s0 / s1 训练并行 16:42–17:11 UTC（GPU 3 / 4，1 708 / 1 684 s，峰值 6.4 GB），shard 两两串行 17:12–18:19（每次 control 39 s，1.3 GB），summarize 宽容比较通过，输入 / 权重 sha256 核对通过，无重试。探针 vbbisim2_probe_ab 18:19 UTC 起在 GPU 4：clean 条件 9 767 s（三个 split 整文件读入 + sha256 约 6 060 s，第一臂 3 432 s，其余三臂各 91 s；主机 1 007 GB 内存被他人占用 806 GB、负载 10，FUSE 读取退化到约 1 MB/s，整文件读入没有改善）；22:33 UTC 在 static_t 第一臂的特征前向 CUDA OOM —— 同卡另一用户的进程把显存从 0.5 GB 占到 45.7–48.2 GB，本进程只有 3.37 GB、剩余 27 MB（日志 outputs/server_logs/sched/vbbisim2_probe_ab.1.log，clean.json 保留）。按规则只重试一次：23:33 UTC 以新 id vbbisim2_probe_ab_r2、新目录 outputs/visual_bench_bisim_v2_probe_r2 排队（配置、命令不变），结果见本节末尾。

**训练损失比值与干净验证损失，v1 / v2 并列**（seed 0 / seed 1；v2 的两臂差 ≤ 10⁻³，只列 bisim）

| 量 | v1（λ = 1，原特征空间） | v2（投影头，λ 校准） | joint | 冻结 |
|---|---|---|---|---|
| λ | 1 | 0.0056 / 0.0067（第 0 步预测损失 0.896，L_bisim 158.5 / 132.7） | — | — |
| 第 0 步 λ·L_bisim / 预测损失 | 未记录（step 100 时 1.9×10⁴ / 1.4×10⁴） | 0.991 / 0.993 | — | — |
| λ·L_bisim / 预测损失，每 50 步（50 → 400） | step 100–400：1.9×10⁴、5.8×10³、3.1×10³、1.1×10³ / 1.4×10⁴、8.7×10³、8.1×10²、6.7×10² | s0：0.18, 0.67, 0.67, 0.75, 1.00, 1.01, 1.06, 0.58；s1：0.18, 0.54, 0.74, 0.99, 0.94, 0.73, 0.46, 0.42 | — | — |
| VC / 预测损失（50 → 400） | 8–12（VC 2.5–3.7） | s0：1.54 → 1.06；s1：1.61 → 1.11（VC 0.27–0.43，不乘 λ） | — | — |
| 预测损失 step 100 / 200 / 300 / 400 | 0.291 / 1.324 / 3.279 / 3.973；0.321 / 1.376 / 3.371 / 3.010 | 0.176 / 0.260 / 0.288 / 0.265；0.177 / 0.267 / 0.291 / 0.270 | 0.184 / 0.259 / 0.287 / 0.270 | 同 batch 0.18 / 0.59 / 0.80 / 0.48 |
| 干净验证预测损失 step 100 → 400 | 0.174 → 2.422；0.197 → 1.574 | 0.076 → 0.087；0.076 → 0.091 | 0.083 → 0.081 | 0.060 |
| L_bisim（本臂定义）step 100 → 400 | 5 458 → 4 557；4 405 → 2 027 | 20.9 → 27.4（峰 51.8）；14.3 → 16.8（峰 39.6） | — | — |
| d(z,z′)、γ·d_T step 400 | 108.2、54.9；69.2、34.5 | 8.6、4.5；6.8、4.0（投影空间） | — | — |
| 相对残差 step 400 | 0.096；0.129 | 0.098；0.106 | 0.082；0.080 | — |
| 帧间方差比最小 | 0.82–0.84 | 0.90–0.98 | — | — |

要点：λ 校准后两项比值整段训练停在 0.2–1.1（没有漂出 [0.1, 10]），预测损失与干净验证损失回到 joint 的水平（v1 把它们推高 10–30 倍）。L_bisim 本身没有被压低（两 seed 都从 14–21 升到峰值 40–52 再回落），d(h(z),h(z′)) 与 γ·d_T 同步增大，与 v1 同一模式，只是量级小 10³ 倍。无塌缩（帧间方差比 0.90–0.98，VC 方差项 0.13–0.24）。

**PushT 6 任务平均最终块重合度 %，v1 / v2 并列**（fp32；frozen / head / joint 引用同 seed 的 random / predft run）

seed 0：

| 条件 | frozen | head | joint | bisim v1 | bisim v2 | bisim_norho v2 | bisim v2 改善任务 |
|---|---|---|---|---|---|---|---|
| clean | 78.08 | 78.92 | 76.74 | 25.09 | 73.13 | 72.78 | 3/6 |
| static_t | 66.63 | 76.35 | 53.34 | 33.10 | 46.28 | 52.15 | 1/6 |
| moving_t | 69.03 | 61.80 | 51.91 | 30.40 | 40.29 | 45.50 | 0/6 |
| clutter | 20.12 | 25.38 | 26.67 | 21.84 | 18.62 | 17.48 | 3/6 |
| texture | 54.75 | 72.51 | 29.72 | 26.73 | 24.63 | 28.67 | 1/6 |
| blur | 74.72 | 73.95 | 38.88 | 26.17 | 28.09 | 25.67 | 0/6 |
| composed | 51.57 | 59.06 | 22.69 | 25.66 | 22.90 | 19.36 | 1/6 |
| random_t | 46.21 | 48.82 | 45.17 | 32.21 | 39.54 | 42.01 | 3/6 |

seed 1：

| 条件 | frozen | head | joint | bisim v1 | bisim v2 | bisim_norho v2 | bisim v2 改善任务 |
|---|---|---|---|---|---|---|---|
| clean | 78.08 | 82.02 | 71.33 | 13.61 | 76.11 | 79.50 | 2/6 |
| static_t | 66.63 | 69.15 | 49.64 | 11.01 | 52.96 | 54.09 | 1/6 |
| moving_t | 69.03 | 61.97 | 46.73 | 3.08 | 49.67 | 47.15 | 1/6 |
| clutter | 20.12 | 23.07 | 32.05 | 14.74 | 22.41 | 17.62 | 3/6 |
| texture | 54.75 | 72.92 | 24.60 | 28.96 | 32.35 | 27.00 | 1/6 |
| blur | 74.72 | 75.77 | 40.56 | 29.10 | 30.92 | 32.87 | 0/6 |
| composed | 51.57 | 61.53 | 21.94 | 22.36 | 22.22 | 21.21 | 1/6 |
| random_t | 46.21 | 41.66 | 47.76 | 13.38 | 40.72 | 36.95 | 3/6 |

（v1 的 bisim_norho 与 bisim 相同，上一节；lora / e2pred 列见 outputs/visual_bench_bisim_v2_s{0,1}/report_zh.txt。）

**逐条件差（百分点，seed 0 / seed 1）**

| 条件 | bisim v2 − frozen | bisim_norho v2 − frozen | bisim v2 − joint | bisim_norho v2 − joint | bisim v2 − bisim v1 | bisim_norho v2 − bisim_norho v1 | bisim v2 − bisim_norho v2 |
|---|---|---|---|---|---|---|---|
| clean | −4.95 / −1.97 | −5.31 / +1.42 | −3.61 / +4.78 | −3.96 / +8.17 | +48.04 / +62.51 | +47.68 / +65.90 | +0.35 / −3.39 |
| static_t | −20.36 / −13.67 | −14.48 / −12.55 | −7.06 / +3.33 | −1.19 / +4.45 | +13.18 / +41.95 | +19.05 / +43.07 | −5.87 / −1.12 |
| moving_t | −28.74 / −19.36 | −23.53 / −21.88 | −11.62 / +2.94 | −6.41 / +0.42 | +9.89 / +46.59 | +15.09 / +44.07 | −5.21 / +2.52 |
| clutter | −1.50 / +2.29 | −2.64 / −2.50 | −8.05 / −9.64 | −9.19 / −14.43 | −3.22 / +7.67 | −4.36 / +2.87 | +1.14 / +4.80 |
| texture | −30.12 / −22.40 | −26.08 / −27.75 | −5.10 / +7.75 | −1.05 / +2.39 | −2.10 / +3.40 | +1.94 / −1.96 | −4.05 / +5.36 |
| blur | −46.63 / −43.80 | −49.05 / −41.85 | −10.78 / −9.64 | −13.21 / −7.70 | +1.92 / +1.83 | −0.50 / +3.77 | +2.43 / −1.94 |
| composed | −28.66 / −29.35 | −32.20 / −30.36 | +0.21 / +0.27 | −3.33 / −0.74 | −2.76 / −0.14 | −6.30 / −1.15 | +3.54 / +1.01 |
| random_t | −6.67 / −5.48 | −4.19 / −9.26 | −5.63 / −7.03 | −3.15 / −10.80 | +7.33 / +27.35 | +9.81 / +23.57 | −2.47 / +3.77 |

**判读（规则与 v1 逐字相同），v1 / v2 并列**

| 规则 | v1 | v2 |
|---|---|---|
| bisim − frozen（static_t / texture / composed，两 seed） | −33.5 / −55.6，−28.0 / −25.8，−25.9 / −29.2 → **有害** | −20.4 / −13.7，−30.1 / −22.4，−28.7 / −29.4 → **有害** |
| bisim_norho − frozen | 同 bisim → **有害** | −14.5 / −12.6，−26.1 / −27.8，−32.2 / −30.4 → **有害** |
| bisim − joint 两 seed ≥ +5 → "关键差异" | −20.2 / −38.6，−3.0 / +4.4，+3.0 / +0.4 → 否 | −7.1 / +3.3，−5.1 / +7.8，+0.2 / +0.3 → 否（bisim_norho：−1.2 / +4.5，−1.1 / +2.4，−3.3 / −0.7 → 否，三格都在 ±5 内） |
| 干净 bisim − frozen 两 seed ≥ −3 → "无退化" | −53.0 / −64.5 → 否 | −4.95 / −1.97 → 否（seed 0 差 1.95 点；bisim_norho −5.31 / +1.42 → 否） |
| 只记录：bisim − head | 8 条件全负，−3.5 ～ −68.4 | 8 条件两 seed 全负（clean −5.8 / −5.9，static_t −30.1 / −16.2，texture −47.9 / −40.6，composed −36.2 / −39.3） |

v2 相对 v1：干净 +48 / +63，static_t +13 / +42，moving_t +10 / +47，random_t +7 / +27 —— v1 的崩塌被修正消除；但 texture、blur、composed 上 v2 与 v1 一样停在 22–33，与 joint（22–41）同一水平。也就是说，量级失配解释了 v1 相对 joint 的额外损害（干净、遮挡类条件），不解释 bisim 臂相对 frozen 的损害：后者与 joint 共有，来自预测器 LoRA 在干扰混合上的训练本身（见 predft 节、predft_lowlr 节）。ρ 项现在有杠杆（bisim − bisim_norho 在 −5.9 ～ +5.4 之间）但方向不一致，两臂判读相同。

**探针协议 A / B（重试 vbbisim2_probe_ab_r2，23:33 → 06:14 UTC，GPU 7，峰值 13.4 GB，rc 0）**：frozen 来自探针实验、joint / e2pred / v1 两臂来自 v1 的 fit_ab 作业、v2 四臂来自本作业，三次作业的 fit / heldout / valid 帧 sha256 逐位相同。每条件 439–10 272 s（4 臂拟合合计约 6–8 min；前 4 个条件的其余时间仍是 FUSE 帧读取，与机器争抢程度同步：texture / blur / composed 在负载下降后各 7.5 min）。

协议 A（主线干净探针原样套用，valid，位置误差 px，− frozen；seed 0 / seed 1）：

| 条件 | frozen | bisim v1 | bisim v2 | bisim_norho v2 | joint |
|---|---|---|---|---|---|
| clean | 3.15 | +0.76 / +0.86 | +0.38 / +0.41 | +0.45 / +0.46 | +0.82 / +0.66 |
| static_t | 13.19 | +0.62 / +0.85 | +0.48 / +0.39 | +0.53 / +0.44 | +0.57 / +0.63 |
| moving_t | 13.44 | +0.59 / +0.74 | +0.29 / +0.26 | +0.33 / +0.31 | +0.48 / +0.61 |
| clutter | 44.67 | +0.55 / +0.07 | −1.49 / −1.27 | −1.54 / −1.15 | +3.27 / +3.03 |
| texture | 6.72 | +1.17 / +1.67 | +0.26 / +0.42 | +0.32 / +0.48 | +0.89 / +1.11 |
| blur | 8.06 | +1.22 / +2.10 | +1.20 / +0.56 | +1.32 / +0.63 | −0.20 / +0.19 |
| composed | 27.29 | +1.11 / −1.39 | +1.87 / +0.70 | +2.04 / +0.79 | −0.65 / +0.09 |

协议 B（逐臂 × 条件重拟）bisim v2 − frozen：clean +0.01 / +0.01，static_t −0.08 / −0.05，moving_t −0.03 / −0.12，clutter −0.06 / −0.03，texture −0.05 / −0.00，blur +0.13 / +0.19，composed +0.06 / −0.12；bisim_norho v2 在 ±0.2 px 内，v2 − v1 在 ±0.25 px 内。完整表（含 95 % CI、v2 − v1、v2 − joint 的 A / B 差）在 outputs/visual_bench_bisim_v2_probe_r2/table_AB.md。

判读关心的量（协议 A 下 static_t / texture 相对 frozen 的误差变化）：v2 +0.48 / +0.39、+0.26 / +0.42，比 v1（+0.62 / +0.85、+1.17 / +1.67）和 joint（+0.57 / +0.63、+0.89 / +1.11）都小，但仍为正：v2 没有收缩静态干扰方向，只是对干净探针的偏离更小（clean 也只 +0.4，joint +0.7–0.8）。v2 是唯一在 clutter 上协议 A 低于 frozen 的适配臂（−1.3 ～ −1.5 px；joint +3.0 ～ +3.3）。协议 B 全部在 ±0.2 px 内，线性可读的位置信息两版都没有被破坏。与控制表对照：v2 探针上比 joint 更接近 frozen，控制上却与 joint 同水平，所以控制损失仍不在特征的线性可读性上。

文件：outputs/visual_bench_bisim_v2_s{0,1}/{report_zh.txt, benchmark_table.csv, analysis.json, paired_bisim.json, comparison.png, ratio_trace.png, pusht/*/training.json}，outputs/visual_bench_bisim_v2_probe_r2/{table_AB.md, table_AB.csv, table_AB.json, <condition>.json}，outputs/visual_bench_bisim_v2_probe/clean.json（失败作业保留的单元），outputs/visual_bench_bisim_v2_smoke/。

## bisimulation 臂 v3：拆分学习率，与 v2 / predft_lowlr 并列（seed 0/1）

分支 `exp/visual-bench-bisim-v3`（自 exp/visual-bench-bisim-v2 af642c5）。动机：joint / bisim v2 相对 frozen 的损害与 predft 共有，被归因于预测器 LoRA 在 lr 3e-4 下被推离盆地（predft_lowlr 节：lr 3e-5、100 步消除了 static_t / texture / blur 上的损害）；v2 的 bisim 项叠在这个底座上无法判断自身效果。v3 结构、损失、λ 校准、VC-Reg、训练混合、batch 流 8361、400 步、seed 0 / 1、fp32 控制都与 v2 逐项相同，只把 AdamW 拆成两个参数组：预测器 Q/V LoRA + LayerNorm（79 048 参数）lr 3e-5，编码器 DualDinoLoRA（12 288）+ 投影头（24 768，bisim 臂）lr 3e-4（分组与参数数在训练时断言，写进 training.json 的 objective.optimizer）。三条臂：joint_split（无 bisim 项，ρ 0.1；底座对照）、bisim_split（bisim 项 + VC + ρ 0.1）、bisim_split_norho（无残差惩罚）。预注册见 hypotheses.md（2026-11-30 02:31 UTC）。

**运行事实**：冒烟 02:32–02:54 UTC 通过（上一节 experiments.md 条目）。正式 run：s0 / s1 训练并行 02:56–03:13 UTC（GPU 5 / 6，三臂各 400 步约 17 min，本进程峰值 5.5 GB），shard 两两串行 03:13–04:50（s0 GPU 7 / 5，s1 GPU 0 / 1；每次 control 39.5 s），summarize 宽容比较通过，输入 / 权重 sha256 核对通过，无失败、无重试。探针 vbbisim3_probe_a 04:50–04:51 UTC（GPU 0，峰值 1.9 GB）：只跑 valid 的协议 A、6 个 v3 tail，每条件 3.5–4.9 s（valid 帧整文件读入，这次主机无争抢），valid 帧 sha256 与探针实验、v2 作业逐位相同。

**PushT 6 任务平均最终块重合度 %**（fp32；frozen / head 引用同 seed 的 random run，predft_lowlr、joint、bisim v2 两臂引用同 seed 的既有 run；"改善任务"= 该臂高于 frozen 的任务数）

seed 0：

| 条件 | frozen | head | predft_lowlr | joint | bisim v2 | bisim_norho v2 | joint_split | bisim_split | bisim_split_norho | 改善任务 js / bs / bsn |
|---|---|---|---|---|---|---|---|---|---|---|
| clean | 78.08 | 78.92 | 82.48 | 76.74 | 73.13 | 72.78 | 74.44 | 65.18 | 71.19 | 3 / 1 / 1 |
| static_t | 66.63 | 76.35 | 68.35 | 53.34 | 46.28 | 52.15 | 52.61 | 50.60 | 48.57 | 2 / 1 / 1 |
| moving_t | 69.03 | 61.80 | 56.37 | 51.91 | 40.29 | 45.50 | 48.84 | 47.67 | 42.66 | 1 / 1 / 1 |
| clutter | 20.12 | 25.38 | 18.78 | 26.67 | 18.62 | 17.48 | 19.89 | 16.44 | 16.91 | 3 / 2 / 2 |
| texture | 54.75 | 72.51 | 56.55 | 29.72 | 24.63 | 28.67 | 10.22 | 10.57 | 8.82 | 0 / 0 / 0 |
| blur | 74.72 | 73.95 | 72.80 | 38.88 | 28.09 | 25.67 | 44.92 | 41.91 | 35.08 | 0 / 0 / 0 |
| composed | 51.57 | 59.06 | 42.52 | 22.69 | 22.90 | 19.36 | 17.78 | 18.80 | 14.10 | 0 / 0 / 0 |
| random_t | 46.21 | 48.82 | 42.41 | 45.17 | 39.54 | 42.01 | 40.56 | 39.05 | 40.71 | 2 / 2 / 3 |

seed 1：

| 条件 | frozen | head | predft_lowlr | joint | bisim v2 | bisim_norho v2 | joint_split | bisim_split | bisim_split_norho | 改善任务 js / bs / bsn |
|---|---|---|---|---|---|---|---|---|---|---|
| clean | 78.08 | 82.02 | 83.90 | 71.33 | 76.11 | 79.50 | 69.94 | 66.44 | 68.52 | 3 / 2 / 2 |
| static_t | 66.63 | 69.15 | 69.56 | 49.64 | 52.96 | 54.09 | 55.85 | 53.94 | 54.04 | 1 / 2 / 2 |
| moving_t | 69.03 | 61.97 | 54.42 | 46.73 | 49.67 | 47.15 | 48.31 | 46.40 | 46.86 | 1 / 0 / 1 |
| clutter | 20.12 | 23.07 | 20.70 | 32.05 | 22.41 | 17.62 | 17.11 | 17.25 | 17.72 | 3 / 2 / 4 |
| texture | 54.75 | 72.92 | 55.80 | 24.60 | 32.35 | 27.00 | 10.02 | 11.89 | 12.53 | 1 / 0 / 0 |
| blur | 74.72 | 75.77 | 73.63 | 40.56 | 30.92 | 32.87 | 42.48 | 38.59 | 38.32 | 0 / 0 / 0 |
| composed | 51.57 | 61.53 | 45.00 | 21.94 | 22.22 | 21.21 | 19.32 | 14.80 | 14.41 | 0 / 0 / 0 |
| random_t | 46.21 | 41.66 | 36.58 | 47.76 | 40.72 | 36.95 | 41.27 | 41.07 | 36.27 | 2 / 2 / 2 |

（lora / e2pred 列与逐任务差见 outputs/visual_bench_bisim_v3_s{0,1}/report_zh.txt。）

**逐条件差（百分点，seed 0 / seed 1）**

| 条件 | joint_split − frozen | bisim_split − joint_split | bisim_split_norho − joint_split | bisim_split − bisim_split_norho | joint_split − predft_lowlr | joint_split − joint | bisim_split − bisim v2 | bisim_split_norho − bisim_norho v2 |
|---|---|---|---|---|---|---|---|---|
| clean | −3.64 / −8.14 | −9.26 / −3.50 | −3.25 / −1.42 | −6.01 / −2.08 | −8.04 / −13.96 | −2.30 / −1.39 | −7.95 / −9.67 | −1.59 / −10.99 |
| static_t | **−14.02 / −10.78** | −2.01 / −1.91 | −4.05 / −1.81 | +2.04 / −0.09 | −15.74 / −13.71 | −0.73 / +6.21 | +4.32 / +0.98 | −3.59 / −0.05 |
| moving_t | −20.19 / −20.72 | −1.17 / −1.90 | −6.18 / −1.45 | +5.01 / −0.46 | −7.53 / −6.12 | −3.07 / +1.58 | +7.38 / −3.27 | −2.83 / −0.29 |
| clutter | −0.23 / −3.01 | −3.44 / +0.14 | −2.98 / +0.61 | −0.47 / −0.47 | +1.11 / −3.59 | −6.78 / −14.93 | −2.18 / −5.16 | −0.57 / +0.10 |
| texture | **−44.53 / −44.73** | +0.36 / +1.87 | −1.39 / +2.51 | +1.75 / −0.64 | −46.34 / −45.78 | −19.51 / −14.59 | −14.05 / −20.47 | −19.85 / −14.47 |
| blur | −29.80 / −32.24 | −3.02 / −3.89 | −9.85 / −4.16 | +6.83 / +0.27 | −27.88 / −31.15 | +6.05 / +1.92 | +13.81 / +7.66 | +9.41 / +5.45 |
| composed | −33.79 / −32.24 | +1.02 / −4.53 | −3.68 / −4.91 | +4.70 / +0.39 | −24.74 / −25.68 | −4.91 / −2.62 | −4.10 / −7.42 | −5.26 / −6.80 |
| random_t | −5.65 / −4.94 | −1.51 / −0.20 | +0.15 / −4.99 | −1.65 / +4.80 | −1.85 / +4.69 | −4.61 / −6.49 | −0.49 / +0.35 | −1.31 / −0.68 |

各臂 − head：joint_split 8 条件两 seed 全负（static_t −23.7 / −13.3，texture −62.3 / −62.9，composed −41.3 / −42.2），bisim_split 同（−25.8 / −15.2，−61.9 / −61.0，−40.3 / −46.7）。bisim_split − frozen：static_t −16.0 / −12.7，texture −44.2 / −42.9，composed −32.8 / −36.8；bisim_split_norho − frozen：−18.1 / −12.6，−45.9 / −42.2，−37.5 / −37.2。

**判读（预注册规则逐条）**

| 规则 | 结果 |
|---|---|
| joint_split − frozen 在 static_t / texture 两 seed 都 ≥ −5 → "底座无害" | static_t −14.0 / −10.8，texture −44.5 / −44.7 → **否，底座有害；本次 bisim 测试仍不成立**。逐格：clean −3.6 / −8.1，moving_t −20.2 / −20.7，clutter −0.2 / −3.0，blur −29.8 / −32.2，composed −33.8 / −32.2，random_t −5.7 / −4.9 |
| （底座无害前提下）bisim_split − joint_split 在 static_t / texture / composed | 只记录：−2.0 / −1.9，+0.4 / +1.9，+1.0 / −4.5，六格都在 ±5 内（若底座成立应判"无增益"） |
| （同上）bisim_split_norho − joint_split | 只记录：−4.1 / −1.8，−1.4 / +2.5，−3.7 / −4.9，六格都在 ±5 内 |
| 协议 A 下 bisim_split 相对 joint_split 在 static_t / texture 误差下降 ≥ 10 %（两条件两 seed） | static_t −1.6 % / −1.3 %，texture −3.4 % / +6.2 % → **否**；bisim_split_norho −1.3 % / −1.1 %，−2.5 % / +6.3 % → **否** |

**底座为什么仍然有害**：拆分学习率没有把 joint 的损害消掉，反而在 texture 上更差（joint_split − joint −19.5 / −14.6；texture 从 joint 的 29.7 / 24.6 落到 10.2 / 10.0，离 frozen 54.8 差 45 点，比任何既往臂都低），static_t 持平（−0.7 / +6.2），blur 略好（+6.1 / +1.9），clutter 更差（−6.8 / −14.9）。与 predft_lowlr 的差在 static_t / texture / blur / composed 都是 −14 ～ −46。也就是说，把预测器 LoRA 的学习率降到 3e-5 之后，剩下以 3e-4 训练 400 步的编码器 DualDinoLoRA 本身就足以造成 texture / blur / composed 上的损害；"损害来自预测器 LoRA 在 3e-4 下被推离盆地"这一动机对 texture 不成立，至少不是唯一来源。训练诊断与此一致：joint_split 的相对残差（编码器旁路对特征的改动）0.118 → 0.169（joint 0.08，v2 bisim 0.10），干净验证预测损失 0.117 → 0.149 / 0.119 → 0.150，单调上升，比 joint（0.081）高 80 %、比冻结（0.060）高 150 %，验证集"干扰 → 干净"特征 MSE 1.013 → 1.164（joint 节为 1.0x）：学习率慢的预测器跟不上编码器旁路对特征的移动。本 run 与 predft_lowlr 同时差两样（编码器旁路有 / 无，400 / 100 步），不能把损害在"编码器 3e-4"和"步数"之间再分开；这不是本次预注册要回答的问题，只记录。

**训练损失比值与干净验证损失，v2 / v3 并列**（seed 0 / seed 1；bisim_split 与 bisim_split_norho 的全部训练量差 ≤ 3×10⁻³，只列 bisim_split）

| 量 | bisim v2 | bisim_split（v3） | joint_split（v3） | joint | predft_lowlr | 冻结 |
|---|---|---|---|---|---|---|
| λ | 0.0056 / 0.0067 | 0.0056 / 0.0067（第 0 步更新前，预测损失 0.896，L_bisim 158.5 / 132.7；与 v2 逐位相同） | — | — | — | — |
| 第 0 步 λ·L_bisim / 预测损失 | 0.991 / 0.993 | 0.991 / 0.993 | — | — | — | — |
| λ·L_bisim / 预测损失，每 50 步（50 → 400） | s0：0.18, 0.67, 0.67, 0.75, 1.00, 1.01, 1.06, 0.58；s1：0.18, 0.54, 0.74, 0.99, 0.94, 0.73, 0.46, 0.42 | s0：0.15, 0.54, 0.48, 0.39, 0.83, 0.51, 0.84, 0.39；s1：0.14, 0.46, 0.53, 0.49, 0.78, 0.40, 0.32, 0.30 | — | — | — | — |
| VC / 预测损失，每 50 步 | s0 1.54 → 1.06；s1 1.61 → 1.11 | s0：1.20, 1.94, 1.18, 0.73, 1.49, 0.54, 0.74, 0.72；s1：1.24, 1.96, 1.23, 0.76, 1.61, 0.61, 0.85, 0.82 | — | — | — | — |
| 预测损失 step 100 / 200 / 300 / 400 | 0.176 / 0.260 / 0.288 / 0.265；0.177 / 0.267 / 0.291 / 0.270 | 0.219 / 0.431 / 0.499 / 0.357；0.223 / 0.437 / 0.505 / 0.361 | 0.226 / 0.442 / 0.517 / 0.386；0.228 / 0.443 / 0.520 / 0.385 | 0.184 / 0.259 / 0.287 / 0.270 | 0.176（step 100） | 同 batch 0.18 / 0.59 / 0.80 / 0.48 |
| 干净验证预测损失 step 100 → 400 | 0.076 → 0.087；0.076 → 0.091 | 0.109 → 0.108；0.112 → 0.111 | 0.117 → 0.149；0.119 → 0.150 | 0.083 → 0.081 | 0.060 | 0.060 |
| L_bisim step 100 / 200 / 300 / 400 | 20.9 … 27.4（峰 51.8）；14.3 … 16.8（峰 39.6） | 21.1 / 30.0 / 45.3 / 25.1；15.5 / 31.7 / 30.0 / 16.0 | — | — | — | — |
| d(h(z),h(z′))、γ·d_T step 400 | 8.6、4.5；6.8、4.0 | 8.9、4.7；6.8、4.0 | — | — | — | — |
| 相对残差 step 400 | 0.098；0.106 | 0.128；0.133 | 0.169；0.172 | 0.082；0.080 | — | — |
| 帧间方差比最小 | 0.90–0.98 | 0.856；0.844（texture） | 0.872；0.871 | — | — | — |
| 验证"干扰 → 干净"MSE step 400（初值 1.013） | — | 1.092；1.102 | 1.164；1.164 | — | — | — |

要点：λ 与 v2 逐位相同（校准在任何更新前，与学习率无关）。λ·L_bisim / 预测损失 整段在 0.14–0.84（v2 0.18–1.06），没有漂出 [0.1, 10]；预测器慢了之后预测损失在 step 200–300 比 v2 高 60–70 %（0.43–0.50 对 0.26–0.29，同 batch 冻结 0.59–0.80），bisim 项在这个底座上把干净验证预测损失从 joint_split 的 0.149 / 0.150 压到 0.108 / 0.111（仍高于 joint 0.081、v2 0.087 / 0.091），相对残差从 0.169 / 0.172 压到 0.128 / 0.133：bisim 项在 v3 里限制了编码器旁路的移动，但控制表上这没有换来 static_t / texture 的改善（差 ±5 内）。无塌缩（帧间方差比 0.84–0.90）。

**探针协议 A（apply_a，valid，主线干净探针原样套用；位置误差 px，− frozen；seed 0 / seed 1）**：frozen 来自探针实验，v2 两臂来自 vbbisim2_probe_ab_r2 的协议 A 部分，v3 三臂来自本作业，valid 帧 sha256 三者逐位相同。

| 条件 | frozen | bisim v2 | joint_split | bisim_split | bisim_split_norho |
|---|---|---|---|---|---|
| clean | 3.15 | +0.38 / +0.41 | +1.34 / +1.38 | +1.09 / +1.25 | +1.19 / +1.32 |
| static_t | 13.19 | +0.48 / +0.39 | +0.72 / +0.68 | +0.50 / +0.50 | +0.54 / +0.52 |
| moving_t | 13.44 | +0.29 / +0.26 | +0.50 / +0.45 | +0.45 / +0.37 | +0.50 / +0.38 |
| clutter | 44.67 | −1.49 / −1.27 | −2.37 / −2.19 | −0.24 / −2.69 | −0.21 / −2.81 |
| texture | 6.72 | +0.26 / +0.42 | +1.33 / +0.64 | +1.06 / +1.10 | +1.13 / +1.11 |
| blur | 8.06 | +1.20 / +0.56 | +1.18 / +1.06 | +0.82 / +0.57 | +0.86 / +0.63 |
| composed | 27.29 | +1.87 / +0.70 | −0.25 / +0.32 | +2.71 / +1.23 | +2.82 / +1.24 |

bisim_split − joint_split（px，相对 %）：clean −0.24 (−5.4 %) / −0.13 (−2.9 %)，static_t −0.22 (−1.6 %) / −0.18 (−1.3 %)，moving_t −0.05 / −0.08，clutter +2.14 (+5.1 %) / −0.50 (−1.2 %)，texture −0.27 (−3.4 %) / +0.46 (+6.2 %)，blur −0.36 (−3.9 %) / −0.48 (−5.3 %)，composed +2.96 (+10.9 %) / +0.91 (+3.3 %)。bisim_split_norho 与 bisim_split 在 ±0.12 px 内。bisim_split − bisim v2：clean +0.71 / +0.83（+20 % / +23 %），texture +0.80 / +0.68（+11 % / +10 %），static_t +0.02 / +0.10。判读关心的量：bisim_split 相对 joint_split 在 static_t 只降 1.3–1.6 %，texture 一 seed 降 3.4 %、一 seed 升 6.2 %，远不到 10 % → 没有收缩静态方向。拆分学习率的三臂对干净探针的偏离（clean +1.1 ～ +1.4 px）比 v2（+0.4）和 joint（+0.7–0.8）都大，与控制表上 texture 的崩落和训练期相对残差 0.13–0.17 同向：编码器旁路在 3e-4 下 400 步移动了特征，线性可读位置信息被带偏，bisim 项只收回其中 0.1–0.3 px。完整表（含 95 % CI、v3 − v2）在 outputs/visual_bench_bisim_v3_probe/table_A.md。

文件：outputs/visual_bench_bisim_v3_s{0,1}/{report_zh.txt, benchmark_table.csv, analysis.json, paired_bisim.json, comparison.png, ratio_trace.png, pusht/*/training.json}，outputs/visual_bench_bisim_v3_probe/{table_A.md, table_A.csv, table_A.json, <condition>.json}，outputs/visual_bench_bisim_v3_smoke/。
