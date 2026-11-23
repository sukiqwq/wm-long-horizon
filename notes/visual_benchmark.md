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
