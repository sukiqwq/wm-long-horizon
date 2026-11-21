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
