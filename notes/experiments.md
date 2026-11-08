# Experiment log

One entry per run / variant. Keep it short; the wandb link carries the details.

| date | config / command | wandb | key numbers | conclusion |
|---|---|---|---|---|
| | | | | |

## 2026-11-08 — Phase 0: upstream plan.py on Push-T (author checkpoint)
- cmd: `SDL_VIDEODRIVER=dummy WANDB_MODE=offline python scripts/upstream.py plan --config-name plan_pusht.yaml model_name=pusht`
- config: n_evals=50, goal_H=5, goal_source=dset, CEM 300 samples / topk 30 / 30 opt_steps, `max_iter: null` (= run until all 50 succeed)
- runtime on RTX 5090: ~93 s per CEM step → ~47 min per MPC iteration, GPU 99 % / 30.5 GB
- MPC iter 0 success rate **0.90** (paper: 0.90); iter 1 **0.92**; stopped manually during iter 2 (4/50 still failing; with max_iter=inf it may never terminate)
- outputs: `outputs/plan_outputs/20261108_032833_pusht_gHcfg/` (plan_*_output_*.png, plan_targets.pkl, plan_pusht.log)
- takeaway: for our own planning evals set `planner.max_iter` (e.g. 3) or a wall-clock budget; report success at a fixed iteration.
