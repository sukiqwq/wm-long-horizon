# Numbers Audit & Self-Check (`report/numbers_audit.md`)

Audit baseline: branch `report/final` (merge commit `4ebee55` of `origin/exp/planning-curve` `71832d7` and `origin/exp/visual-bench-bisim-v2` `af642c5`; `origin/exp/visual-bench-bisim-v3` `5b745de` inspected read-only via git and recorded as **pending**).

---

## 1. Traceability Ledger (Every Quantitative Claim in `report/report.md`)

### 1.1 Data, Architecture, and Authors' Released Checkpoint (§3, §4, §5, §6, App. A, App. D)

| Metric / Number | Report Section(s) | Exact Source File & Line / Key |
|---|---|---|
| `pusht_noise/train` = 18,685 trajs (185 scenes × 101 replays), lengths 49–246 (mean 125) | §1, §5, App. A.1 | `notes/dino_wm_walkthrough.md:11`; `notes/experiments.md:527, 1060` |
| 1,981,721 four-frame slices (frameskip 5, num_hist 3, num_pred 1); 61,929 batches (batch 32, last batch 25) | §5, §6.1, App. A.1 | `notes/experiments.md:544, 751–753, 1060–1061`; `notes/eval_tables.md:440` |
| `data_seed = 1234`, permutation sha1 `5448f5df757f7fba` | §6.1, App. A.1 | `notes/experiments.md:544, 577, 824`; `notes/eval_tables.md:508–509` |
| `pusht_noise/val` = 21 scenes (lengths 76–167), min combined dist 54 px, 229 sliding windows (stride 10), $n_{\text{scenes}} = 21$ (h1–13), 19 (h15), 14 (h20, 42 windows) | §3.2, §5, §6.1, App. A.1 | `notes/experiments.md:530–538`; `notes/eval_tables.md:377–378` |
| DINOv2 ViT-S/14 ($196\times 384$ patch tokens, 196×196 resize); ViTPredictor depth 6, heads 16, mlp 2048, dim 404 (384 + 10 proprio + 10 action) | §3.1, §4.1 | `notes/dino_wm_walkthrough.md:48–58`; `notes/experiments.md:1065–1066` |
| Parameter counts: predictor 20,122,600 (20.12M); decoder 10,140,163 (10.14M); action_encoder 110; proprio_encoder 50; E2 encoder 27.53M (bypass ~5.47M); total VWorldModel 52.3M / 57.8M | §3.1, §4.1, App. D | `outputs/pusht_official_checkpoint/payload_keys.json:19, 50, 81, 86`; `notes/experiments.md:718–719, 976` |
| Authors' released checkpoint: `epoch = 2`, 123,858 Adam steps (69 predictor + 44 decoder param states), sha256 `e909f0ce...3bb74c5`; conversion max-abs diff `0.0`, `tail.pt` sha256 `1e5f808f...c16ef4`, `dynamics.pt` sha256 `e329afe6...25d0a5213` | §4.4, §5, App. D | `outputs/pusht_official_checkpoint/payload_keys.json:1–91`; `outputs/pusht_official_checkpoint/conversion.json:1–54`; `notes/experiments.md:1053–1072` |
| Learning rates (clean 2×2): predictor/action/proprio $5\times 10^{-4}$, decoder $3\times 10^{-4}$, E2 bypass $10^{-4}$ (constant, no decay); $\rho = 0.1$; T3 $\sigma = 0.1 \times \hat{\sigma}_{\text{batch}}$ | §4.1, §4.2, §6.1 | `notes/experiments.md:747–749, 823–827` |
| State probe architecture & $n^*$ learning curve: 2-layer GELU MLP (128/128) + spatial softmax, 60 epochs, batch 256, lr $10^{-3}$; $n^* = 1,600$ trajs (165 scenes, 41,119 frames; 20 held-out scenes = 100 trajs, 2,340 frames); curve E0 6.79/5.26/4.88/3.79/2.98 (valid 2.94), E2 6.26/4.92/4.21/3.22/2.76 (valid 2.78) | §3.2, §6.1, App. A.1 | `rswm/eval/probe.py:44–109`; `notes/experiments.md:611–642`; `notes/eval_tables.md:383–386`; `notes/visual_benchmark.md:109–111` |
| Clean planning config: 50 goals, `seed=99`, `goal_H=5`, CEM 300/30/30, `max_iter=3`, success `< 20 px` & `< π/9`, resolution $\approx \pm 7$ pp | §3.2, §6.2, App. A.1 | `notes/dino_wm_walkthrough.md:96–99`; `notes/experiments.md:967–968`; `notes/eval_tables.md:601–604, 611` |
| Visual bench setup: 6 Push-T tasks (`14800002/05/08/13/26/53`, `task_seed=14800000`), 200 train trajs × 2 frames, 20 val trajs, `batch_seed=8361`, CEM 64/5/10, 400 steps (1,600 mild), batch 8, lr $3\times 10^{-4}$, resolution $\approx \pm 15$ pp | §3.3, §4.4, §5, §6.3 | `configs/experiment/visual_bench_e2_s0.yaml:11–31`; `notes/visual_benchmark.md:11, 38–40, 72–74`; `notes/report_draft_zh.md` (§4.1, §5.4) |
| Visual bench trainable params: `head` 12,288; `LoRA` 12,288; `e2pred` 12,288; `predft` 79,048 (68,544 Q/V LoRA + 10,504 LN out of 20,191,304); `joint` 91,336; `bisim` v1 91,336; `bisim` v2 116,104 (+24,768 `BisimProjection`) | §4.4, §6.3 | `notes/visual_benchmark.md:38, 74, 217–218, 450`; `notes/hypotheses.md:102–103, 138, 155` |

### 1.2 Clean Inputs: Probe Floor, 2×2, Checkpoint Lottery, Weight Averaging, Planning (§7.1–§7.3, App. C.1–C.3)

| Metric / Number | Report Section(s) | Exact Source File & Line / Key |
|---|---|---|
| Probe floor on clean valid (sliding windows): E0 3.02 px; E2 2.50–2.70 px (`step61929` 2.59 px); T-block ~100 px | §1, §7.1 | `notes/eval_tables.md:8, 385, 456, 535` |
| E0+T0 `step61929` $h_1/h_5/h_{10}/h_{20}$ = 3.4 [3.1, 3.7] / 8.8 [7.8, 10.0] / 19.0 [15.5, 23.7] / 50.6 [35.2, 69.7] px; E2+T0 `step61929` = 4.2 / 12.7 / 25.5 / 64.7 px; Authors' released ckpt = 3.3 / 7.6 / 14.6 / 28.0 px | §7.1, §7.2, App. C.1 | `notes/eval_tables.md:446–452`; `outputs/figures/e0_vs_e2/steps/steps_tables.md:18–19` |
| Contact vs. non-contact growth (`step61929`, px/step): E0 1.77 vs. 0.70 ($\Delta +1.07$ [+0.63, +1.54]); E2 2.47 vs. 1.53 (+0.94 [+0.33, +1.69]); authors 0.96 vs. 0.56 (+0.40 [−0.04, +0.84]) | §7.1 | `notes/eval_tables.md:456–457` |
| Object-mask diagnostic (`diag_mask`, 2,537 windows, 108 scenes): $h_1$ A 0.122, B 0.116, C 0.140 ($C-A = +0.018$); $h_5$ A 0.061, B 0.056, C 0.069 ($C-A = +0.008$) | §7.1, App. E | `notes/experiments.md:911–914`; `outputs/figures/diag_mask/r2_table.md` |
| 2×2 last-5-ckpt means ($h_{10}$ / $h_{20}$): E0+T0 26.5 [19.9, 34.3] / 59.8 [44.2, 76.9]; E2+T0 26.0 [19.5, 33.1] / 60.0 [43.6, 76.3]; E0+T3 24.8 [18.4, 31.6] / 52.1 [39.8, 65.9]; E2+T3 18.8 [14.7, 23.2] / 42.4 [30.2, 56.7] | Abstract, §1, §7.2, App. B.2 | `outputs/figures/2x2/tables_2x2.md:11–14`; `notes/eval_tables.md:517–520` |
| 2×2 contrasts ($h_{10}$ / $h_{20}$): (a) −1.7 [−7.3, +3.6] / −7.6 [−23.0, +4.6]; (b) −7.2 [−13.7, −0.9] / −17.5 [−35.8, +0.6]; (c) −6.0 [−9.6, −2.2] / −9.7 [−17.2, −1.6]; (c0) −0.6 [−4.1, +3.6] / +0.2 [−11.2, +13.4]; (d) −5.5 [−9.9, −0.6] / −9.9 [−25.4, +5.2] | Abstract, §1, §7.2, App. B.2 | `outputs/figures/2x2/tables_2x2.md:19–23`; `notes/eval_tables.md:525–529` |
| 2×2 `avg5` ($h_{10}$ / $h_{20}$): E0+T0 12.9 [9.7, 16.8] / 26.7 [17.5, 38.6]; E2+T0 45.5 [36.8, 54.5] / 78.8 [62.5, 94.9] (res 0.52; `avg4` res 0.12, $h_{10}$ 39.6); E0+T3 8.9 [7.1, 11.0] / 13.6 [10.4, 16.8]; E2+T3 10.5 [8.6, 12.5] / 24.4 [16.5, 33.3]; (a) −4.0 [−7.5, −1.5] / −13.1 [−24.1, −4.4]; (c) +1.6 [+0.2, +3.1] / +10.8 [+3.3, +18.5] | Abstract, §1, §7.2, §9, App. B.2 | `outputs/figures/2x2/tables_2x2.md:63–71`; `notes/eval_tables.md:540–545` |
| E2+T3 `step61929` $h_{10} = 14.4$ [11.8, 17.4], $h_{20} = 29.8$ [21.1, 39.8] px | §7.3, §8.2, App. C.1 | `outputs/figures/e0e2_t3/step61929/e0e2_tables.md:19, 21`; `outputs/figures/2x2/tables_2x2.md:88` |
| Training-loss spikes ($>2\times$ prior-20 median): E0+T0 0, E0+T3 0, E2+T0 13, E2+T3 3 (0 overlap) | §7.2, App. C.1 | `outputs/figures/2x2/tables_2x2.md:107–113`; `notes/eval_tables.md:533–534` |
| All 12 checkpoints $h_{10}$/$h_{20}$, E2 residuals/var, 1-step val losses | App. C.1 | `outputs/figures/2x2/tables_2x2.md:75–130`; `outputs/figures/e0_vs_e2/steps/steps_tables.md:5–57` |
| Six averaging windows W1–W4 (E0+T0) & W1–W2 (E0+T3): E0+T0 W1 13.1 (min 23.6), W2 14.1 (19.0), W3 13.2 (19.0), W4 15.1 (24.9); E0+T3 W1 11.9 (17.3), W2 14.0 (17.5) | §7.3, App. B.4, App. C.2 | `outputs/figures/avg_windows/avg_windows.md:18–45`; `notes/eval_tables.md:552–563` |
| All 12 planning arms (A–L) success rates, Wilson 95% CIs, wall-clock, peak MiB, and paired diffs (incl. G 0.46 vs. E 0.90 $\Delta = -0.44$ [−0.60, −0.28]; G vs. J 0.92 $\Delta = -0.46$ [−0.60, −0.32]; B − F = +0.16 [+0.06, +0.26]; L 0.94 identical to B, L − I = +0.28 [+0.14, +0.42]) | Abstract, §1, §7.3, §9, App. B.3–B.4, App. C.3 | `outputs/figures/planning_2x2/plan_report.md:3–113`; `notes/eval_tables.md:569–712` |
| Planning curve Spearman $\rho$ (h10 vs. planning, E0+T0): $\rho = -0.899$ ($n=6, p=0.015$); single ckpts only $\rho = -0.900$ ($n=5, p=0.037$) | §8.2 | `outputs/figures/planning_curve/planning_curve.md:12`; `notes/eval_tables.md:712` |

### 1.3 Visual Corruption Benchmark, Probing, `random_t`, `predft`/`joint`, `bisim` (§7.4–§7.10, App. B.5–B.12, App. C.4–C.6)

| Metric / Number | Report Section(s) | Exact Source File & Line / Key |
|---|---|---|
| `visual_bench_e2` (FP32, s0/s1) 7-condition overlap table & teammate `pilot_v1` FP16 table | Abstract, §1, §7.4, §7.5, App. C.4 | `notes/visual_benchmark.md:78–97`; `outputs/visual_bench_pilot_v1/report_zh.txt:7–13` |
| `e2pred` diagnostics: rel. residual 0.175/0.176; corrupt$\to$clean val MSE 1.129 $\to$ 1.269/1.273 (`head` 0.692/0.707, `LoRA` 0.916/0.902); var ratio 0.859–0.879 | §7.5, App. B.5 | `notes/visual_benchmark.md:99` |
| State probe Protocol B (`frozen`: 3.04, 6.21, 6.03, 4.55, 3.31, 2.95, 7.03; multiples 2.05×, 1.99×, 1.50×, 1.09×, 0.97×, 2.32×; all arms within $< 0.3$ px) & Protocol A (`frozen`: 3.15, 13.19, 13.44, 44.67, 6.72, 8.06, 27.29; $\Delta\%$ for `head`/`LoRA`/`e2pred`) | Abstract, §1, §7.6, §9, App. B.6 | `outputs/visual_bench_probe/report.md:7–41`; `notes/visual_benchmark.md:115–149` |
| Probe vs. planning 49-point scatter: Protocol A Spearman $\rho = -0.758$ [−0.882, −0.560]; Protocol B $\rho = -0.399$ [−0.618, −0.115] | Abstract, §1, §7.6, §8.2, §9, App. B.6 | `outputs/visual_bench_probe/report.md:91–92`; `notes/visual_benchmark.md:153` |
| `random_t` ($\sigma = 8.97$–$12.63$ px/env-step, 5-step std 20.1–28.2 px; overlap table; `LoRA` shift −14.25/−7.09 on `static_t`, +9.56 s1 on `composed`; `static_t` s0 `e2pred − frozen` = +0.04; `random_t` `e2pred − frozen` = −2.11 / −4.92) | §5, §7.4, §7.8, App. B.7, App. C.4 | `notes/visual_benchmark.md:163–211`; `notes/hypotheses.md:93–98` |
| `random_t_mild` ($\sigma = 4.49$–$6.32$ px/env-step, 1,600 steps): `frozen` 56.76, `head` 62.19/66.10 (+5.43/+9.34), `LoRA` 59.61/55.91 (+2.84/−0.86), `e2pred` 51.51/47.17 (−5.25/−9.59), `predft` 60.37/57.97 (+3.61/+1.20); `clean` `e2pred` 48.82/59.82 (−29.26/−18.27, rel. residual 0.357/0.367) | §5, §7.5, §7.8, App. B.9 | `notes/visual_benchmark.md:313–328`; `notes/hypotheses.md:125` |
| `predft` & `joint` overlap table, `joint − predft` (`static_t` −1.45/−0.64, `texture` +0.22/+2.78, `composed` +1.43/+1.26), train/clean val losses (`predft` 0.2617 vs. frozen 0.4818 [−46%]; clean val 0.0717 vs. 0.0603 [+19%]; `joint` 0.0814/0.0811, rel. residual 0.082/0.080), `joint` Probe A (+0.5–1.1 px, `clutter` +3.27/+3.03) | §7.9, App. B.8, App. C.4–C.5 | `notes/visual_benchmark.md:223–267`; `notes/hypotheses.md:111–116` |
| `predft_lowlr` (lr $3\times 10^{-5}$, 100 steps): `static_t` +1.72/+2.93, `texture` +1.80/+1.05, `blur` −1.92/−1.09, `composed` −9.04/−6.57, `moving_t` −12.66/−14.60, `clean` +4.40/+5.82; step-100 clean val loss 0.0600 vs. 0.0603 | §7.9, App. B.10, App. C.4–C.5 | `notes/visual_benchmark.md:279–307`; `notes/hypotheses.md:134` |
| `bisim` v1 ($\lambda=1$, raw $196\times 384$): `clean` 25.09/13.61 (−52.99/−64.48), `static_t` −33.53/−55.62, `texture` −28.02/−25.79, `composed` −25.91/−29.21; $L_{\text{bisim}}$ 2,027–11,998; clean val loss 2.422/1.574; Probe A `static_t`/`texture` +0.62/+0.85, +1.17/+1.67 | §7.10, App. B.11, App. C.4–C.5 | `notes/visual_benchmark.md:363–444`; `notes/hypotheses.md:149–150` |
| `bisim` v2 & `bisim_norho` v2: $\lambda = 0.0056/0.0067$, ratio $\in [0.18, 1.06]$ (s0) / $[0.18, 0.99]$ (s1); clean val pred loss step 400 = `0.08655/0.09080` (`bisim`), `0.08656/0.09083` (`bisim_norho`); v2 − v1 `clean` +48.04/+62.51; v2 − `joint` `static_t` −7.06/+3.33, `texture` −5.10/+7.75, `composed` +0.21/+0.27; Probe A `static_t` +0.48/+0.39, `texture` +0.26/+0.42, `clutter` −1.49/−1.27; Probe B within $\pm 0.2$ px | §7.10, §8.4, App. B.11, App. C.4–C.6 | `notes/visual_benchmark.md:456–542`; `notes/hypotheses.md:167–169`; `outputs/visual_bench_bisim_v2_probe_r2/table_AB.md:5–47`; `outputs/visual_bench_bisim_v2_s{0,1}/pusht/{bisim,bisim_norho}/training.json` |
| `bisim` v3 (pending): predictor_lr $3\times 10^{-5}$, encoder/proj lr $3\times 10^{-4}$, 400 steps, arms `joint_split` / `bisim_split` / `bisim_split_norho` | §4.4, §6.3, §7.10, §9, App. B.12 | `origin/exp/visual-bench-bisim-v3:notes/hypotheses.md` (commit `5b745de`) |
| Excluded branches (App. E): T1/T2/T2-v2 collapse numbers, 108-scene RQ1 numbers, Wall/PointMaze cross-env ratios & Wall pilot clean 11.70 vs. repeat-last 10.70 | App. B.1, App. E | `notes/eval_tables.md:12–30, 128–140, 180–245, 342–372`; `notes/visual_benchmark.md:68` |

---

## 2. Draft-vs.-Notes Discrepancy Log (Resolved in Favor of `notes/` & Code)

| # | Item | `report_draft_zh.md` (Uploaded Draft) | Ground Truth in `notes/` / Code | Resolution in `report/report.md` |
|---|---|---|---|---|
| 1 | `pusht_noise/train` trajectory count | "33k 条轨迹" (§2) | **18,685 trajectories** (185 scenes × 101 replays) → 1,981,721 slices (`notes/experiments.md:527, 1060`; `notes/dino_wm_walkthrough.md:11`). "33k" was the interim 32,920-step budget tag `0_full33k`. | Reported exact 18,685 trajectories & 1,981,721 slices in §1, §5, App. A.1, with explicit parenthetical note in §5. |
| 2 | State probe architecture | "线性探针" / linear readout (§1, §2, §4.3) | Lightweight per-patch 2-layer GELU MLP (128/128) + spatial-softmax keypoint readout (`rswm/eval/probe.py:44–109`). | Accurately described as a spatial-softmax per-patch MLP state probe in §3.2, App. A.1. |
| 3 | Teammate's `head` adapter architecture | "LN-MLP 残差，零初始化" (§2.3) | Contextual residual head combining local, $3\times 3$ neighborhood, and global patch features via a rank-8 bottleneck, residual weight 0.1, 12,288 params (`notes/visual_benchmark.md:35, 38`). | Used exact description from `notes/visual_benchmark.md` in §4.4, §6.3. |
| 4 | 12-checkpoint save cadence | "每约 3300 步存一个 checkpoint，共 12 档" (§2) | Steps 10,973; 21,947; 32,920 (thirds of 32,920), then every 3,300 steps (36,220–59,320), plus 61,929 (`notes/experiments.md:826`). | Stated exact 12-checkpoint grid in §6.1, App. C.1. |
| 5 | W3 checkpoint count | "最后八档" (§3.3; also prose in `hypotheses.md:44`, `eval_tables.md:556`) | **9 checkpoints**: `36220/39520/42820/46120/49420/52720/56020/59320/61929` (`outputs/figures/avg_windows/avg_windows.md:22`). | Reported 9 checkpoints in §6.2 & App. C.2 with footnote explaining the prose slip. |
| 6 | E2+T0 `avg5` failure cause | Attributed solely to step-61,929 spike residual 0.20 (§3.2) | Even `avg4` (excluding step 61,929) has residual 0.12 and **$h_{10} = 39.6$ px** (`notes/eval_tables.md:541`). | Reported both `avg5` (45.5 px, res 0.52) and `avg4` (39.6 px, res 0.12) in §7.2. |
| 7 | 0.46 vs. 0.90 checkpoint spacing | "相邻两档 0.46 对 0.90" (Intro) / "相隔 9000 步" (§3.3) | Step 52,720 = **0.46**; immediately adjacent step 56,020 (+3,300 steps) = **0.92** ($\Delta = -0.46$); final step 61,929 (+9,209 steps) = **0.90** ($\Delta = -0.44$) (`plan_report.md`). | Included required memorable pair **0.46 vs. 0.90** in Abstract, §1, §7.3, §9 AND noted the adjacent-checkpoint jump **0.46 to 0.92**. |
| 8 | "9 conditions, not a single cell beats frozen" | Stated unconditionally in Abstract (§0) | Across 9 conditions × 2 seeds, no pre-registered corruption beats frozen consistently, **except** low-overlap `clutter` (`e2pred` +9.06/+16.87 in `e2`, +7.70/+5.36 in `random`), seed-0 `static_t` (+5.02 in `e2`, +0.04 in `random`), and small `predft_lowlr` clean/static_t/texture values (+1.1 to +5.8). | Stated accurately as "no pre-registered corruption condition shows a consistent (two-seed) gain over frozen" and explicitly documented `clutter` in §7.5, §8.4, App. E. |
| 9 | E2+T0 training-loss spike count | "14 次" (`experiments.md:798`, `>0.15` rule) | Pre-registered criterion (`>2\times` prior-20 median): **13** for E2+T0, **3** for E2+T3 (`tables_2x2.md:107–113`). | Reported pre-registered 13 vs. 3 in §7.2 and App. C.1. |
| 10 | Clean probe floor value | 3.02 px (§3.1) vs. 3.0 / 3.2 px (Table 5, §4.3) | 3.02 px = E0 sliding windows (`eval_tables.md:456`); 3.04 px = Protocol B re-fitted on 512 grid frames; 3.15 px = Protocol A fixed probe on 512 grid frames (`visual_benchmark.md:110, 117, 131`). | Reported exact numbers per protocol with clear context in §7.1 and §7.6. |

---

## 3. Unresolved Items & Placeholders Inventory

### Unresolved Quantitative Items
- **Total samples seen by the authors' released checkpoint**: Cannot be determined from `model_latest.pth` because `accelerate` GPU/process count is absent from the payload (only 123,858 optimizer updates are verifiable; Appendix D).
- **12-task visual-bench continuation table**: Referenced in `report_draft_zh.md` Appendix E, but absent from all branches in this repository → left as `[TODO: teammate]` in Appendix E; **zero numbers invented**.
- **`bisim` v3 (split learning rates) outcomes**: Pre-registered in `origin/exp/visual-bench-bisim-v3` (`5b745de`) with no completed runs → marked **pending** in §4.4, §6.3, §7.10, §9, App. B.12, App. F.

### Complete Placeholder List in `report/`
1. `report/report.md` §5 (L117): `[TODO: teammate to confirm any additional corruption rendering parameters beyond notes/visual_benchmark.md]`
2. `report/report.md` App. E (L556): `[TODO: teammate — 12-task continuation outputs are not present in this repository branch; insert if teammate supplies audited table]`
3. `report/report.md` §4.4, §6.3, §7.10, §8.3, §9, App. B.12, App. F: `bisim` v3 marked `pending`.
4. `report/report.md` References (L328–339): 12 external references tagged `[verify]` (per no-network verification rule).
5. `report/figures.md`: `Fig. 1` (experimental schematic) marked `TODO figure`; optional composite ICLR layouts noted for Figs. 4 and 5 (all empirical plots have existing `.png` files under `outputs/`).

---

## 4. Final Rule-Compliance Self-Check

- [x] **Branch & read-only rule**: Branch `report/final` merged `exp/planning-curve` + `exp/visual-bench-bisim-v2`; `git status` confirms only `report/` contains new files, with `notes/` and `outputs/` untouched after merge commit `4ebee55`.
- [x] **Positive-results ordering**: Abstract, §1 Contributions (i)–(iii), and §9 Conclusion lead with Methodological (#1–#3), Empirical/Mechanism (#4–#6), and Theoretical (#7) positive results. E2's negative result never appears in the title, as Contribution #1, or in the Abstract's opening sentence.
- [x] **Single negative-result sentence**: Appears once in §8.1.
- [x] **Two memorable numbers**: Both **0.46 vs. 0.90** and **7 px vs. 13–45 px** appear explicitly in Abstract and §9 Conclusion.
- [x] **Ten-step narrative spine**: §7.1–§7.10 strictly follow Steps 1–10 with question headings, a table/figure per subsection, 3–5 concise sentences, and a transition sentence to the next step; Step 7's full derivation (with discounted bisimulation amendment) resides in §4.5.
- [x] **Appendix B completeness**: All 12 pre-registered rule blocks (H1–H7 through `bisim` v3) included verbatim in substance, including all unmet/refuted rules; `"Analysis explains the results; pre-registration proves we did not know them in advance."` preserved in §8.5.
- [x] **Framing & terminology**: Framed as comparison of training signals (not adversarial method comparison); authors' weights referred to consistently as *the authors' released checkpoint* ("100 epochs" appears only in footnote `[^authors_epochs]` for DINO-WM and in §8.3 for JEPA-Bisim); teammate's `head`/`LoRA` positive results explicitly credited.
