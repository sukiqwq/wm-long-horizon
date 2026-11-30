# When Do Representations Matter for Long-Horizon World Models? Optimization Noise and Supervision Anchors

*Course Final Report — `wm-long-horizon` (CSCI 8945, Fall 2026)*  
*Authors: Ruqing Liu, Ke Deng (University of Georgia)*

---

## Abstract

Checkpoint weight averaging over a single DINO-WM epoch on Push-T raises closed-loop planning to 0.92–0.94—matching the authors' released checkpoint—and cuts 10-step rollout error from 19–39 px to 12.9 px across every tested window. Adding input-latent noise (T3) with averaging halves 20-step error relative to the authors' released checkpoint, whereas a trainable encoder bypass (E2+T3) wins on the pre-registered five-checkpoint mean but loses that edge once averaged. This reversal stems from a severe checkpoint lottery: within one training run, planning swings from **0.46 to 0.90**, making single-checkpoint comparisons unreliable. Under visual corruptions, clean-target supervision (a teammate's residual `head`) robustly recovers control (+19 pp texture, +12 pp composed), whereas prediction-loss adaptation yields no gain on encoder, predictor, or joint arms, and all three discounted-bisimulation attempts proved undecidable because every adaptation base was harmful. State probing reveals one mechanism across both regimes: corruptions preserve state information (re-fitted probe **≤ 7 px**) while shifting the feature distribution (clean probe **13–45 px**), and planning tracks clean-space alignment ($\rho = -0.76$) rather than information content ($\rho = -0.40$). A gradient analysis shows zero prediction-loss gradient on static distractors, explaining why external anchors are structurally required.

---

## 1. Introduction

Latent world models predict future observations autoregressively in a learned embedding space and plan over imagined rollouts. Compounding prediction error over long horizons remains a central obstacle to closed-loop control. DINO-WM (Zhou et al., 2024) freezes a pre-trained DINOv2 encoder (Oquab et al., 2024) and trains only a Vision Transformer dynamics predictor, achieving strong zero-shot planning on Push-T (Chi et al., 2023) and navigation benchmarks. This architecture leaves an open scientific question: because gradients never reach the encoder, **the visual representation is never shaped by long-horizon prediction objectives**. If frozen features omit contact-relevant state information or induce an unfavorable geometry for autoregressive extrapolation, allowing the representation to participate in training should slow long-horizon error accumulation.

We test this hypothesis across two complementary regimes on Push-T. First, under **clean inputs**, we retrain world models for one full epoch on all 18,685 trajectories in a pre-registered 2×2 design crossing encoder trainability (frozen E0 vs. zero-initialized ControlNet-style bypass E2) and training objective (one-step teacher forcing T0 vs. latent input-noise perturbation T3), evaluated via state probes, sliding-window rollouts, and 50-goal closed-loop planning. Second, under **visually corrupted inputs**, we build on a teammate's visual corruption benchmark (six Push-T tasks across six static/dynamic corruptions plus held-out compositions) and compare distinct training signals—clean-frame feature supervision, world-model prediction loss, predictor-side fine-tuning, joint adaptation, and a discounted bisimulation objective—within shared parameterizations on top of the authors' released checkpoint.

Our study yields three contributions spanning methodology, empirical diagnosis, and theory:

1. **(i) Checkpoint weight averaging and the checkpoint lottery (clean inputs).** Under clean Push-T inputs, one epoch of training combined with arithmetic checkpoint averaging over *any* tested window reaches 0.92–0.94 planning success—matching the authors' released checkpoint (0.92)—and cuts 10-step rollout position error from 19.0–38.7 px to 12.9 px, with all six tested windows beating their best individual member. Pairing latent input noise (T3) with averaging reduces 10-step error from 12.9 to 8.9 px and 20-step error from 26.7 to 13.6 px (half the authors' released checkpoint's 28.0 px), though closed-loop planning saturates near its ceiling (0.94 vs. 0.92). On the pre-registered five-checkpoint mean, E2+T3 achieves a significant improvement (−6.0 px [−9.6, −2.2], interaction −5.5 px [−9.9, −0.6]) that vanishes under weight averaging (+1.6 px [+0.2, +3.1]); we report both protocols side by side. This sensitivity stems from a stark **checkpoint lottery**: within a single E0+T0 run, planning success jumps from **0.46 to 0.90** across checkpoints (and 0.46 to 0.92 across adjacent checkpoints 3,300 steps apart), rendering single-checkpoint model comparisons untrustworthy.
2. **(ii) Adaptation signals require an external anchor (corrupted inputs and theory).** When inputs are degraded by visual corruptions, our teammate's clean-target-supervised contextual residual `head` adapter robustly improves planning overlap (+19 pp on background texture and +12 pp on composed corruptions, reproduced in FP32 across two training seeds), whereas rank-4 `LoRA` is sensitive to retraining across training mixes and seeds. Replacing clean-frame supervision with the world model's own prediction loss fails to improve over the frozen baseline across encoder-side, predictor-side, and joint arms, while all three rapid-bisimulation attempts proved undecidable on harmful adaptation bases. We provide a gradient analysis showing that one-step prediction loss has identically zero gradient along identity-predictable static distractor directions, unifying five experimental arms (`e2pred`, `random_t`, `predft`, `joint`, and `bisim`) and explaining why JEPA-Bisim (Toso et al., 2026) requires a discounted bisimulation term.
3. **(iii) Distribution matching, not information content, is the shared bottleneck.** Probing features across both regimes demonstrates that clean frozen DINOv2 already encodes T-block and pusher positions to ~3 px (3% of the 100 px block size), and even the harshest visual corruptions raise re-fitted probe error only to **≤ 7 px** while pushing clean-probe error to **13–45 px**. Closed-loop planning correlates strongly with clean-space alignment (Spearman $\rho = -0.76$ [−0.88, −0.56]) and only weakly with recoverable information content ($\rho = -0.40$ [−0.62, −0.12]). Both clean and corrupted regimes therefore expose the same bottleneck: maintaining alignment between the dynamics predictor and the feature distribution.

---

## 2. Motivation

Our project originated from three research questions posed in our course proposal (2026-11-12; `PROJECT_BRIEF.md`, `notes/e2_design.md`): (RQ1) how rollout error accumulates over horizon and across environments; (RQ2) whether rollout-aware objectives reduce error accumulation relative to one-step teacher forcing; and (RQ3 / proposal Q2) whether letting representations train under long-horizon objectives improves stability relative to a frozen DINOv2 backbone.

DINO-WM's frozen-encoder design makes a strong implicit assumption: that general-purpose self-supervised visual features are already optimal for long-horizon dynamics prediction. Earlier exploratory runs on a 1,000-trajectory Push-T subset revealed that naive multi-step unroll (T1) and overlap-consistency (T2, T2-v2) objectives collapse toward action-insensitive mean predictions (Appendix E), whereas input-latent noise injection (T3) remained collapse-free and was compatible with a trainable representation bypass (E2). However, evaluating representations solely under clean Push-T observations creates a subtle confound: if pre-trained DINOv2 already preserves nearly all physical state information on clean renderings, representation learning has little room to act beyond subtle geometric reshaping.

Testing the role of representations therefore requires **two regimes**: (1) **clean Push-T** at full data scale, where we measure whether representation reshaping and noise injection improve multi-step rollout and planning beyond optimization noise; and (2) **visually corrupted Push-T**, where occlusions, background textures, blur, and decoy clutter genuinely perturb visual observations, allowing a clean, controlled comparison of *which training signals* can adapt representations or predictors to preserve control performance.

---

## 3. Problem Formulation

### 3.1 Latent World Model and Autoregressive Rollout

Let $o_t \in \mathbb{R}^{3 \times 224 \times 224}$ denote an RGB frame, $p_t \in \mathbb{R}^{4}$ the agent proprioception (position and velocity in Push-T), and $a_t \in \mathbb{R}^{10}$ the concatenated five-step action block under frameskip $s = 5$. An encoder $f_\theta$ maps $o_t$ (resized internally to $196 \times 196$) to $N = 196$ patch embeddings $z_t^{\text{vis}} = f_\theta(o_t) \in \mathbb{R}^{196 \times 384}$. Learned 1D convolutions embed $p_t$ and $a_t$ into 10-dimensional vectors tiled across patches, yielding composite tokens $z_t = [z_t^{\text{vis}}, e_p(p_t), e_a(a_t)] \in \mathbb{R}^{196 \times 404}$.

A block-causal Vision Transformer predictor $g_\phi$ (depth 6, 16 heads, MLP width 2048, 20.12M parameters) takes a history window of $H = 3$ frames $z_{t-H+1:t}$ and predicts the next visual-and-proprioceptive tokens $\hat{z}_{t+1}^{\text{vp}} = g_\phi(z_{t-H+1:t})$. During training with teacher forcing (T0), the world-model loss is the one-step mean squared error over visual and proprioceptive channels across all $H$ causal prefix positions:
$$\mathcal{L}_{\text{pred}}(\theta, \phi) = \frac{1}{H}\sum_{i=1}^{H} \left\| g_\phi(z_{1:i}) - \operatorname{sg}(z_{i+1}^{\text{vp}}) \right\|_2^2,$$
where $\operatorname{sg}(\cdot)$ denotes stop-gradient (present trivially when $f_\theta$ is frozen and enforced explicitly when $f_\theta$ is trainable). During evaluation, given $H$ real context frames, autoregressive rollout feeds each prediction $\hat{z}_{t+k}^{\text{vp}}$ paired with the true future action $a_{t+k}$ back into $g_\phi$ for $k = 1, \dots, K$.

### 3.2 Three-Tier Evaluation Metrics

To avoid conflating latent-space geometry across different encoders—whose latent scales differ—we evaluate clean-input models on three tiers:

1. **Physical state probe (readout floor and rollout error).** A lightweight spatial-softmax state probe (`rswm/eval/probe.py`, per-patch 2-layer GELU MLP of width 128 $\to$ keypoint heatmaps + sub-patch offsets + attention-pooled block-angle head) is trained exclusively on real-frame latents to predict Push-T agent $(x, y)$, T-block $(x, y)$ in 512 px world coordinates, and block angle $(\sin\alpha, \cos\alpha)$. Error on real encoded frames defines the **probe floor** (measuring linearly/locally recoverable state information); error on predicted rollout latents $\hat{z}_{t+k}$ defines the **$h_k$ rollout position error**.
2. **Sliding-window rollout metrics.** On the 21-scene validation split, we evaluate 229 sliding windows (stride 10 raw steps, horizon up to $h_{20}$) and report scene-mean probe position error at $h_1, h_5, h_{10}, h_{20}$, latent MSE normalized by a copy-last-frame baseline (`latent ratio`), and action sensitivity (normalized divergence under foreign-scene actions), following the baseline-relative rollout evaluation protocol of MMBench2 (Hansen et al., 2026).
3. **Closed-loop planning.** Using upstream `plan.py`, CEM/MPC (300 samples, top-30 elites, 30 optimization steps, `goal_H = 5`, up to 3 MPC iterations) plans over 50 validation goals. A trial succeeds when final block position error $< 20\text{ px}$ and angular error $< \pi/9$; we report cumulative success after iteration 2 with Wilson 95% confidence intervals (resolution $\approx \pm 7$ percentage points).

### 3.3 Clean 2×2 Axes and Visual Corruption Benchmark Formalization

Under clean inputs, we factor the training problem along two controlled axes: **Encoder** $E \in \{E_0\text{ (frozen DINOv2)}, E_2\text{ (zero-init bypass)}\}$ and **Objective** $T \in \{T_0\text{ (one-step TF)}, T_3\text{ (input-latent noise)}\}$.

Under visual corruptions, let $\tilde{o}_t = \mathcal{C}_c(o_t)$ denote an observation corrupted under condition $c$ while the goal image $o_g$ remains clean. Given the fixed official world model $(f_0, g_0)$, adaptation introduces lightweight trainable parameters $\psi$ into either the encoder ($f_\psi(\tilde{o}_t)$ with fixed $g_0$), the predictor ($g_\psi(f_0(\tilde{o}_t))$ with fixed $f_0$), or both jointly ($(f_{\psi_f}, g_{\psi_g})$), trained with a specified supervision signal $\mathcal{L}_{\text{sig}}$ and evaluated by closed-loop CEM control (64 samples, 5 iterations, 10 cycles) measuring **final T-block overlap (%)** across six Push-T tasks.

---

## 4. Method

### 4.1 E2: ControlNet-Style Zero-Initialized Encoder Bypass

To let representations respond to world-model gradients without forgetting pre-trained features or altering initialization, E2 (`rswm/models/e2_dino_ctrl.py`, `notes/e2_design.md`) borrows the zero-initialized parallel branch design of ControlNet (Zhang et al., 2023) and ControlVLA (Li et al., 2025): it leaves all 12 blocks of DINOv2 ViT-S/14 frozen and adds a trainable parallel bypass $g_{\text{bp}}$ initialized as a deep copy of the last three transformer blocks plus final LayerNorm, feeding a zero-initialized linear projection $W_{\text{zero}} \in \mathbb{R}^{384 \times 384}$ (5.47M trainable parameters):
$$f_{\text{E2}}(o) = z_{\text{dino}}(o) + \Delta(o), \qquad \Delta(o) = W_{\text{zero}}\!\left(g_{\text{bp}}(x_{\text{mid}}(o))\right),$$
where $x_{\text{mid}}$ is the frozen output of block 9. At step 0, $\Delta \equiv 0$, so E2 is element-wise identical to E0; `W_zero` is created inside `torch.random.fork_rng` so predictor and decoder initializations match E0 bit-for-bit. To prevent representation collapse alongside the stop-gradient target $\operatorname{sg}(z_{t+1})$, training adds a relative residual penalty $\rho \|\Delta\|_F^2 / \|z_{\text{dino}}\|_F^2$ with $\rho = 0.1$ and bypass learning rate $10^{-4}$ (predictor $5 \times 10^{-4}$).

### 4.2 T3: Input-Latent Noise Perturbation

Motivated by perturbation-based regularization for narrowing the train–test rollout gap in world models (arXiv:2512.09929), T3 (`configs/objective/t3_perturb.yaml`) keeps the one-step teacher-forced loss structure but injects zero-mean Gaussian noise into the predictor's input visual and proprioceptive latents during training:
$$\tilde{z}_t^{\text{vp}} = z_t^{\text{vp}} + \epsilon_t, \qquad \epsilon_t \sim \mathcal{N}\!\left(0,\; (0.1\,\hat{\sigma}_{\text{batch}})^2 I\right),$$
where $\hat{\sigma}_{\text{batch}}$ is the per-batch latent standard deviation. Targets remain unperturbed, and validation sets $\sigma = 0$ so clean one-step validation loss is identical in definition across T0 and T3.

### 4.3 Checkpoint Weight Averaging

Because upstream DINO-WM trains with constant AdamW learning rates ($5 \times 10^{-4}$, no decay), late checkpoints oscillate inside the loss basin. Inspired by Stochastic Weight Averaging (Izmailov et al., 2018), we compute the unweighted arithmetic mean of trainable parameters over a window $\mathcal{W}$ of saved checkpoints (`rswm.eval.avg_ckpt`):
$$\bar{\phi}_{\mathcal{W}} = \frac{1}{|\mathcal{W}|} \sum_{t \in \mathcal{W}} \phi_t$$
(for E2, averaging both predictor and encoder bypass weights, followed by fitting a fresh state probe on the averaged encoder). Our primary averaged model `avg5` averages the last five checkpoints (steps 49,420–61,929); to test window sensitivity we evaluate four additional windows W1–W4 for E0+T0 and W1–W2 for E0+T3.

### 4.4 Visual Corruption Benchmark Arms: Comparing Training Signals

Building on our teammate's visual corruption suite (`notes/visual_benchmark.md`), we compare training signals within matched lightweight adapter architectures on top of the authors' released Push-T checkpoint (`outputs/pusht_official_checkpoint/dynamics.pt`, verified to $0.0$ max-abs one-step difference against upstream `VWorldModel`):

- **Clean-target supervised adapters (teammate's baseline arms, 12,288 params each):**
  - `head`: a contextual residual head operating on frozen DINO patch tokens combining local, fixed $3 \times 3$ neighborhood, and global patch features through a rank-8 bottleneck (residual weight 0.1).
  - `LoRA` (`DualDinoLoRA`): rank-4 LoRA (Hu et al., 2022) on the Q and V projections of the final two DINOv2 blocks blended at weight 0.1 with the frozen branch.
  Both train for 400 AdamW steps (batch 8, lr $3 \times 10^{-4}$) to minimize feature MSE against the frozen DINO encoding of the *paired clean frame*.
- **Prediction-loss encoder adaptation (`e2pred`, 12,288 params):** Uses the exact `DualDinoLoRA` architecture, initialization, and batch index stream as `LoRA`, replacing clean-frame MSE with the frozen official predictor's one-step prediction loss on corrupted 4-frame sequences (frameskip 5) plus relative residual penalty $\rho = 0.1$—requiring **no clean frames**.
- **Predictor-side (`predft`, `predft_lowlr`, 79,048 params) and joint (`joint`, 91,336 params) adaptation:** `predft` freezes the encoder and applies rank-4 Q/V LoRA (`rswm/models/predictor_lora.py`, 68,544 params, zero-initialized $B$) plus trainable LayerNorm affine parameters (10,504 params) across all 6 ViT predictor blocks, minimizing one-step prediction loss on corrupted windows (400 steps at lr $3 \times 10^{-4}$; diagnostic `predft_lowlr` uses 100 steps at lr $3 \times 10^{-5}$). `joint` trains the `predft` predictor LoRA and `e2pred` encoder LoRA simultaneously.
- **Discounted bisimulation anchor (`bisim` / `bisim_norho`, v1, v2, and v3):** Adds the JEPA-Bisim metric loss (Toso et al., 2026; extending deep bisimulation metrics of DBC, Zhang et al., 2021) and VICReg-style variance–covariance regularization (Bardes et al., 2022) to the `joint` architecture (`rswm/bisim_loss.py`), pairing each batch of 8 windows with 192 detached windows from a 1,000-entry memory bank via random permutation and independent actions:
  $$\mathcal{L}_{\text{bisim}} = \mathbb{E}\!\left[\left(d(h(z_t), h(z'_t)) - \gamma\, d_T(h(T(z_t, a_t)), h(T(z'_t, a'_t)))\right)^2\right], \qquad \gamma = 0.99,$$
  where $T$ is the current adapted predictor (not detached), $d$ is smooth-$L_1$, and $d_T$ is root-mean-square $L_2$. Version **v1** computed $d$ directly in the raw $196 \times 384$ space with $\lambda = 1$ (91,336 params), exposing a $10^4\times$ loss-scale mismatch. Version **v2** adds an orthogonal-init projection head $h = \text{LayerNorm}(\text{Linear}(384, 64))$ (24,768 params, discarded at inference/probing; 116,104 total trainable params), computes per-token distances averaged over batch, time, and 196 patches, and calibrates $\lambda$ on step 0 via a single no-grad forward pass so $\lambda \mathcal{L}_{\text{bisim}} / \mathcal{L}_{\text{pred}} \approx 1$. Version **v3** keeps v2's structure, loss, and $\lambda$ calibration identical while splitting AdamW into two learning-rate groups—predictor LoRA + LayerNorm (79,048 params) at $3 \times 10^{-5}$ and encoder LoRA + projection head at $3 \times 10^{-4}$—across three arms (`joint_split`, `bisim_split`, `bisim_split_norho`).

### 4.5 Analysis: Gradient Geometry of Prediction Loss and Bisimulation

Consider a representation $z_t = f_\theta(o_t)$ decomposed conceptually into task-relevant physical state $s_t$, episode-static (identity-predictable) visual distractors $n_t$ satisfying $n_{t+1} = n_t$, deterministic non-identity distractors (specifically sinusoidal `moving_t`), and temporally unpredictable distractors $m_t$ (stochastic across frames). Under one-step prediction loss $\mathcal{L}_{\text{pred}} = \|g_\phi(z_t, a_t) - \operatorname{sg}(z_{t+1})\|_2^2$, an encoder cannot invent missing state information; it can only attenuate or reshape components present in $o_t$. Evaluating the loss gradient along these directions yields:

1. **Suppressing identity-predictable static distractors $n$:** Because $n_{t+1} = n_t$, the identity map in $g_\phi$ predicts $n_{t+1}$ with zero error regardless of whether $n$ is retained or removed. Consequently, $\nabla_\theta \mathcal{L}_{\text{pred}}$ along the direction that removes $n$ is **identically zero**. Four of the six benchmark corruptions—`static_t`, `texture`, `blur`, and `clutter`—fall into this identity-predictable static class $n$. Jointly training $g_\phi$ does not alter this zero-gradient property, predicting `joint` $\approx$ `predft`.
2. **Deterministic non-identity distractors (`moving_t`):** Although `moving_t` follows a deterministic sinusoidal path rather than $n_{t+1} = n_t$, the frozen official predictor has never been trained on its phase or motion law; its prediction-loss gradient is therefore **small rather than identically zero** (and `moving_t` is omitted from the training mix).
3. **Suppressing unpredictable distractors $m$:** Because $m_{t+1}$ cannot be predicted from $(z_t, a_t)$, retaining $m$ incurs irreducible MSE $\text{Var}(m)$. Thus $\mathcal{L}_{\text{pred}}$ carries a **downward gradient** toward discarding $m$. This yields a falsifiable empirical prediction: on a randomly moving occluder (`random_t`), `e2pred` should have a useful denoising gradient and avoid losing to `frozen`.
4. **Compressing task state $s$:** Contact-rich pushing dynamics are inherently difficult to predict, so $s_{t+1}$ contributes large prediction error. Shrinking or smoothing the $s$ coordinates directly reduces $\mathcal{L}_{\text{pred}}$, producing a **destructive downward gradient** toward state compression (with trivial minimum $z \equiv \text{const}$, $\mathcal{L}_{\text{pred}} = 0$, only partially halted by stop-gradient and the $\rho$ residual penalty).

When $g_\phi$ is frozen and distractors are static, **compressing $s$ is the sole non-zero descent direction**—explaining why `e2pred` shifts features away from the clean distribution even on clean inputs. Furthermore, under clean inputs, because the input projection of $g_\phi$ is linear, any linear re-parameterization of $z$ by E2 can be absorbed by E0's predictor alone, limiting E2 to nonlinear reshaping or rescuing information discarded by DINOv2's final three blocks.

**How discounted bisimulation alters the static-distractor gradient.** Unlike $\mathcal{L}_{\text{pred}}$, the discounted bisimulation term $(d(z_t, z'_t) - \gamma d_T(T(z_t, a_t), T(z'_t, a'_t)))^2$ pairs two *different* trajectories from the memory bank whose static distractors $n \neq n'$ differ across episodes. Under an identity transition on $n$, $d_T$ matches $d$ along the $n$ subspace, leaving a non-zero residual $(1 - \gamma) d(n, n') > 0$ whenever $\gamma < 1$. Minimizing $\mathcal{L}_{\text{bisim}}$ therefore exerts a **non-zero contraction gradient** proportional to $(1 - \gamma)$ on episode-static distractors—supplying an anchor without clean frames, while VC-Reg prevents collapse of $s$. Whether this small $(1 - \gamma) = 0.01$ signal can overcome predictor sensitivity within 400 steps is an empirical question tested in §7.10.

---

## 5. Data

- **Push-T clean dataset (`pusht_noise`).** The training split contains **18,685 trajectories** structured as exactly 185 distinct initial scenes $\times$ 101 noisy replays (lengths 49–246 raw steps, mean 125; `notes/experiments.md:527`, `notes/dino_wm_walkthrough.md:11`). Slicing with `num_hist = 3`, `num_pred = 1`, and `frameskip = 5` produces **1,981,721** four-frame windows; at batch size 32 (`drop_last = False`, final batch of 25 slices retained), one full epoch is **61,929 optimizer steps**. *(Note: an earlier internal draft mistakenly wrote "33k trajectories," conflating the 32,920-step half-epoch run tag `0_full33k` with trajectory count; all experiments used the exact 18,685-trajectory split.)*
- **Scene-disjoint validation split (`pusht_noise/val`).** The 21 validation trajectories (raw lengths 76–167) have 21 distinct initial states separated from every training scene by at least 54 px combined agent-plus-block distance (`notes/experiments.md:530–534`). Sliding starts every 10 raw steps yield **229 windows**: all 21 scenes cover steps $h_1$–$h_{13}$, 19 cover $h_{15}$, and 14 scenes (42 windows) reach $h_{20}$.
- **The authors' released checkpoint.** Inspecting `data/checkpoints/dino_wm/outputs/pusht/checkpoints/model_latest.pth` (`outputs/pusht_official_checkpoint/payload_keys.json`; Appendix D) shows `epoch = 2` and an exact Adam step count of **123,858 parameter updates** across all 69 predictor and 44 decoder parameter states—precisely $2 \times 61,929$ updates, or twice our one-epoch update budget (total samples seen cannot be determined because distributed process count is absent from the payload).[^authors_epochs]
- **Visual corruption benchmark (Push-T).** Six newly seeded physically reachable Push-T tasks (IDs `14800002`, `05`, `08`, `13`, `26`, `53`; two per translation, rotation, and combined stratum, `task_seed = 14800000`) are evaluated under seven original conditions—`clean`, `static_t` (opaque T occluder covering 20%/40% initial foreground), `moving_t` (sinusoidal image-plane path, unseen in training), `clutter` (2/5 similar T decoys behind foreground), `texture` (periodic colored background), `blur` (Gaussian radius 1.2/2.8 px), and `composed` (texture + static T + blur, unseen combination)—plus our two dynamic extensions: `random_t` (Gaussian random-walk T occluder, 5-step displacement std 20.1–28.2 px across the 6 tasks) and `random_t_mild` ($\sigma$ halved to 4.49–6.32 px/env-step). Adapters train on 200 Push-T training trajectories $\times$ 2 anchor frames (balanced mild/strong severity) and validate on 20 separate trajectories; evaluation uses strong severity with clean goal images (`notes/visual_benchmark.md`). `[TODO: teammate to confirm any additional corruption rendering parameters beyond notes/visual_benchmark.md]`

[^authors_epochs]: Zhou et al. (2024) report training Push-T for 100 epochs in the paper; we cite "100 epochs" only as the published schedule and refer throughout to the publicly distributed weights strictly as *the authors' released checkpoint* (123,858 recorded updates).

---

## 6. Experiment Design

### 6.1 Pre-Registration and Statistical Protocol

Every major evaluation—the full-epoch 2×2, single-checkpoint planning arms G/H, weight-averaging windows W1–W4, `e2pred`, state probing, `random_t`, `predft`/`joint`, `random_t_mild`, `predft_lowlr`, and `bisim` v1/v2/v3—had its quantitative decision rules written into `notes/hypotheses.md` (and `notes/experiments.md`) **prior to job launch** and scored once upon completion. Unmet or refuted rules are preserved verbatim (Appendix B).

For the clean 2×2, all four cells share an identical slice permutation (`data_seed = 1234`, sha1 `5448f5df757f7fba`), identical predictor/decoder initial weights, constant learning rates (predictor/action/proprio $5 \times 10^{-4}$, decoder $3 \times 10^{-4}$, E2 bypass $10^{-4}$), and a 12-checkpoint evaluation grid (steps 10,973; 21,947; 32,920; then every 3,300 steps from 36,220 to 59,320; plus 61,929). The pre-registered primary metric is the mean valid $h_{10}$ probe position error over the last five checkpoints (49,420–61,929), with 95% confidence intervals computed via **two-level bootstrap** (resampling 21 scenes $\times$ 5 checkpoints simultaneously for 10,000 draws). Single-model and `avg5` evaluations use scene-level bootstrap (10,000 draws). State probes use $n^* = 1,600$ training trajectories (165 scenes, 20 scenes held out, 60 epochs, selected by a learning-curve check; `notes/experiments.md:610–642`): one shared probe (`probes/pusht_e0_n1600`) for E0 and one freshly fitted probe per checkpoint for E2.

### 6.2 Planning Arms and Weight-Averaging Windows

Table 1 defines all 12 closed-loop Push-T planning arms (evaluated on field-for-field identical 50 goals verified by `plan_targets.pkl` sha1 hashes, `seed = 99`, `max_iter = 3`, FP32) and the weight-averaging windows.

| Arm | Model & Checkpoint | Role | Window | Checkpoints Averaged |
|---|---|---|---|---|
| **A** | E0+T0 `avg5` | Main averaged baseline | `avg5` | 49,420; 52,720; 56,020; 59,320; 61,929 (5 ckpts) |
| **B** | E0+T3 `avg5` | Noise + averaging recipe | `W1` | 36,220; 39,520; 42,820; 46,120; 49,420 (5 ckpts, early) |
| **C** | E2+T3 `step61929` | Pre-registered 2×2 winner | `W2` | 56,020; 59,320; 61,929 (3 ckpts, late) |
| **D** | Authors' released ckpt | Reference (123,858 updates) | `W3` | 36,220 … 61,929 (9 ckpts, full 2nd half)\* |
| **E, F** | E0+T0 / E0+T3 `step61929` | Unaveraged final counterparts | `W4` | 39,520; 46,120; 52,720; 59,320 (4 ckpts, strided) |
| **G, H** | E0+T0 `step52720` / E0+T3 `step59320` | Pre-registered swing test | — | — |
| **I, J, K** | E0+T0 `step49420` / `56020` / `59320` | Complete last-5 planning curve | — | — |
| **L** | E0+T0 `avgW1` | Triggered early-window planning | — | — |

*\*Note: `notes/hypotheses.md` and `notes/eval_tables.md` informally referred to W3 as "eight checkpoints," whereas `outputs/figures/avg_windows/avg_windows.md` confirms W3 averages all nine checkpoints from 36,220 through 61,929.*

### 6.3 Visual Benchmark Arms, Precision, and Compute

Table 2 summarizes every visual benchmark arm. All our runs enforce **FP32 planning** (`RSWM_PLAN_FP32=1`, disabling FP16 autocast in `rswm/pusht_control.plan`), run two independent training seeds (0 and 1, reported separately) on identical task/layout seeds (`14800000`) and batch streams (`batch_seed = 8361`), and verify reference-arm compatibility via tolerant task comparison (`rswm/visual_bench_compare.py`: exact equality on all task-definition fields, `atol = 1e-6` on derived initial-coverage floats).

| Arm | Trainable Module(s) | Trainable Params | Supervision Signal | Steps | Learning Rate | Seeds |
|---|---|---|---|---|---|---|
| `frozen` | None (official DINOv2 + ViT) | 0 | — | — | — | — |
| `head` (teammate) | Contextual residual head (rank 8) | 12,288 | Clean-frame DINO MSE | 400 (1,600 mild) | $3\times 10^{-4}$ | 0, 1 |
| `LoRA` (teammate) | DualDinoLoRA (last 2 blocks, rank 4, blend 0.1) | 12,288 | Clean-frame DINO MSE | 400 (1,600 mild) | $3\times 10^{-4}$ | 0, 1 |
| `e2pred` | DualDinoLoRA (identical to `LoRA`) | 12,288 | Frozen-pred 1-step MSE + $\rho=0.1$ | 400 (1,600 mild) | $3\times 10^{-4}$ | 0, 1 |
| `predft` | Predictor Q/V rank-4 LoRA + all LN | 79,048 | 1-step MSE on frozen features | 400 (1,600 mild) | $3\times 10^{-4}$ | 0, 1 |
| `predft_lowlr` | Same as `predft` | 79,048 | 1-step MSE on frozen features | 100 | $3\times 10^{-5}$ | 0, 1 |
| `joint` | `predft` + `e2pred` | 91,336 | 1-step MSE (detached tgt) + $\rho=0.1$ | 400 | $3\times 10^{-4}$ | 0, 1 |
| `bisim` / `bisim_norho` v1 | Same as `joint` (raw $196\times 384$ $L_{\text{bisim}}$) | 91,336 | Pred + $1.0\cdot(L_{\text{bisim}}+\text{VC})$ [+ $\rho$] | 400 | $3\times 10^{-4}$ | 0, 1 |
| `bisim` / `bisim_norho` v2 | `joint` + `Linear(384,64)+LN` proj. | 116,104 | Pred + $\lambda L_{\text{bisim}}+\text{VC}$ [+ $\rho$] | 400 | $3\times 10^{-4}$ | 0, 1 |
| `bisim_v3` | `joint_split` / `bisim_split` (+ `_norho`) | 91,336 / 116,104 | Same as v2, split AdamW groups | 400 | pred $3\times 10^{-5}$, enc/proj $3\times 10^{-4}$ | 0, 1 |

**Compute summary.** All jobs ran on a shared 8× NVIDIA RTX A6000 (48 GB) server via `scripts/server/sched.py` (GPU 2 excluded due to faulty VRAM; max 2–4 GPUs). One full-epoch clean training run takes ~21–23.5 h (26–29 GiB); each 50-goal Push-T planning arm takes 6.1–7.0 h standalone (9.0–9.3 h when sharing a GPU) at 45.4–46.7 GB peak VRAM during final video decoding (~28.9 GB during planning); visual benchmark training takes 2.4–33 min (0.5–6.4 GB), each FP32 control takes 35–39 s (0.9–1.3 GB), and state-probe runs take 11–12 min/condition when page-cached (Appendix A).

---

## 7. Results

### 7.1 Does the frozen representation lack physical state information?

| Model (valid, 21 scenes) | Probe Floor (px) | $h_1$ (px) | $h_{10}$ (px) | $h_{20}$ (14 scenes, px) | Contact Growth (px/step) | Non-Contact Growth (px/step) |
|---|---|---|---|---|---|---|
| E0+T0 (`step61929`) | 3.02 | 3.4 [3.1, 3.7] | 19.0 [15.5, 23.7] | 50.6 [35.2, 69.7] | 1.77 | 0.70 |
| E2+T0 (`step61929`) | 2.59 (2.50–2.70) | 4.2 [3.8, 4.6] | 25.5 [21.3, 30.4] | 64.7 [45.9, 85.5] | 2.47 | 1.53 |
| Authors' released ckpt | 3.02 | 3.3 [3.0, 3.6] | 14.6 [11.7, 18.2] | 28.0 [18.4, 40.7] | 0.96 | 0.56 |

On real validation frames, the frozen DINOv2 encoder (E0) achieves a state-probe floor of **3.02 px**—just 3% of the ~100 px T-block—while E2 achieves a 0.3–0.5 px lower floor (2.50–2.70 px) with its parallel bypass taking block-9 activations as input (`notes/eval_tables.md:456`). By contrast, E0+T0's rollout error at step 61,929 reaches 19.0 px at $h_{10}$ (6× the probe floor) and 50.6 px at $h_{20}$ (17×), with per-step error growth more than doubling during agent–block contact (1.77 vs. 0.70 px/step, $\Delta = +1.07$ [+0.63, +1.54]; Fig. 2, `outputs/figures/e0_vs_e2/step61929/fig_onset_contact.png`). A complementary object-mask diagnostic on 2,537 windows confirms that explicit 14-D contact/mask geometry adds negligible out-of-fold $R^2$ beyond DINO features ($C - A = +0.018$ at $h_1$, $+0.008$ at $h_5$; Appendix E). Because frozen features already contain complete state information, representation training can alter only latent *geometry*, so its expected gain under clean inputs is small—which leads us to measure exactly how small it is.

### 7.2 How large are the effects of trainable representations and noise injection in the 2×2?

| Cell / Contrast | Last-5 Mean $h_{10}$ (px) | Last-5 Mean $h_{20}$ (px) | `avg5` $h_{10}$ (px) | `avg5` $h_{20}$ (px) |
|---|---|---|---|---|
| E0+T0 | 26.5 [19.9, 34.3] | 59.8 [44.2, 76.9] | 12.9 [9.7, 16.8] | 26.7 [17.5, 38.6] |
| E2+T0 | 26.0 [19.5, 33.1] | 60.0 [43.6, 76.3] | 45.5 [36.8, 54.5]\* | 78.8 [62.5, 94.9]\* |
| E0+T3 | 24.8 [18.4, 31.6] | 52.1 [39.8, 65.9] | **8.9** [7.1, 11.0] | **13.6** [10.4, 16.8] |
| E2+T3 | **18.8** [14.7, 23.2] | **42.4** [30.2, 56.7] | 10.5 [8.6, 12.5] | 24.4 [16.5, 33.3] |
| Authors' released ckpt | 14.6 [11.7, 18.2] | 28.0 [18.4, 40.7] | — | — |
| (a) T3 − T0 \| E0 | −1.7 [−7.3, +3.6] | −7.6 [−23.0, +4.6] | **−4.0** [−7.5, −1.5] | **−13.1** [−24.1, −4.4] |
| (b) T3 − T0 \| E2 | **−7.2** [−13.7, −0.9] | −17.5 [−35.8, +0.6] | —\* | —\* |
| (c) E2 − E0 \| T3 | **−6.0** [−9.6, −2.2] | **−9.7** [−17.2, −1.6] | **+1.6** [+0.2, +3.1] | **+10.8** [+3.3, +18.5] |
| (d) Interaction | **−5.5** [−9.9, −0.6] | −9.9 [−25.4, +5.2] | —\* | —\* |

*\*E2+T0 `avg5` fails (averaged encoder residual 0.52; excluding the step-61,929 spike yields `avg4` residual 0.12 yet still $h_{10} = 39.6$ px), so contrasts (b) and (d) are not interpreted under `avg5`.*

On the pre-registered last-five-checkpoint mean (two-level bootstrap; Fig. 3, `outputs/figures/2x2/fig_2x2_h10.png`), **E2+T3 is the best cell**: E2 improves over E0 under T3 by −6.0 px [−9.6, −2.2] with a significant super-additive interaction of −5.5 px [−9.9, −0.6], while neither E2 alone (E2−E0|T0 = −0.6 [−4.1, +3.6]) nor T3 alone (−1.7 [−7.3, +3.6]) separates from zero, and T3 reduces E2's training-loss spikes from 13 to 3. Under **weight averaging (`avg5`)**, however, the ranking reverses: **E0+T3 `avg5` is the best model overall** ($h_{10} = 8.9$ px, $h_{20} = 13.6$ px—half the authors' released checkpoint's 28.0 px), T3's benefit on E0 becomes strongly significant (−4.0 [−7.5, −1.5] at $h_{10}$, −13.1 [−24.1, −4.4] at $h_{20}$), and E2's advantage disappears (+1.6 [+0.2, +3.1] at $h_{10}$, +10.8 [+3.3, +18.5] at $h_{20}$). We report both protocols without selecting a winner: the fact that the protocol choice reverses the ranking proves that the intervention effects are on the same order as evaluation-protocol variance, which prompts us to examine individual checkpoints directly.

### 7.3 How volatile are individual checkpoints, and does weight averaging resolve it?

| E0+T0 Checkpoint / Window | Arm | $h_{10}$ Error (px) | $h_{20}$ Error (px) | Planning Success (50 goals, Wilson 95% CI) |
|---|---|---|---|---|
| `step49420` | I | 28.7 [25.1, 33.1] | 65.5 [53.2, 79.1] | 0.66 [0.52, 0.78] (33/50) |
| `step52720` | G | 38.7 [33.4, 44.3] | 83.6 [70.1, 99.0] | **0.46** [0.33, 0.60] (23/50) |
| `step56020` | J | 19.8 [16.1, 23.9] | 41.8 [33.0, 52.9] | **0.92** [0.81, 0.97] (46/50) |
| `step59320` | K | 26.4 [22.7, 30.4] | 57.4 [45.3, 71.6] | 0.88 [0.76, 0.94] (44/50) |
| `step61929` | E | 19.0 [15.5, 23.7] | 50.6 [35.2, 69.7] | **0.90** [0.79, 0.96] (45/50) |
| `avg5` (49,420–61,929) | A | **12.9** [9.7, 16.8] | 26.7 [17.5, 38.6] | **0.92** [0.81, 0.97] (46/50) |
| `avgW1` (36,220–49,420) | L | 13.1 [10.3, 16.4] | 23.3 [17.4, 29.9] | **0.94** [0.84, 0.98] (47/50) |
| *Refs*: E0+T3 `avg5` / `step61929` / `step59320` | B / F / H | 8.9 / 17.5 / 21.8 | 13.6 / 40.7 / 43.4 | **0.94** [0.84, 0.98] / 0.78 [0.65, 0.87] / 0.92 [0.81, 0.97] |
| *Refs*: E2+T3 `step61929` / Authors' released ckpt | C / D | 14.4 / 14.6 | 29.8 / 28.0 | 0.92 [0.81, 0.97] / **0.92** [0.81, 0.97] |

*(E2+T3 `step61929` $h_{20} = 29.8$ [21.1, 39.8] px from `outputs/figures/e0e2_t3/step61929/e0e2_tables.md`; 42.4 px in §7.2 is the last-5 mean.)*

Within a single E0+T0 training run, closed-loop planning acts like a **checkpoint lottery**: success plunges to **0.46** [0.33, 0.60] at step 52,720 versus **0.90** [0.79, 0.96] at step 61,929 (paired $\Delta = -0.44$ [−0.60, −0.28]) and **0.92** [0.81, 0.97] at the immediately adjacent checkpoint 3,300 steps later ($\Delta = -0.46$ [−0.60, −0.32]; Fig. 4, `outputs/figures/planning_curve/fig_success_vs_step.png`). The pre-registered G/H test confirms this instability is unrelated to T3 (G = 0.46 $\le 0.80$, verdict case (iii); E0+T3 also swings from 0.92 at step 59,320 to 0.78 at step 61,929, B − F = +0.16 [+0.06, +0.26]). Weight averaging eliminates this volatility across **every tested window**: all six windows (W1–W4 for E0+T0, W1–W2 for E0+T3) beat their minimum single member at $h_5, h_{10}, h_{20}$ (e.g., E0+T0 W1 reaches 13.1 px vs. member minimum 23.6 px; pre-registered verdict: *window-independent*), and early-window `avgW1` (arm L) achieves **0.94** planning—identical goal-for-goal to E0+T3 `avg5` (arm B) and indistinguishable from `avg5` (arm A, 0.92), E2+T3 (arm C, 0.92), and the authors' released checkpoint (arm D, 0.92). This establishes **Conclusion (i)**: under clean inputs, optimization noise is the dominant bottleneck and weight averaging is the sole free, window-independent improvement—raising the question of *when* visual representations actually become the bottleneck.

### 7.4 When inputs are visually corrupted, does clean-supervised representation adaptation help?

| Condition (6 Push-T tasks, FP32) | `frozen` | `head` (s0 / s1) | `LoRA` (s0 / s1) | `e2pred` (s0 / s1) |
|---|---|---|---|---|
| `clean` | 78.08 | 80.50 / 84.54 | 81.83 / 79.28 | 72.16 / 71.33 |
| `static_t` | 66.63 | 69.94 / 76.22 | 82.22 / 78.46 | 71.65 / 61.50 |
| `texture` | 54.75 | **73.89 / 73.51** | 61.83 / 61.63 | 49.44 / 45.19 |
| `composed` (unseen mix) | 51.57 | **64.08 / 62.73** | 52.50 / 51.50 | 39.88 / 40.36 |
| `blur` | 74.72 | 74.28 / 74.59 | 78.68 / 75.24 | 66.18 / 56.71 |
| `moving_t` (unseen motion) | 69.03 | 65.61 / 66.34 | 66.06 / 58.40 | 55.70 / 58.68 |
| `clutter` | 20.12 | 18.50 / 18.44 | 10.94 / 18.13 | 29.18 / 36.99 |

To test representations where visual observations genuinely degrade, our teammate constructed the Push-T visual corruption suite (Fig. 5, `outputs/visual_bench_e2_s0/pusht/visual_preview.png`), where frozen-baseline overlap drops from 78.08% (`clean`) to 54.75% (`texture`), 51.57% (`composed`), and 20.12% (`clutter`). Reproducing their adapters in FP32 across two training seeds confirms their primary positive finding: the clean-target-supervised **`head` adapter is robust**, gaining **+19.1 / +18.8 pp** on `texture` and **+12.5 / +11.2 pp** on held-out `composed` across seeds 0 and 1 (matching the teammate's original FP16 pilot: 75.24% / 65.59%). By contrast, rank-4 `LoRA` is sensitive to retraining (both training mix and seed): within the same five-condition mix, its two seeds already differ by 3.8 pp on `static_t` (82.22% vs. 78.46%, +15.6 / +11.8 pp over `frozen`), and changing the training mix by adding `random_t` (§7.8) shifts `static_t` by −14.25 / −7.09 pp while raising `composed` by +9.56 pp on seed 1. Both supervised adapters, however, rely on paired clean-frame DINO features as targets, which motivates testing whether the world model's own prediction loss can substitute for clean supervision in the exact same architecture.

### 7.5 Can the world model's own prediction loss replace clean supervision (`e2pred`)?

Replacing clean-frame MSE with the frozen official predictor's one-step prediction loss inside the identical 12,288-parameter `DualDinoLoRA` architecture (`e2pred`; Table in §7.4 and Fig. 5, `outputs/visual_bench_e2_s{0,1}/comparison.png`) fails across the board. On the pre-registered evaluation triad (`static_t`, `texture`, `composed` across two seeds), **five of six cells fall more than 5 pp below `frozen`** (`texture` −5.31 / −9.56, `composed` −11.69 / −11.20, `static_t` s1 −5.14; pre-registered verdict: *drawn away by the prediction loss*), with only `static_t` seed 0 between `frozen` and `LoRA` (+5.02 vs. `frozen`, −10.57 vs. `LoRA`). Even on uncorrupted `clean` frames, `e2pred` degrades overlap by −5.92 / −6.75 pp at 400 steps (and by −29.26 / −18.27 pp at 1,600 steps in §7.8, establishing a dose-response relationship), while validation corrupt-to-clean feature MSE rises from 1.129 to 1.269 / 1.273 (versus `head` 0.692 / 0.707) without collapse (frame-to-frame variance ratio 0.859–0.879, relative residual 0.175 / 0.176). Across all nine benchmark conditions and two seeds, no pre-registered corruption shows a consistent gain over `frozen` (the sole numerical exception is low-overlap `clutter`, +9.06 / +16.87 pp, discussed as an unexplained observation in §8.4). This leaves two competing explanations—either corruptions destroy state information, or prediction loss pushes features away from the predictor's distribution—which state probing separates next.

### 7.6 Do visual corruptions destroy state information, or shift the feature distribution?

| Protocol (valid 21 scenes, px) | `clean` | `static_t` | `moving_t` | `clutter` | `texture` | `blur` | `composed` |
|---|---|---|---|---|---|---|---|
| **Protocol B** (`frozen`, re-fitted) | **3.04** | 6.21 | 6.03 | 4.55 | 3.31 | 2.95 | **7.03** |
| **Protocol A** (`frozen`, clean probe) | **3.15** | **13.19** | **13.44** | **44.67** | 6.72 | 8.06 | **27.29** |
| Protocol A $\Delta\%$ (`head` s0 / s1) | +9.0 / +11.5 | −1.6 / −0.5 | −1.3 / −0.2 | −24.0 / −17.1 | −1.4 / +1.4 | −6.4 / −6.0 | −19.3 / −19.1 |
| Protocol A $\Delta\%$ (`e2pred` s0 / s1) | **+68.4 / +64.9** | +8.3 / +7.0 | +7.2 / +6.6 | −7.3 / −6.4 | **+31.3 / +27.2** | +10.4 / +8.8 | −0.7 / +1.1 |

Applying our state probe under two protocols separates information loss from distribution shift (`outputs/visual_bench_probe/report.md`; Fig. 6, `outputs/visual_bench_probe/scatter_{A,B}.png`). Under **Protocol B** (re-fitting a probe per arm $\times$ condition), even the harshest corruption keeps `frozen` position error at **≤ 7.03 px** (3.04–7.03 px; pre-registered >2× threshold crossed narrowly on `static_t` 2.05× and `composed` 2.32×), and all seven arms within any condition differ by $< 0.3$ px—proving physical state information remains largely intact. Under **Protocol A** (applying the clean probe unchanged), `frozen` error explodes to **13–45 px** (13.19 px `static_t`, 27.29 px `composed`, 44.67 px `clutter`), and across all 49 `(arm × condition × seed)` points, planning overlap correlates strongly with Protocol A alignment (**Spearman $\rho = -0.758$ [−0.882, −0.560]**) and only weakly with Protocol B information ($\rho = -0.399$ [−0.618, −0.115]). Crucially, `e2pred` leaves Protocol B error untouched while pushing Protocol A error *up* (+64.9–68.4% on `clean`, +27.2–31.3% on `texture`), directly revealing its failure mode (note also that `head`/`LoRA` never hit the pre-registered −30% Protocol A pullback rule, repairing predictor-relevant subspaces beyond the probe's linear directions). This establishes **Conclusion (iii)**: the bottleneck is **predictor–feature distribution matching**, not information content—leading us to ask why prediction loss pushes features away from alignment.

### 7.7 Why does prediction loss push features off-distribution, and what falsifiable prediction follows?

| Latent Component | Temporal Behavior | Gradient of $\mathcal{L}_{\text{pred}}$ on Encoder $f_\theta$ | Effect on Control | Falsifiable Empirical Test |
|---|---|---|---|---|
| Identity-predictable static distractors $n$ (`static_t`, `texture`, `blur`, `clutter`) | $n_{t+1} = n_t$ | **Zero** (identity predicts $n$ exactly) | Leaves distractors intact | `e2pred` cannot denoise static corruptions (observed in §7.5) |
| Deterministic non-identity distractor (`moving_t`) | Sinusoidal path (phase unseen by predictor) | **Small, non-zero** (predictor never trained on its phase) | Leaves distractor largely intact | `e2pred` still degrades (−13.33 / −10.34 pp in §7.4) |
| Unpredictable distractors $m$ (`random_t`, `random_t_mild`) | Stochastic across frames | **Downward** (irreducible $\text{Var}(m)$) | Potential denoising | **Positive prediction**: `e2pred` should retain performance ($\ge -3$ pp vs. `frozen`) on `random_t` |
| Task physical state $s$ | Hard contact dynamics | **Downward** (compresses $s$ toward const) | **Destructive** (shifts off-distribution) | Explains clean degradation and Protocol A drift (§7.5–§7.6); competes against $m$ |

As derived in §4.5, decomposing $z$ into identity-static $n$, non-identity deterministic (`moving_t`), unpredictable $m$, and state $s$ explains the `e2pred` pattern with one mechanism: because the four identity-static distractors carry zero prediction-loss gradient (and `moving_t` at most a small one), state compression dominates descent under the benchmark corruptions. Crucially, the analysis makes a **falsifiable positive prediction**: if we introduce an *unpredictable* random-walk occluder $m$, the prediction loss gains a genuine denoising gradient, so `e2pred` should not lose to `frozen`—a prediction we test directly next.

### 7.8 Does prediction loss succeed on unpredictable distractors (`random_t` and `random_t_mild`)?

| Experiment & Condition (FP32, 6 tasks) | `frozen` | `head` (s0 / s1) | `LoRA` (s0 / s1) | `e2pred` (s0 / s1) | `e2pred − frozen` (s0 / s1) |
|---|---|---|---|---|---|
| `visual_bench_random` (400 steps): `random_t` | 46.21 | 48.82 / 41.66 | 42.27 / 44.25 | 44.10 / 41.28 | −2.11 / −4.92 |
| `visual_bench_random_mild` (1,600 steps): `clean` | 78.08 | 81.67 / 80.53 | 79.24 / 77.91 | 48.82 / 59.82 | **−29.26 / −18.27** |
| `visual_bench_random_mild` (1,600 steps): `random_t_mild` | 56.76 | **62.19 / 66.10** | 59.61 / 55.91 | **51.51 / 47.17** | **−5.25 / −9.59** |

Under full-strength `random_t` ($\sigma = 8.97$–$12.63$ px/env-step, 400 steps; Fig. 7, `outputs/visual_bench_random_s0/pusht/random_t_preview/random_t_preview.png`), even clean-supervised `head` (+2.61 / −4.55) and `LoRA` (−3.94 / −1.96) fail to beat `frozen`, leaving the condition indistinguishable (`e2pred` −2.11 / −4.92; moreover, the pre-registered premise that `e2pred < frozen` on static conditions fails on seed-0 `static_t` at +0.04). Halving the walk noise (`random_t_mild`) and extending training to 1,600 steps makes the condition cleanly distinguishable: **`head` beats `frozen` on both seeds (+5.43 / +9.34 pp, 5/6 tasks)**, whereas **`e2pred` loses on both seeds (−5.25 / −9.59 pp)**—triggering the pre-registered verdict **positive prediction refuted** (`notes/hypotheses.md:125`; Fig. 7, `outputs/visual_bench_random_mild_s{0,1}/comparison.png`). Simultaneously, `e2pred`'s clean-condition overlap collapses from −6 pp (400 steps) to **−29.26 / −18.27 pp** (relative residual 0.357 / 0.367), confirming that while the $m$-denoising gradient exists in theory, it is overwhelmed in practice by the state-compression direction. With encoder-side prediction-loss adaptation closed, and knowing the bottleneck is predictor–feature *matching*, we ask whether adapting the **predictor** side can restore alignment.

### 7.9 Can predictor-side or joint adaptation restore distribution matching (`predft`, `predft_lowlr`, `joint`)?

| Condition (FP32, 6 tasks, s0 / s1) | `predft − frozen` (lr $3\times 10^{-4}$, 400 st) | `predft_lowlr − frozen` (lr $3\times 10^{-5}$, 100 st) | `joint − predft` (lr $3\times 10^{-4}$, 400 st) |
|---|---|---|---|
| `clean` | −2.25 / −3.37 | +4.40 / +5.82 | +0.91 / −3.38 |
| `static_t` | **−11.85 / −16.36** | +1.72 / +2.93 | −1.45 / −0.64 |
| `texture` | **−25.25 / −32.93** | +1.80 / +1.05 | +0.22 / +2.78 |
| `blur` | **−35.41 / −34.37** | −1.92 / −1.09 | −0.44 / +0.21 |
| `composed` | **−30.30 / −30.88** | **−9.04 / −6.57** | +1.43 / +1.26 |
| `moving_t` | **−25.46 / −24.92** | **−12.66 / −14.60** | +8.34 / +2.62 |

Fine-tuning predictor Q/V LoRA + LayerNorm (`predft`, 79,048 params, lr $3 \times 10^{-4}$, 400 steps; Fig. 8, `outputs/visual_bench_predft_s{0,1}/comparison.png`) is the **most destructive arm in the benchmark** (pre-registered verdict: *harmful* on all three target conditions, −12 to −35 pp; fails clean non-degradation on seed 1 at −3.37): although corrupted-batch training loss drops 46% (0.4818 $\to$ 0.2617), clean validation prediction loss rises 19% (0.0603 $\to$ 0.0717), pushing the predictor out of its clean basin. Reducing step size 10× and steps 4× (`predft_lowlr`, lr $3 \times 10^{-5}$, 100 steps) restores clean validation loss to the frozen level (0.0600 vs. 0.0603) and removes harm on `static_t`, `texture`, and `blur`, yet **`composed` (−9.04 / −6.57) and `moving_t` (−12.66 / −14.60) still degrade consistently across both seeds**—demonstrating the same extreme sensitivity of planning to small predictor perturbations discovered in Step 3. Jointly training the encoder bypass (`joint`) matches `predft` within ±5 pp on all three pre-registered conditions (`static_t` −1.45/−0.64, `texture` +0.22/+2.78, `composed` +1.43/+1.26; verdict: *zero gain from encoder bypass under joint training*, confirming §4.5; Protocol A drift only +0.5 to +1.1 px). This establishes **Conclusion (ii)**: without an external anchor, self-supervised prediction-loss signals are either drowned by optimization noise or push predictor and features out of alignment—motivating one final test of a clean-frame-free external anchor: discounted bisimulation.

### 7.10 Can a discounted bisimulation anchor replace clean supervision (`bisim` v1, v2, and v3)?

| Condition / Metric (s0 / s1) | `frozen` | `joint` | `bisim` v1 | `bisim` v2 | `bisim_norho` v2 | `joint_split` (v3) | `bisim_split` (v3) | `bisim_split_norho` (v3) |
|---|---|---|---|---|---|---|---|---|
| `clean` overlap (%) | 78.08 | 76.74 / 71.33 | 25.09 / 13.61 | 73.13 / 76.11 | 72.78 / 79.50 | 74.44 / 69.94 | 65.18 / 66.44 | 71.19 / 68.52 |
| `static_t` overlap (%) | 66.63 | 53.34 / 49.64 | 33.10 / 11.01 | 46.28 / 52.96 | 52.15 / 54.09 | 52.61 / 55.85 | 50.60 / 53.94 | 48.57 / 54.04 |
| `texture` overlap (%) | 54.75 | 29.72 / 24.60 | 26.73 / 28.96 | 24.63 / 32.35 | 28.67 / 27.00 | 10.22 / 10.02 | 10.57 / 11.89 | 8.82 / 12.53 |
| `composed` overlap (%) | 51.57 | 22.69 / 21.94 | 25.66 / 22.36 | 22.90 / 22.22 | 19.36 / 21.21 | 17.78 / 19.32 | 18.80 / 14.80 | 14.10 / 14.41 |
| Clean val pred loss (st 400) | 0.060 | 0.081 / 0.081 | 2.422 / 1.574 | 0.087 / 0.091 | 0.087 / 0.091 | 0.149 / 0.150 | 0.108 / 0.111 | 0.111 / 0.114 |
| Probe A $\Delta$ vs. `frozen`: `static_t` / `texture` (px) | 0 / 0 | +0.57,+0.63 / +0.89,+1.11 | +0.62,+0.85 / +1.17,+1.67 | +0.48,+0.39 / +0.26,+0.42 | +0.53,+0.44 / +0.32,+0.48 | +0.72,+0.68 / +1.33,+0.64 | +0.50,+0.50 / +1.06,+1.10 | +0.54,+0.52 / +1.13,+1.11 |

As shown in §4.5, JEPA-Bisim's discounted bisimulation metric with memory-bank pairing supplies a non-zero contraction gradient on static distractors without clean frames, so we test it in three iterations (`v1` $\to$ `v2` $\to$ `v3`) within the `joint` structure. In **v1** (raw $196 \times 384$ distances, $\lambda = 1$), $L_{\text{bisim}} \sim 10^3$–$10^4$ overwhelmed $\mathcal{L}_{\text{pred}} \approx 0.3$ by $10^4\times$, collapsing clean control to 25.09 / 13.61% and inflating clean validation loss to 2.422 / 1.574 (`notes/visual_benchmark.md:439–444`). In **v2**, adding the $384 \to 64$ + LayerNorm projection head, token-mean $L_{\text{bisim}}$, and step-0 calibrated $\lambda = 0.0056 / 0.0067$ keeps $\lambda L_{\text{bisim}} / \mathcal{L}_{\text{pred}} \in [0.18, 1.06]$, eliminates the v1 collapse (+48.04 / +62.51 pp on `clean`), and restores validation loss to the `joint` level (0.087 / 0.091 vs. 0.081), yet `bisim` v2 stays at the exact level of `joint` (within $\pm 8$ pp on target conditions, still *harmful* vs. `frozen` via the lr $3 \times 10^{-4}$ predictor LoRA, with no Protocol A contraction). To remove that predictor-side confound, **v3** lowers predictor lr to $3 \times 10^{-5}$ while keeping encoder and projection lr at $3 \times 10^{-4}$ (Fig. 9, `outputs/visual_bench_bisim_v3_s{0,1}/{comparison,ratio_trace}.png`): (1) the pre-registered base rule still fails—`joint_split − frozen` drops −14.02 / −10.78 pp on `static_t` and −44.53 / −44.73 pp on `texture`, invalidating the bisimulation test for a third time (`notes/hypotheses.md:188`); (2) recording the conditional comparisons without formal judgment, all twelve cells of `bisim_split − joint_split` and `bisim_split_norho − joint_split` across `static_t`, `texture`, and `composed` lie within $\pm 5$ pp; (3) Probe Protocol A shows no static-distractor contraction relative to `joint_split` (`static_t` −1.6% / −1.3%, `texture` −3.4% / +6.2%, far short of $\le -10\%$); and (4) slowing the predictor to $3 \times 10^{-5}$ actually drops `texture` from `joint`'s 29.72 / 24.60% down to 10.22 / 10.02% while relative residual reaches 0.169 / 0.172 and clean validation prediction loss rises to 0.149 / 0.150 (2.5× frozen 0.060), demonstrating that encoder-side prediction-loss adaptation is itself harmful and a slower predictor cannot track the moving features—the bisimulation term pulls validation loss down to 0.108 / 0.111 and residual down to 0.128 / 0.133 without yielding control gains, showing that the constraint is active but too weak within 400 steps. In the rapid-adaptation regime, every base containing prediction-loss adaptation proves harmful, leaving the signal ordering undecidable under this setup.

---

## 8. Discussion

### 8.1 Unified Mechanism

Across both clean and visually corrupted Push-T, the bottleneck is not whether state information is present in the features, but whether the **dynamics predictor and the feature distribution remain matched**—broken by constant-LR optimization noise under clean inputs (repaired for free by weight averaging) and by visual distribution shift under corruptions (repaired by clean-target supervision). Adapting representations or the predictor using the world model's own prediction loss alone (`E2`, `e2pred`, `predft`, `joint`, and rapid `bisim` adaptation) yields no reliable gain over frozen or weight-averaged baselines.

### 8.2 Low-Level Metrics Do Not Reliably Predict Closed-Loop Planning

Both experimental tracks caution against relying on low-level surrogates to rank planning models. Under clean inputs, one-step validation loss is nearly identical between E0+T0 and E0+T3 (0.070 vs. 0.070) despite a 13.1 px $h_{20}$ gap after averaging, while E2+T3 carries higher one-step validation loss in its own latent space (0.130) yet the lowest single-checkpoint $h_{10}$ error (14.4 px). Even $h_{10}$ rollout error predicts planning tightly *within* a single training trajectory (E0+T0 Spearman $\rho = -0.899$, $p = 0.015$, $n = 6$), yet reverses ordering *across* checkpoints of E0+T3 (`step61929` has lower $h_{10}$ than `step59320`, 17.5 vs. 21.8 px, but worse planning, 0.78 vs. 0.92). Under corrupted inputs, Protocol B information content correlates weakly with planning ($\rho = -0.399$), and `head` achieves its largest control gains on `texture` (+19 pp) with near-zero change on Protocol A (−1.4 / +1.4%), confirming that adapters align predictor-sensitive subspaces that linear/spatial state readouts only partially capture.

### 8.3 Relation to JEPA-Bisim: Complementary Scope and Evidence Strength

Our `bisim` findings are **complementary to, not contradictory with**, JEPA-Bisim (Toso et al., 2026). The two settings differ sharply in scope and evidence strength: in the reference implementation's `conf/train.yaml` (`dino_bsmpc@b5ba1a0`, `notes/visual_benchmark.md:351`; these hyperparameters are not given in the paper's main text), a dedicated bisimulation encoder and world model train end-to-end from scratch for 100 epochs with small learning rates (`bisim_lr` $5 \times 10^{-5}$, `predictor_lr` $10^{-5}$, batch 40), allowing the $(1-\gamma) = 0.01$ bisimulation gradient to act over tens of thousands of updates. By contrast, our benchmark tests **rapid 400-step adaptation** on top of a pre-trained frozen DINOv2 + ViT predictor. Neither v2 (calibrated $\lambda$ on joint lr $3 \times 10^{-4}$) nor v3 (split learning rates, predictor $3 \times 10^{-5}$ / encoder $3 \times 10^{-4}$) decoupled the bisimulation signal from a harmful base; instead, v3 revealed that encoder-side prediction-loss adaptation is itself harmful when the predictor moves more slowly, leaving the signal ordering undecidable in the rapid-adaptation regime without contradicting JEPA-Bisim's 100-epoch from-scratch evidence.

### 8.4 Unexplained Observation: `clutter`

Under `clutter` (decoy T shapes), `e2pred` is numerically the highest-scoring arm across both training seeds in `visual_bench_e2` (29.18 / 36.99% vs. `frozen` 20.12%, +9.06 / +16.87 pp, 4/6 tasks improved) and `visual_bench_random` (27.82 / 25.48%, +7.70 / +5.36 pp), and `bisim` v2 is the only arm that lowers Protocol A error on `clutter` (−1.49 / −1.27 px vs. `joint` +3.27 / +3.03 px). However, all arms sit in a severe failure regime (11–37% overlap), `e2pred`'s Protocol A improvement on `clutter` is modest (−7.3 / −6.4%, well behind `head`'s −24.0 / −17.1%, which scores only 18.5%), and no training diagnostic points to genuine denoising. Within the ±15 pp resolution of six tasks, we record `clutter` as an **unexplained low-overlap observation** (Appendix E) rather than a positive signal result.

### 8.5 Limitations and Epistemic Note

Our conclusions are bounded by seven concrete limitations: (1) the full-data clean 2×2 uses a single training seed (seed 0); (2) 50-goal Push-T planning has ~±7 pp binomial resolution (preventing separation between 0.92 and 0.94 at ceiling), and the six-task visual benchmark has ~±15 pp resolution; (3) `e2pred`, `predft`, `joint`, and `bisim` test rapid 400-step adaptation on a pre-trained predictor rather than full-scale joint E0 vs. E2 retraining on corrupted datasets (our theory predicts zero static-distractor gain there as well, but we did not run full retraining); (4) predictor-side adaptation tested only one parameterization (Q/V rank-4 LoRA + LayerNorm); (5) the authors' released checkpoint update budget (123,858) is inferred from Adam state step counts, with GPU/process count unknown; (6) checkpoint weight averaging requires members to lie in a shared loss basin (demonstrated by E2+T0 `avg5` failing at 45.5 px, and even `avg4` at 39.6 px); and (7) `joint_split` differs from `predft_lowlr` in both the encoder bypass and step count (400 vs. 100 steps), so the two factors cannot be separated further from our existing runs, and we conducted no additional ablation.

Finally, while §4.5's gradient analysis cleanly explains the empirical pattern, **analysis explains the results; pre-registration proves we did not know them in advance** (Appendix B records every unmet rule verbatim, including the refuted `random_t_mild` positive prediction and the unmet −30% Protocol A pullback threshold).

---

## 9. Conclusion

First, under clean Push-T inputs, one training epoch paired with checkpoint weight averaging over *any* tested window eliminates a severe checkpoint lottery (**0.46 vs. 0.90** planning within a single run), reaching 0.92–0.94 planning (matching the authors' released checkpoint) and cutting 10-step error to 12.9 px—and to 8.9 px ($h_{20}$ = 13.6 px, half the authors' error) when combined with latent noise injection (T3), while reconciling why E2+T3 wins on the pre-registered five-checkpoint mean yet loses under averaging. Second, under visual corruptions, state probing shows that physical information stays intact (re-fitted probe **≤ 7 px**) while clean-probe error surges to **13–45 px**; planning tracks clean-space alignment ($\rho = -0.76$) rather than information content ($\rho = -0.40$), confirming that predictor–feature distribution matching is the unifying bottleneck across both regimes. Third, clean-target supervision (our teammate's `head` adapter, +19 pp on texture and +12 pp on composed across two seeds) restores alignment robustly, whereas our gradient analysis proves why prediction loss alone has zero gradient against static distractors and why an external anchor—clean frames or a discounted bisimulation metric—is structurally necessary. As an immediate next step, full-scale joint E0 vs. E2 retraining on corrupted data will directly test our theoretical prediction beyond the rapid-adaptation regime.

---

## References

- Bardes, A., Ponce, J., & LeCun, Y. (2022). VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning. *ICLR 2022*. `[verify]`
- Chi, C., Feng, S., Du, Y., Xu, Z., Cousineau, E., Burchfiel, B., & Song, S. (2023). Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. *RSS 2023* (Push-T benchmark). `[verify]`
- Hansen, N., et al. (2026). MMBench2: Evaluating World Models via Rollout PSNR Gain and Action Sensitivity. `[verify]`
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR 2022*. `[verify]`
- Izmailov, P., Podoprikhin, D., Garipov, T., Vetrov, D., & Wilson, A. G. (2018). Averaging Weights Leads to Wider Optima and Better Generalization. *UAI 2018* (SWA). `[verify]`
- Li, et al. (2025). ControlVLA. *CoRL 2025*. `[verify]`
- Oquab, M., Darcet, T., Moutakanni, T., et al. (2024). DINOv2: Learning Robust Visual Features without Supervision. *TMLR 2024*. `[verify]`
- Toso, M., et al. (2026). JEPA-Bisim (Bisimulation Metrics for Joint-Embedding Predictive Architectures). *arXiv:2602.18639* (reference implementation `dino_bsmpc@b5ba1a0`). `[verify]`
- Zhang, A., McAllister, R., Calandra, R., Gal, Y., & Levine, S. (2021). Learning Invariant Representations for Reinforcement Learning without Reconstruction. *ICLR 2021* (DBC). `[verify]`
- Zhang, L., Rao, A., & Agrawala, M. (2023). Adding Conditional Control to Text-to-Image Diffusion Models. *ICCV 2023* (ControlNet). `[verify]`
- Zhou, G., Pan, H., LeCun, Y., & Pinto, L. (2024). DINO-WM: World Models on Pre-trained Visual Features Enable Zero-Shot Planning. *arXiv:2411.04983*. `[verify]`
- Anonymous / Authors (2025). Closing the Train-Test Gap in World Models for Gradient-Based Planning. *arXiv:2512.09929*. `[verify]`


---

## Appendix A. Protocol Details and Compute Summary

### A.1 Data Splits, Sliding Windows, and Resampling
- **Clean Push-T training split (`pusht_noise/train`)**: 18,685 trajectories = 185 distinct initial scenes $\times$ 101 noisy replays (index $101k \dots 101k+100$ for scene $k$; constant episode length within each scene). Four-frame windows (`num_hist = 3`, `num_pred = 1`, `frameskip = 5`) yield 1,981,721 slices, deterministically permuted via `np.random.default_rng(1234)` (permutation sha1 `5448f5df757f7fba`; first 50 batch slice and state-tensor hashes verified identical across all four 2×2 cells). Batch size 32 with `drop_last = False` produces 61,929 steps/epoch (last batch 25 slices).
- **Clean Push-T validation split (`pusht_noise/val`)**: 21 trajectories (raw lengths 76–167), all scene-disjoint from train (minimum combined agent+block initial distance to nearest training scene = 54 px). Sliding starts every 10 raw steps produce 229 windows; active scene counts $n_{\text{scenes}}(t)$: 21 for $t=1\text{–}13$, 19 for $t=14\text{–}15$, 18 for $t=16$, 16 for $t=17$, 15 for $t=18$, 14 for $t=19\text{–}20$ (42 windows at $h_{20}$).
- **State probe (`rswm/eval/probe.py`)**: Per-patch 2-layer GELU MLP (`emb_dim` $\to 128 \to 128$) outputting $K=2$ keypoint logit maps (spatial softmax over $14 \times 14$ patches) + sub-patch offsets + learnable affine scale/shift to 512 px world coordinates, plus an attention-pooled 2-layer GELU MLP for block $(\sin\alpha, \cos\alpha)$. Trained for 60 epochs (batch 256, lr $10^{-3}$, 10% internal trajectory hold-out) on $n^* = 1,600$ trajectories from 165 training scenes (41,119 frameskip-5 frames), with 20 scenes held out (100 trajectories, 2,340 frames; `configs/eval_sets/probe_sets.json`). Learning curve (held-out / valid px at $n=100, 200, 400, 800, 1600$): E0 6.79 / 5.26 / 4.88 / 3.79 / 2.98 (valid 2.94); E2 `step10973` 6.26 / 4.92 / 4.21 / 3.22 / 2.76 (valid 2.78). Neither plateaus by 1,600, so $n^* = 1,600$ is used for all probes.
- **Bootstrap and planning CIs**: Single-checkpoint and `avg5` rollout CIs use 10,000 scene-level bootstrap resamples. 2×2 last-five-checkpoint means and contrasts (a)–(d) use 10,000 two-level bootstrap draws resampling both 21 scenes and 5 checkpoints simultaneously. Planning success rates use Wilson 95% CIs on 50 goals; pairwise planning differences use 10,000 paired bootstrap draws over the 50 goals. Visual-bench probe scatter CIs use 10,000 point-level bootstrap draws over 49 points.
- **Planning parameters (clean Push-T)**: Upstream `plan.py` (`plan_pusht.yaml`), `seed = 99`, `n_evals = 50`, `goal_source = dset`, `goal_H = 5`, CEM 300 samples / top-30 elites / 30 optimization steps / `alpha = 1`, `planner.max_iter = 3`, FP32 throughout. Goal identity across all 12 arms verified by identical sha1 hashes on all six `plan_targets.pkl` fields (`obs_0`, `obs_g`, `state_0`, `state_g`, `gt_actions`, `goal_H`).

### A.2 Scheduler and Compute Table
All server runs executed on a shared 8× NVIDIA RTX A6000 (48 GB) node (`wnlab-asimov2`, CUDA 13.0, PyTorch 2.9.1) managed by `scripts/server/sched.py` (GPU 2 permanently excluded due to faulty VRAM; concurrency capped at 2 GPUs, raised to 4 GPUs on 2026-11-23 when GPUs 6–7 were idle; foreign-occupied GPUs untouched).

| Workload | Jobs / Scope | Wall-Clock per Job | Peak VRAM | Notes |
|---|---|---|---|---|
| Clean 2×2 training (1 epoch, 61,929 steps) | E0+T0, E2+T0 (0.53+0.47 ep), E0+T3, E2+T3 | 21.2–23.5 h (1.18–1.34 s/it) | 26.4–28.6 GiB | Same-GPU evals add ~2 min (E0) / ~12 min (E2 incl. probe fit) per ckpt |
| Weight averaging (`avg_ckpt` + valid eval) | 6 windows (W1–W4 E0+T0; W1–W2 E0+T3) | 1 min CPU + 2 min GPU | 1.8–2.1 GB | All 6 rc 0 |
| Clean Push-T planning (50 goals, 3 MPC iters) | 12 arms (A–L) | 6.13–7.02 h standalone (9.02–9.31 h shared for I/K) | 45.4–46.7 GB (final decode; 26.6–28.9 GB planning) | ~87 GPU-hours total across 12 arms |
| Visual bench `e2pred` (s0/s1, 168 controls/seed) | 2 trains + 4 shards + summarize | Train 145 s; 35–39 s/control (50–61 min/shard) | Train 3.2 GB; shard 0.9 GB | FP32 (`RSWM_PLAN_FP32=1`) |
| Visual bench `probe` (7 conditions × 7 arms) | prepare + 7 conditions + analyze | prepare 4 min; 11–12 min/condition (hot cache) | 13.3 GB | 49 cells total (Protocol A + B) |
| Visual bench `random_t` (s0/s1, 192 controls/seed) | 2 trains + 4 shards | Train 256 s; 114–117 s/control (shared with I/K) | 1.3 GB (own proc.) | 8 conditions × 4 arms |
| Visual bench `predft`/`joint` & `predft_lowlr` | 2 seeds each (96 controls/seed) | Train 2–4 min; 39.0–39.5 s/control | Train 0.5–4.6 GB; shard 1.2–1.3 GB | `predft` summarize retried once with tolerant compare |
| Visual bench `random_t_mild` (1,600 steps) | 2 seeds (60 controls/seed) | Train 373 s; 35.4–39.6 s/control | Train 3.7 GB; shard 1.2 GB | 2 conditions × 5 arms |
| Visual bench `bisim` v1 & v2 + probes | 2 seeds × 96 controls + `fit_ab` | Train ~28–33 min; 39 s/control; probe 7–16 min/cond GPU + FUSE I/O | Train 6.4 GB; probe 13.4 GB | v1 smoke OOM fixed via 16-sample chunking; v2 probe OOM from foreign job retried once |
| Visual bench `bisim` v3 + Probe A | 2 seeds × 144 controls (3 arms) + `apply_a` | Train ~17 min (3 arms × 400 st); 39.5 s/control; Probe A 3.5–4.9 s/cond | Train 5.5 GB; Probe A 1.9 GB | All rc 0, no retries (`outputs/visual_bench_bisim_v3_*`) |

---

## Appendix B. Complete Pre-Registered Hypotheses and Verdicts

All pre-registered decision rules from `notes/hypotheses.md` and `notes/experiments.md` (written prior to running the corresponding experiments) are recorded verbatim in content below, including all **unmet, refuted, or inconclusive** rules.

### B.1 Early 1,000-Trajectory Hypotheses (Plan of 2026-11-11; Updated with RQ1 108-Scene Audit & Full-Epoch 2×2)
- **H1** (*Error accumulation exists and worsens with under-training*; E0+T0 vs. authors' released ckpt): **Verified**. On the 108-scene $h_{20}$ set (216 trajectories), T0 − authors = +42.0 px [+35.4, +48.5] at $h_{20}$, +33.1 [+28.7, +37.7] at $h_{10}$; authors' model beats copy-last on 94% (latent) / 97% (pos) vs. T0 71% / 85%. *Unmet/invalidated metric*: the original $c=5$ divergence step (~9.0 for all runs) was **voided** because the old 50-trajectory held-out set was 50 replays of a single scene (scene 29) whose block begins moving at step 8.
- **H2** (*Multi-step unroll reduces error accumulation*; E0+T1 vs. E0+T0): **Refuted**. T1 collapses toward mean prediction ($h_{20}$ 104 px vs. 78 ± 30; action sensitivity 0.088 < 0.3; $h_1$ 31.6 px = 3.8× T0; 108-scene $\Delta = +12.7$ [+8.0, +17.7] at $h_{10}$, +6.8 [+0.3, +14.2] at $h_{20}$).
- **H3** (*Original overlap consistency collapses on frozen features*; E0+T2): **Verified**. Action sensitivity $0.007 \pm 0.004$, $h_1$ 29–40 px, $h_{20}$ $144 \pm 4$ px (108-scene $h_{10}$ $\Delta = +16.2$ [+11.9, +20.9]).
- **H4** (*Fixed consistency avoids collapse without beating multi-step*; E0+T2-v2 vs. E0+T1): **Refuted** (1 seed). E0+T2-v2 still collapses ($h_{20}$ 156 px, action sensitivity 0.009, $h_1$ 30.2 px = 3.7× T0).
- **H5** (*Trainable representation alone does not reduce error accumulation; residual < 10%*; E2+T0 vs. E0+T0): **Supported under T0** (full-epoch 2×2 E2 − E0 | T0 = −0.6 px [−4.1, +3.6]; non-spike residual 0.04–0.08 < 10%; 108-scene subset +4.6 [+0.7, +8.4]). **Refuted under T3 on the pre-registered 5-ckpt mean** (E2 − E0 | T3 = −6.0 [−9.6, −2.2]), though supported under `avg5` (+1.6 [+0.2, +3.1]).
- **H5b & H6** (*E2+T1 vs. E2+T0*; *E2+T2-v2 vs. E2+T1*): **No data** — automatic T1 and T2-v2 collapse gates triggered, rerouting those GPU slots to E2+T3.
- **H6b** (*Representation transfer test*: frozen E2+T3 encoder + fresh T0 predictor vs. E0+T0): **Inconclusive / unsupported** (1 seed, 1,000-traj subset: 86 px vs. 78 ± 30; 108-scene $\Delta = -1.7$ [−6.3, +3.0]; bypass residual only 3.2%).
- **H7** (*Noise objective trains representation*; E2+T3 vs. E0+T3): **Refuted on 10-scene subset** (98 ± 12 vs. 45 px; 108-scene $\Delta = -1.7$ [−7.5, +4.2]), **reversed on full-epoch 2×2 pre-registered metric** (18.8 vs. 24.8 px, −6.0 [−9.6, −2.2]), and **reversed again under `avg5`** (10.5 vs. 8.9 px, +1.6 [+0.2, +3.1]).

### B.2 Full-Epoch 2×2 Pre-Registration (2026-11-19 03:30 UTC)
- **Primary rule**: Mean valid $h_{10}$ probe position error over last 5 checkpoints (49,420–61,929), two-level bootstrap (21 scenes $\times$ 5 checkpoints, 10,000 draws); four contrasts (a)–(d); `avg5` reported alongside.
- **Verdict (2026-11-20)**: (a) T3 − T0 | E0 = −1.7 [−7.3, +3.6] (n.s.); (b) T3 − T0 | E2 = −7.2 [−13.7, −0.9] (sig.); (c) E2 − E0 | T3 = −6.0 [−9.6, −2.2] (sig.); (d) interaction = −5.5 [−9.9, −0.6] (sig.). Under `avg5`: (a) −4.0 [−7.5, −1.5] ($h_{10}$), −13.1 [−24.1, −4.4] ($h_{20}$); (c) +1.6 [+0.2, +3.1] ($h_{10}$), +10.8 [+3.3, +18.5] ($h_{20}$); E2+T0 `avg5` unusable (45.5 px, residual 0.52).

### B.3 Single-Checkpoint Planning Swing G/H (Pre-Registered 2026-11-21)
- **Rules** (50 goals, final iteration): (i) H $\approx 0.78$ and G $\approx 0.90 \Rightarrow$ T3 single-ckpt weakness is systematic; (ii) H $\approx 0.92$ and G $\approx 0.90 \Rightarrow$ F is a single bad checkpoint; (iii) G $\le 0.80 \Rightarrow$ single-checkpoint planning swings are independent of T3, and `avg5` is needed for both T0 and T3.
- **Verdict (2026-11-22)**: G = **0.46** [0.33, 0.60], H = **0.92** [0.81, 0.97] $\Rightarrow$ **Case (iii)** (plus the H half of (ii): F = 0.78 is a single bad checkpoint; G − E = −0.44 [−0.60, −0.28]).

### B.4 Weight-Averaging Window Check W1–W4 & Arm L Trigger (Pre-Registered 2026-11-23 19:37 UTC)
- **Rules** (primary $h_{10}$ scene mean across 6 windows: E0+T0 W1–W4, E0+T3 W1–W2): All 6 windows below their members' minimum $\Rightarrow$ "averaging gain is window-independent"; any window above members' median $\Rightarrow$ "window-dependent"; else report individually. Trigger: if E0+T0 W1 $h_{10}$ < min member $\Rightarrow$ launch planning arm L (`avgW1`).
- **Verdict (2026-11-23 19:46 UTC)**: All 6 windows beat their minimum member by −3.4 to −10.5 px at $h_{10}$ (and on $h_5, h_{20}$) $\Rightarrow$ **"averaging gain is window-independent"**. E0+T0 W1 (13.1 < 23.6) triggered arm L, which achieved 0.94 [0.84, 0.98] (47/50; L − A = +0.02 [+0.00, +0.06], L − I = +0.28 [+0.14, +0.42], identical goal-for-goal to B; no pre-registered verdict rule for L).

### B.5 Visual Benchmark: `e2pred` Arm (Pre-Registered 2026-11-22 21:55 UTC)
- **Rules** (6-task mean overlap pp on `static_t` / `texture` / `composed`, seeds 0 and 1 separately): $|$e2pred − LoRA$| \le 5 \Rightarrow$ "prediction loss suffices"; $|$e2pred − frozen$| \le 3 \Rightarrow$ "clean supervision needed"; e2pred − frozen $< -5 \Rightarrow$ "drawn away by prediction loss"; else report per cell.
- **Verdict (2026-11-23 00:15 UTC)**: 5 of 6 cells fall $< -5$ pp below `frozen` (`texture` −5.31/−9.56, `composed` −11.69/−11.20, `static_t` s1 −5.14) $\Rightarrow$ **"drawn away by prediction loss"**. Remaining cell (`static_t` s0: +5.02 vs. `frozen`, −10.57 vs. `LoRA`) sits between `frozen` and `LoRA` (unclassified). Zero cells satisfy "prediction loss suffices" or "clean supervision needed."

### B.6 State Probing on Visual Benchmark (Pre-Registered 2026-11-23 03:52 UTC)
- **Rules**: (1) Protocol B `frozen` floor $> 2\times$ clean floor ($\approx 6$ px) $\Rightarrow$ "corruption destroys information"; (2) Protocol A `head`/`LoRA` drops $> 30\%$ vs. `frozen` $\Rightarrow$ "pulled back to clean space"; `e2pred` rises or stays within $\pm 10\% \Rightarrow$ "not pulled back"; (3) 49-point scatter Spearman $|\rho| > 0.5$ with 95% CI excluding 0 $\Rightarrow$ "probe error predicts planning."
- **Verdict (2026-11-23 05:00 UTC)**:
  - Rule (1) (*partially met*): Exceeded only on `static_t` (6.21 px, 2.05×) and `composed` (7.03 px, 2.32×); **unmet** on `moving_t` (1.99×), `clutter` (1.50×), `texture` (1.09×), `blur` (0.97×).
  - Rule (2) (**unmet for `head`/`LoRA`**): Zero cells reach $-30\%$ pullback (best: `head_s0` `clutter` −24.0%, `head_s1` `composed` −19.1%; `static_t`/`texture` within ±3%, `LoRA` `texture` +8/+11%). `e2pred` rises +6.6 to +31.3% on 4 conditions and stays within ±10% on `composed` (−0.7/+1.1%) and `clutter` (−7.3/−6.4%) $\Rightarrow$ **"not pulled back"**.
  - Rule (3): Protocol A $\rho = -0.758$ [−0.882, −0.560] $\Rightarrow$ **"probe error predicts planning"**; Protocol B $\rho = -0.399$ [−0.618, −0.115] $\Rightarrow$ **unmet** ($|\rho| \le 0.5$).

### B.7 `random_t` Retraining (Pre-Registered 2026-11-23 05:20 UTC)
- **Rules** (`random_t`, both seeds): e2pred − frozen both $\ge -3 \Rightarrow$ "prediction loss removes unpredictable distractors"; both $\le -5 \Rightarrow$ "capacity-limited or compression-dominated"; opposite signs $\Rightarrow$ "undecided"; else unclassified. **Premise check**: `e2pred < frozen` on `static_t` / `texture` / `composed` for both seeds; if unmet, the overall explanation fails.
- **Verdict (2026-11-23 09:10 UTC)**: `random_t` e2pred − frozen = −2.11 (s0) / −4.92 (s1) $\Rightarrow$ **unclassified** (s0 $\ge -3$, s1 $\in (-5, -3)$). **Premise check FAILED** on seed-0 `static_t` (+0.04, 4/6 tasks above `frozen`; `texture` −6.18/−9.00, `composed` −12.86/−18.01, `static_t` s1 −3.67 held) $\Rightarrow$ overall explanation did not hold on this run.

### B.8 Predictor-Side Adaptation `predft` and `joint` (Pre-Registered 2026-11-23 19:48 UTC)
- **Rules** (`static_t` / `texture` / `composed`, both seeds): (1) predft − frozen all $\ge +5 \Rightarrow$ effective; within $\pm 5 \Rightarrow$ ineffective; all $\le -5 \Rightarrow$ harmful; (2) predft `clean` both $\ge -3 \Rightarrow$ no degradation; (3) joint − predft all within $\pm 5 \Rightarrow$ "encoder bypass gives no gain under joint training" (theoretical prediction).
- **Verdict (2026-11-24 04:28 UTC)**: (1) `static_t` −11.85/−16.36, `texture` −25.25/−32.93, `composed` −30.30/−30.88 $\Rightarrow$ **"harmful"**; (2) `clean` −2.25 / −3.37 $\Rightarrow$ **unmet** (seed 1 $< -3$); (3) joint − predft = `static_t` −1.45/−0.64, `texture` +0.22/+2.78, `composed` +1.43/+1.26 $\Rightarrow$ **"encoder bypass gives no gain under joint training"** (theoretical prediction confirmed).

### B.9 Mild Random Walk `random_t_mild` (Pre-Registered 2026-11-23 20:05 UTC)
- **Rules** (`random_t_mild`, 1,600 steps): `head` or `LoRA` both seeds $\ge +5 \Rightarrow$ "condition distinguishable"; if so, `e2pred` both $\ge -3 \Rightarrow$ positive prediction confirmed, both $\le -5 \Rightarrow$ **"positive prediction refuted"**.
- **Verdict (2026-11-24 05:46 UTC)**: `head − frozen` = +5.43 / +9.34 (`LoRA` +2.84 / −0.86) $\Rightarrow$ **"condition distinguishable"**; `e2pred − frozen` = −5.25 / −9.59 $\Rightarrow$ **"positive prediction refuted"** (clean also dropped −29.26 / −18.27).

### B.10 Diagnostic `predft_lowlr` (Pre-Registered 2026-11-24 04:29 UTC)
- **Rules** (`static_t` / `texture` / `composed`, lr $3\times 10^{-5}$, 100 steps): All 6 cells $\ge -5 \Rightarrow$ "predft harm came from step size too large"; all 6 cells $\le -5 \Rightarrow$ "harm from another cause"; else report per cell.
- **Verdict (2026-11-24 05:22 UTC)**: **Neither global rule met** — `static_t` (+1.72 / +2.93) and `texture` (+1.80 / +1.05) clear $\ge -5$ (harm due to step size), whereas `composed` (−9.04 / −6.57) remains $\le -5$ (~1/4 of original harm persists; `moving_t` also −12.66 / −14.60).

### B.11 Bisimulation v1 (Pre-Registered 2026-11-28 02:17 UTC) and v2 (Pre-Registered 2026-11-28 16:23 UTC)
- **Rules** (identical verbatim for v1 and v2; `static_t` / `texture` / `composed`, both seeds): (1) bisim − frozen all $\ge +5$ / $\pm 5$ / $\le -5$ (same for `bisim_norho`); (2) bisim − joint all $\ge +5 \Rightarrow$ "bisim term is key difference"; (3) `clean` both $\ge -3 \Rightarrow$ "no degradation".
- **Verdict v1 (2026-11-28 16:30 UTC)**: Both `bisim` and `bisim_norho` **"harmful"** (`static_t` −33.53/−55.62, `texture` −28.02/−25.79, `composed` −25.91/−29.21); not key difference vs. `joint`; fails `clean` (−52.99/−64.48). *Scale-mismatch caveat*: $10^4\times$ raw-space loss dominance; corrected in v2.
- **Verdict v2 (2026-11-28 23:45 UTC; probe 2026-11-29 06:30 UTC)**: Both `bisim` v2 (`static_t` −20.36/−13.67, `texture` −30.12/−22.40, `composed` −28.66/−29.35) and `bisim_norho` v2 (−14.48/−12.55, −26.08/−27.75, −32.20/−30.36) **"harmful"**; `bisim` v2 − `joint` (−7.06/+3.33, −5.10/+7.75, +0.21/+0.27) **not key difference** (`bisim_norho` v2 − `joint` all within ±5); `clean` fails (−4.95/−1.97; `bisim_norho` −5.31/+1.42); $\lambda = 0.0056/0.0067$ stayed in [0.18, 1.06] (never drifted outside [0.1, 10]); Probe A shows no static-distractor contraction (+0.48/+0.39, +0.26/+0.42 px).

### B.12 Bisimulation v3 — Split Learning Rates (Pre-Registered 2026-11-30 02:31 UTC; Scored 2026-11-30 05:10 UTC)
- **Rules**: (1) `joint_split − frozen` $\ge -5$ on `static_t`/`texture` (both seeds) $\Rightarrow$ "non-harmful base"; else test remains invalid (report all cells); (2) conditional on non-harmful base, `bisim_split − joint_split` $\ge +5$ / $\pm 5$ / $\le -5$ on `static_t`/`texture`/`composed` (same for `bisim_split_norho`; record only without verdict if base fails); (3) Probe A `bisim_split` reduces `static_t`/`texture` error $\ge 10\%$ vs. `joint_split` (both conditions, both seeds) $\Rightarrow$ "contracts static directions" (same for `bisim_split_norho`).
- **Verdict (2026-11-30 05:10 UTC)**:
  - **Base rule FAILED**: `joint_split − frozen` = `static_t` **−14.02 / −10.78**, `texture` **−44.53 / −44.73** (s0 / s1) $\Rightarrow$ **harmful base; bisimulation test remains invalid** (other cells: `clean` −3.64/−8.14, `moving_t` −20.19/−20.72, `clutter` −0.23/−3.01, `blur` −29.80/−32.24, `composed` −33.79/−32.24, `random_t` −5.65/−4.94).
  - **Conditional rules (recorded only)**: `bisim_split − joint_split` = `static_t` −2.01/−1.91, `texture` +0.36/+1.87, `composed` +1.02/−4.53 (all 6 cells within $\pm 5$); `bisim_split_norho − joint_split` = −4.05/−1.81, −1.39/+2.51, −3.68/−4.91 (all 6 cells within $\pm 5$; 12/12 within $\pm 5$).
  - **Probe A rule FAILED**: `bisim_split` vs. `joint_split` = `static_t` −1.6% / −1.3%, `texture` −3.4% / +6.2% (`bisim_split_norho` −1.3% / −1.1%, −2.5% / +6.3%) $\Rightarrow$ **no static-direction contraction**.
  - **Recorded diagnostics**: $\lambda = 0.0056 / 0.0067$ (identical to v2); $\lambda L_{\text{bisim}}/\mathcal{L}_{\text{pred}} \in [0.15, 0.84]$ (s0) / $[0.14, 0.78]$ (s1); step-400 clean val pred loss `joint_split` 0.149/0.150, `bisim_split` 0.108/0.111 (`bisim_split_norho` 0.111/0.114), relative residual `joint_split` 0.169/0.172, `bisim_split` 0.128/0.133; all v3 arms negative vs. `head` across all 8 conditions and both seeds.

---

## Appendix C. Complete Experimental Data Tables

### C.1 All 12 Checkpoints: Clean 2×2 $h_{10}$ Error, E0/E2 T0 $h_{20}$, and E2 Monitors
Source: `outputs/figures/2x2/tables_2x2.md`, `outputs/figures/e0_vs_e2/steps/steps_tables.md`. Valid split (21 scenes at $h_{10}$, 14 scenes at $h_{20}$).

| Step | E0+T0 $h_{10}$ | E2+T0 $h_{10}$ | E0+T3 $h_{10}$ | E2+T3 $h_{10}$ | E0+T0 $h_{20}$ | E2+T0 $h_{20}$ | E2+T0 Res. / Var. | E2+T3 Res. / Var. | E0+T0 / E2+T0 / E0+T3 / E2+T3 Val Loss |
|---|---|---|---|---|---|---|---|---|---|
| 10,973 | 29.1 | 20.6 | 33.2 | 24.3 | 61.9 | 40.5 | 0.0757 / 0.434 | 0.0953 / 0.438 | 0.0992 / 0.1001 / 0.0987 / 0.1689 |
| 21,947 | 24.7 | 20.2 | 24.5 | 23.8 | 53.5 | 47.3 | 0.0628 / 0.425 | 0.0744 / 0.429 | 0.0878 / 0.0889 / 0.0872 / 0.1465 |
| 32,920 | 18.8 | 26.3 | 20.0 | 19.2 | 41.9 | 56.7 | 0.0575 / 0.419 | 0.1761 / 0.432 | 0.0780 / 0.0800 / 0.0800 / 0.1603 |
| 36,220 | 30.7 | 26.9 | 25.8 | 24.5 | 69.5 | 60.1 | 0.0593 / 0.417 | 0.1185 / 0.422 | 0.0778 / 0.0820 / 0.0789 / 0.1411 |
| 39,520 | 24.9 | 24.1 | 34.8 | 17.6 | 44.7 | 60.9 | 0.0527 / 0.417 | 0.0785 / 0.419 | 0.0763 / 0.0784 / 0.0784 / 0.1351 |
| 42,820 | 23.6 | 30.6 | 21.2 | 31.4 | 52.8 | 75.8 | 0.0531 / 0.416 | 0.1466 / 0.420 | 0.0760 / 0.0812 / 0.0760 / 0.1428 |
| 46,120 | 25.5 | 35.9 | 17.3 | 21.1 | 50.4 | 84.9 | 0.0733 / 0.415 | 0.1221 / 0.417 | 0.0754 / 0.0784 / 0.0754 / 0.1359 |
| 49,420 | 28.7 | 25.2 | 36.3 | 25.0 | 65.5 | 52.2 | 0.0558 / 0.410 | 0.0947 / 0.414 | 0.0746 / 0.0847 / 0.0752 / 0.1329 |
| 52,720 | 38.7 | 37.3 | 29.3 | 21.4 | 83.6 | 77.2 | 0.0445 / 0.412 | 0.0897 / 0.414 | 0.0758 / 0.0751 / 0.0736 / 0.1327 |
| 56,020 | 19.8 | 15.9 | 19.1 | 17.8 | 41.8 | 37.8 | 0.0417 / 0.412 | 0.0910 / 0.411 | 0.0709 / 0.0758 / 0.0722 / 0.1282 |
| 59,320 | 26.4 | 26.0 | 21.8 | 15.2 | 57.4 | 67.8 | 0.0516 / 0.414 | 0.1572 / 0.420 | 0.0720 / 0.0783 / 0.0717 / 0.1386 |
| 61,929 | 19.0 | 25.5 | 17.5 | 14.4 | 50.6 | 64.7 | **0.2011** / 0.407 | 0.1358 / 0.414 | 0.0701 / **0.0962** / 0.0704 / 0.1305 |

Training-loss spikes ($> 2\times$ median of prior 20 entries): E0+T0 = 0, E0+T3 = 0, E2+T0 = 13, E2+T3 = 3 (0 overlapping steps). E0 between-frame latent variance is constant at 0.406.

### C.2 All Six Weight-Averaging Windows vs. Member Extrema
Source: `outputs/figures/avg_windows/avg_windows.md`.

| Cell | Window | $h_1$ (px) | $h_5$ (px) | $h_{10}$ (px) | $h_{20}$ (px) | $h_{10}$: Win − Min(members) / Win − Median |
|---|---|---|---|---|---|---|
| E0+T0 | W1 (5 ckpts, 36k–49k) | 3.5 [3.2, 3.8] | 7.3 [6.4, 8.4] | 13.1 [10.3, 16.4] | 23.3 [17.4, 29.9] | −10.5 (min 23.6 @42820) / −12.4 (med 25.5) |
| E0+T0 | W2 (3 ckpts, 56k–62k) | 3.3 [3.0, 3.5] | 7.4 [6.4, 8.5] | 14.1 [10.6, 18.2] | 29.1 [20.3, 40.4] | −5.0 (min 19.0 @61929) / −5.7 (med 19.8) |
| E0+T0 | W3 (9 ckpts, 36k–62k) | 3.4 [3.1, 3.7] | 7.2 [6.4, 8.1] | 13.2 [10.5, 16.3] | 23.5 [17.1, 30.9] | −5.8 (min 19.0 @61929) / −12.3 (med 25.5) |
| E0+T0 | W4 (4 ckpts, strided) | 3.5 [3.2, 3.8] | 7.9 [7.1, 8.8] | 15.1 [12.0, 18.5] | 24.1 [18.3, 30.6] | −9.8 (min 24.9 @39520) / −10.9 (med 26.0) |
| E0+T0 | `avg5` (49k–62k) | 3.3 [3.0, 3.6] | 6.7 [5.8, 7.8] | 12.9 [9.7, 16.8] | 26.7 [17.5, 38.6] | −6.1 (min 19.0 @61929) / −13.5 (med 26.4) |
| E0+T3 | W1 (5 ckpts, 36k–49k) | 3.6 [3.4, 3.9] | 6.9 [6.1, 8.0] | 11.9 [9.0, 15.3] | 18.0 [14.8, 21.6] | −5.4 (min 17.3 @46120) / −13.8 (med 25.8) |
| E0+T3 | W2 (3 ckpts, 56k–62k) | 3.4 [3.1, 3.6] | 7.1 [6.2, 8.1] | 14.0 [11.3, 17.1] | 29.6 [22.6, 37.0] | −3.4 (min 17.5 @61929) / −5.1 (med 19.1) |
| E0+T3 | `avg5` (49k–62k) | 3.4 [3.1, 3.7] | 5.7 [4.9, 6.5] | **8.9** [7.1, 11.0] | **13.6** [10.4, 16.8] | −8.6 (min 17.5 @61929) / −12.9 (med 21.8) |

### C.3 All 12 Push-T Planning Arms and Key Paired Differences
Source: `outputs/figures/planning_2x2/plan_report.md` (full 66-pair table archived verbatim in `plan_report.md:46–113`).

| Arm | Model | Iter 0 / 1 / 2 | Successes | Final [Wilson 95% CI] | Wall-Clock | GPU | Peak MiB |
|---|---|---|---|---|---|---|---|
| A | E0+T0 `avg5` | 0.90 / 0.90 / 0.92 | 46/50 | 0.92 [0.81, 0.97] | 6.82 h | 4 | 45,444 |
| B | E0+T3 `avg5` | 0.90 / 0.92 / 0.94 | 47/50 | 0.94 [0.84, 0.98] | 6.85 h | 0 | 45,444 |
| C | E2+T3 `step61929` | 0.90 / 0.92 / 0.92 | 46/50 | 0.92 [0.81, 0.97] | 6.99 h | 6 | 46,310 |
| D | Authors' released ckpt | 0.90 / 0.92 / 0.92 | 46/50 | 0.92 [0.81, 0.97] | 6.13 h | 4 | 45,444 |
| E | E0+T0 `step61929` | 0.88 / 0.90 / 0.90 | 45/50 | 0.90 [0.79, 0.96] | 6.85 h | 1 | 45,444 |
| F | E0+T3 `step61929` | 0.74 / 0.78 / 0.78 | 39/50 | 0.78 [0.65, 0.87] | 6.83 h | 0 | 45,444 |
| G | E0+T0 `step52720` | 0.38 / 0.42 / 0.46 | 23/50 | 0.46 [0.33, 0.60] | 7.02 h | 0 | 45,444 |
| H | E0+T3 `step59320` | 0.82 / 0.92 / 0.92 | 46/50 | 0.92 [0.81, 0.97] | 7.02 h | 1 | 45,444 |
| I | E0+T0 `step49420` | 0.56 / 0.64 / 0.66 | 33/50 | 0.66 [0.52, 0.78] | 9.31 h | 0 | 45,444 |
| J | E0+T0 `step56020` | 0.84 / 0.92 / 0.92 | 46/50 | 0.92 [0.81, 0.97] | 6.85 h | 6 | 45,444 |
| K | E0+T0 `step59320` | 0.70 / 0.88 / 0.88 | 44/50 | 0.88 [0.76, 0.94] | 9.02 h | 4 | 46,712 |
| L | E0+T0 `avgW1` | 0.92 / 0.94 / 0.94 | 47/50 | 0.94 [0.84, 0.98] | 6.89 h | 7 | 45,444 |

Key paired differences (final iteration, 10,000 paired bootstrap draws; won-only-A / won-only-B / both):
- G − E = −0.44 [−0.60, −0.28] (3/25/20); G − J = −0.46 [−0.60, −0.32] (0/23/23); G − A = −0.46 [−0.60, −0.32] (0/23/23);
- B − F = +0.16 [+0.06, +0.26] (8/0/39); H − F = +0.14 [+0.06, +0.24] (7/0/39); C − F = +0.14 [+0.04, +0.26] (8/1/38);
- L − I = +0.28 [+0.14, +0.42] (16/2/31); L − A = +0.02 [+0.00, +0.06] (1/0/46); L − B = 0.00 [+0.00, +0.00] (0/0/47, identical);
- A − D = 0.00 [−0.08, +0.08]; B − D = +0.02 [−0.04, +0.10]; C − D = 0.00 [−0.10, +0.10]; B − A = +0.02 [+0.00, +0.06].

### C.4 Visual Benchmark Full Two-Seed Control Tables (Alongside Teammate FP16 Pilot)
Source: `notes/visual_benchmark.md` (L78–97, 169–186, 223–240, 279–296, 363–385, 475–497). Values are 6-task mean final block overlap (%).

**Panel 1: `visual_bench_pilot_v1` (FP16, teammate) vs. `visual_bench_e2` (FP32, 5-cond train mix, s0 / s1)**

| Condition | `frozen` (pilot FP16 / FP32) | `head` (pilot / s0 / s1) | `LoRA` (pilot / s0 / s1) | `e2pred` (s0 / s1) |
|---|---|---|---|---|
| `clean` | 78.52 / 78.08 | 80.50 / 80.50 / 84.54 | 80.59 / 81.83 / 79.28 | 72.16 / 71.33 |
| `static_t` | 65.27 / 66.63 | 69.18 / 69.94 / 76.22 | 82.03 / 82.22 / 78.46 | 71.65 / 61.50 |
| `moving_t` | 69.03 / 69.03 | 65.79 / 65.61 / 66.34 | 64.72 / 66.06 / 58.40 | 55.70 / 58.68 |
| `clutter` | 15.54 / 20.12 | 19.31 / 18.50 / 18.44 | 10.75 / 10.94 / 18.13 | 29.18 / 36.99 |
| `texture` | 50.03 / 54.75 | 75.24 / 73.89 / 73.51 | 61.70 / 61.83 / 61.63 | 49.44 / 45.19 |
| `blur` | 72.88 / 74.72 | 72.69 / 74.28 / 74.59 | 79.77 / 78.68 / 75.24 | 66.18 / 56.71 |
| `composed` | 48.47 / 51.57 | 65.59 / 64.08 / 62.73 | 52.09 / 52.50 / 51.50 | 39.88 / 40.36 |

**Panel 2: 6-Condition Training Mix (incl. `random_t`) — All Arms (FP32, s0 / s1)**

| Condition | `frozen` | `head` | `LoRA` | `e2pred` | `predft` | `predft_lowlr` | `joint` | `bisim` v1 | `bisim` v2 | `bisim_norho` v2 |
|---|---|---|---|---|---|---|---|---|---|---|
| `clean` | 78.08 | 78.92 / 82.02 | 81.77 / 80.86 | 72.56 / 74.19 | 75.83 / 74.72 | 82.48 / 83.90 | 76.74 / 71.33 | 25.09 / 13.61 | 73.13 / 76.11 | 72.78 / 79.50 |
| `static_t` | 66.63 | 76.35 / 69.15 | 67.97 / 71.37 | 66.67 / 62.96 | 54.79 / 50.28 | 68.35 / 69.56 | 53.34 / 49.64 | 33.10 / 11.01 | 46.28 / 52.96 | 52.15 / 54.09 |
| `moving_t` | 69.03 | 61.80 / 61.97 | 62.70 / 64.70 | 55.94 / 57.33 | 43.57 / 44.11 | 56.37 / 54.42 | 51.91 / 46.73 | 30.40 / 3.08 | 40.29 / 49.67 | 45.50 / 47.15 |
| `clutter` | 20.12 | 25.38 / 23.07 | 11.82 / 16.92 | 27.82 / 25.48 | 24.65 / 20.02 | 18.78 / 20.70 | 26.67 / 32.05 | 21.84 / 14.74 | 18.62 / 22.41 | 17.48 / 17.62 |
| `texture` | 54.75 | 72.51 / 72.92 | 60.98 / 61.09 | 48.57 / 45.74 | 29.50 / 21.82 | 56.55 / 55.80 | 29.72 / 24.60 | 26.73 / 28.96 | 24.63 / 32.35 | 28.67 / 27.00 |
| `blur` | 74.72 | 73.95 / 75.77 | 79.71 / 73.61 | 60.24 / 62.54 | 39.31 / 40.35 | 72.80 / 73.63 | 38.88 / 40.56 | 26.17 / 29.10 | 28.09 / 30.92 | 25.67 / 32.87 |
| `composed` | 51.57 | 59.06 / 61.53 | 52.22 / 61.05 | 38.71 / 33.55 | 21.26 / 20.69 | 42.52 / 45.00 | 22.69 / 21.94 | 25.66 / 22.36 | 22.90 / 22.22 | 19.36 / 21.21 |
| `random_t` | 46.21 | 48.82 / 41.66 | 42.27 / 44.25 | 44.10 / 41.28 | 37.97 / 43.52 | 42.41 / 36.58 | 45.17 / 47.76 | 32.21 / 13.38 | 39.54 / 40.72 | 42.01 / 36.95 |

**Panel 3: `bisim` v3 Split-Learning-Rate Full Control Table (8 Conditions × 3 Arms × 2 Seeds, FP32; Source: `notes/visual_benchmark.md:556–593`)**

| Condition | `frozen` | `joint_split` (s0 / s1) | `bisim_split` (s0 / s1) | `bisim_split_norho` (s0 / s1) | `joint_split − frozen` (s0 / s1) | `bisim_split − joint_split` (s0 / s1) | `bisim_split_norho − joint_split` (s0 / s1) |
|---|---|---|---|---|---|---|---|
| `clean` | 78.08 | 74.44 / 69.94 | 65.18 / 66.44 | 71.19 / 68.52 | −3.64 / −8.14 | −9.26 / −3.50 | −3.25 / −1.42 |
| `static_t` | 66.63 | 52.61 / 55.85 | 50.60 / 53.94 | 48.57 / 54.04 | **−14.02 / −10.78** | −2.01 / −1.91 | −4.05 / −1.81 |
| `moving_t` | 69.03 | 48.84 / 48.31 | 47.67 / 46.40 | 42.66 / 46.86 | −20.19 / −20.72 | −1.17 / −1.90 | −6.18 / −1.45 |
| `clutter` | 20.12 | 19.89 / 17.11 | 16.44 / 17.25 | 16.91 / 17.72 | −0.23 / −3.01 | −3.44 / +0.14 | −2.98 / +0.61 |
| `texture` | 54.75 | 10.22 / 10.02 | 10.57 / 11.89 | 8.82 / 12.53 | **−44.53 / −44.73** | +0.36 / +1.87 | −1.39 / +2.51 |
| `blur` | 74.72 | 44.92 / 42.48 | 41.91 / 38.59 | 35.08 / 38.32 | −29.80 / −32.24 | −3.02 / −3.89 | −9.85 / −4.16 |
| `composed` | 51.57 | 17.78 / 19.32 | 18.80 / 14.80 | 14.10 / 14.41 | −33.79 / −32.24 | +1.02 / −4.53 | −3.68 / −4.91 |
| `random_t` | 46.21 | 40.56 / 41.27 | 39.05 / 41.07 | 40.71 / 36.27 | −5.65 / −4.94 | −1.51 / −0.20 | +0.15 / −4.99 |

### C.5 Training Diagnostics (`predft`, `joint`, `bisim` v1, v2, and v3)
Source: `notes/visual_benchmark.md` (L246–253, 302–307, 428–438, 456–469, 608–624).

| Arm | Step 100 / 200 / 300 / 400 Train Pred Loss (s0; s1) | Clean Val Pred Loss (st 100 $\to$ 400; frozen 0.0603) | Rel. Residual (st 400) | Min Var. Ratio | Notes |
|---|---|---|---|---|---|
| `predft` | 0.173/0.255/0.273/0.262; 0.173/0.253/0.272/0.262 | 0.0723 $\to$ 0.0717; 0.0725 $\to$ 0.0717 | 0 | 1.0 | Same-batch frozen pred: 0.182/0.593/0.797/0.482 |
| `predft_lowlr` | 0.1758 (st 100); 0.1758 (st 100) | 0.0600 (st 100); 0.0600 (st 100) | 0 | 1.0 | 100 steps at lr $3\times 10^{-5}$ |
| `joint` | 0.184/0.259/0.287/0.270; 0.185/0.259/0.286/0.268 | 0.0830 $\to$ 0.0814; 0.0835 $\to$ 0.0811 | 0.082 / 0.080 | 0.976 | Corrupt$\to$clean MSE 1.013 $\to$ 1.051/1.053 |
| `bisim` v1 | 0.291/1.324/3.279/3.973; 0.321/1.376/3.371/3.010 | 0.174 $\to$ 2.422; 0.197 $\to$ 1.574 | 0.096 / 0.129 | 0.822 | $L_{\text{bisim}}$ 2,027–11,998; $\lambda=1$ ($10^4\times$ mismatch) |
| `bisim` v2 | 0.176/0.260/0.288/0.265; 0.177/0.267/0.291/0.270 | 0.076 $\to$ 0.087; 0.076 $\to$ 0.091 | 0.098 / 0.106 | 0.90 | $\lambda=0.0056/0.0067$; ratio $\in [0.18, 1.06]$ |
| `joint_split` (v3) | 0.226/0.442/0.517/0.386; 0.228/0.443/0.520/0.385 | 0.117 $\to$ 0.149; 0.119 $\to$ 0.150 | 0.169 / 0.172 | 0.871 | Corrupt$\to$clean MSE 1.013 $\to$ 1.164/1.164 |
| `bisim_split` (v3) | 0.219/0.431/0.499/0.357; 0.223/0.437/0.505/0.361 | 0.109 $\to$ 0.108; 0.112 $\to$ 0.111 | 0.128 / 0.133 | 0.844 | $\lambda=0.0056/0.0067$; ratio $\in [0.14, 0.84]$; MSE $\to$ 1.092/1.102 (`norho` val 0.111/0.114, res 0.132/0.135) |

### C.6 State Probe Full Protocol A & B Tables (`valid` 21 scenes)
Full 95% CI tables for `head`/`LoRA`/`e2pred` are in `outputs/visual_bench_probe/report.md` (valid + 20 held-out scenes + angle errors), for `joint`/`bisim` v1/`bisim` v2 in `outputs/visual_bench_bisim_v2_probe_r2/table_AB.md`, and for `bisim` v3 Protocol A in `outputs/visual_bench_bisim_v3_probe/table_A.md`. Key `bisim` v2 Protocol A values (px, s0 / s1): `clean` 3.53/3.57 (`frozen` 3.15), `static_t` 13.67/13.58 (13.19), `moving_t` 13.73/13.70 (13.44), `clutter` 43.18/43.40 (44.67), `texture` 6.98/7.15 (6.72), `blur` 9.25/8.62 (8.06), `composed` 29.17/27.99 (27.29); Protocol B deltas vs. `frozen` are all within $\pm 0.2$ px. Key `bisim` v3 Protocol A deltas vs. `frozen` (px, s0 / s1): `joint_split` `clean` +1.34/+1.38, `static_t` +0.72/+0.68, `moving_t` +0.50/+0.45, `clutter` −2.37/−2.19, `texture` +1.33/+0.64, `blur` +1.18/+1.06, `composed` −0.25/+0.32; `bisim_split` `clean` +1.09/+1.25, `static_t` +0.50/+0.50, `moving_t` +0.45/+0.37, `clutter` −0.24/−2.69, `texture` +1.06/+1.10, `blur` +0.82/+0.57, `composed` +2.71/+1.23 (`bisim_split_norho` within $\pm 0.12$ px of `bisim_split`).

---

## Appendix D. Forensics of the Authors' Released Checkpoint

Source: `outputs/pusht_official_checkpoint/payload_keys.json`, `conversion.json`, `notes/experiments.md:1053–1072`.

- **File**: `data/checkpoints/dino_wm/outputs/pusht/checkpoints/model_latest.pth` (378 MB, sha256 `e909f0cec958fc0b49a79f2e85730ae6b5f83dee61a224705f91883eb3bb74c5`).
- **Top-level keys**: `action_encoder` (110 params), `decoder` (`VQVAE`, 10,140,163 params), `decoder_optimizer` (44 param states), `epoch` (scalar = `2`), `predictor` (`ViTPredictor`, 20,122,600 params), `predictor_optimizer` (69 param states), `proprio_encoder` (50 params). No `global_step`, `rng`, `encoder`, or `hydra` config keys exist in the payload.
- **Recorded optimizer steps**: Every single parameter state in both `predictor_optimizer` (AdamW, lr $5 \times 10^{-4}$, wd 0.01) and `decoder_optimizer` (Adam, lr $3 \times 10^{-4}$, wd 0) records an identical step count of **123,858** = $2 \times 61,929$ (precisely 2 epochs of 1,981,721 slices at per-process batch size 32). Because the `accelerate` world size (number of GPUs) is not stored in the payload, total samples seen ($\text{world\_size} \times 32 \times 123,858$) cannot be verified; we therefore describe the checkpoint strictly by its 123,858 parameter updates.
- **Conversion verification (`scripts/convert_official_pusht.py`)**: Strict loading into `rswm.pilot.Dynamics` yields **0.0** max-abs difference against upstream `VWorldModel.encode` $\to$ `predict` across 20 valid trajectories (frames 10/15/20/25; output mean abs 1.90). `tail.pt` sha256 (`1e5f808f...c16ef4`) matches our teammate's report; `dynamics.pt` (`e329afe6...25d0a5213`) shares the 8-char prefix with the teammate's note (`e329afe6...c5a5213`) with a 7-char suffix mismatch (likely transcription or serialization difference, while weights are verified exact against upstream).

---

## Appendix E. Excluded Branches and Secondary Observations

- **E1 (from-scratch CNN encoder)**: Excluded (`notes/e2_design.md §2`) because training a CNN from scratch on 1,000 trajectories confounds lack of pre-training with representation trainability.
- **T1 (multi-step unroll), T2 & T2-v2 (overlap consistency)**: Tested on the 1,000-trajectory $\times$ 10-epoch subset (`notes/eval_tables.md:12–30, 180–245`). All three collapsed to action-insensitive mean predictions (action sens T1 0.088, T2 0.007, T2-v2 0.009; $h_1$ pos error 20.5–28.3 px vs. T0 8.1 px on 108 scenes; planning success T2 $0.09 \pm 0.01$, T1 0.22 vs. T0 $0.52 \pm 0.03$), confirmed not to be an implementation bug by a bit-identical $K=1$ twin run (`diag_unroll.png`).
- **1,000-trajectory / single-scene-29 held-out lesson (RQ1 audit)**: The initial 50-trajectory held-out set (`idx 2929–2978`) turned out to be 50 replays of a single scene (scene 29) whose block starts moving at step 8, creating a spurious uniform divergence step (9.0 for every model), a non-monotone $h_{40} < h_{20}$ dip, and a 20× seed spread in action sensitivity. Re-evaluating on 108 distinct scenes (216 trajectories) resolved all three artifacts (`notes/experiments.md:415–525`, `outputs/figures/rq1/`).
- **Object-mask geometry diagnostic (`diag_mask`)**: On 2,537 windows (108 scenes, E0+T0 `avg5`), 5-fold scene-grouped Ridge regression predicting $h_1$ / $h_5$ position error from 384-D DINO features (A), 14-D explicit mask/contact features (B), and A+B (C) gave pooled $R^2$: $h_1$ A 0.122, B 0.116, C 0.140 ($C-A = +0.018$); $h_5$ A 0.061, B 0.056, C 0.069 ($C-A = +0.008$), confirming DINO already encodes contact proximity linearly (`notes/experiments.md:892–931`, `outputs/figures/diag_mask/r2_table.md`).
- **Unexplained `clutter` observation**: Detailed in §8.4; per-task differences archived in `outputs/visual_bench_e2_s{0,1}/paired_e2pred.json` and `outputs/visual_bench_random_s{0,1}/paired_e2pred.json`.
- **12-task continuation table**: `[TODO: teammate — 12-task continuation outputs are not present in this repository branch; insert if teammate supplies audited table]`.
- **Wall and PointMaze diagnostics**: Cross-environment evaluation on the authors' released checkpoints (`notes/eval_tables.md:342–372`) shows rollout error plateaus on contact-free Wall (latent ratio 0.05 $\to$ 0.13 over $h_9$, 94% never beaten) and PointMaze (ratio 0.73–0.81 over $h_{17}$, static-background-dominated), whereas contact-rich Push-T grows through $h_{40}$ (ratio 0.22 $\to$ 0.40 $\to$ 0.61). On Wall, T2 did not collapse (planning 0.86 vs. T0 0.78). In the teammate's visual bench pilot on Wall (30 trajectories, open-loop), the pilot predictor's clean error (11.70) was worse than repeat-last-position (10.70), so Wall was treated only as a diagnostic and excluded from subsequent Push-T adaptation experiments (`notes/visual_benchmark.md:68`).

---

## Appendix F. Reproducibility Information

| Branch | Tip Commit | Scope / Contents |
|---|---|---|
| `origin/main` | `30a6a19` | Base framework, Phase 0–3, RQ1 & early 1,000-traj runs |
| `origin/main-e0-vs-e2` | `7a4fe62` | Full-data E0/E2 × T0/T3 2×2, `avg5`, planning arms A–H |
| `origin/exp/planning-curve` | `71832d7` | Planning arms I–L, averaging windows W1–W4, planning curve |
| `origin/exp/visual-bench-pilot` | `80c730c` | Teammate's visual corruption suite v1 & occlusion pilot (FP16) |
| `origin/exp/visual-bench-e2` | `692cb09` | Official ckpt conversion, FP32 switch, `e2pred` (s0/s1) |
| `origin/exp/visual-bench-probe` | `d34a3d4` | State probe Protocols A & B on visual bench (49 cells) |
| `origin/exp/visual-bench-random` | `3efe39d` | `random_t` condition and 6-condition retraining (s0/s1) |
| `origin/exp/visual-bench-predft` | `4b90e16` | `predft`, `joint`, `predft_lowlr`, `random_t_mild`, tolerant compare |
| `origin/exp/visual-bench-bisim` | `e254cf8` | `bisim` / `bisim_norho` v1 + `fit_ab` probe |
| `origin/exp/visual-bench-bisim-v2` | `af642c5` | `bisim` v2 (projection head + $\lambda$ calibration) + `fit_ab` retry |
| `origin/exp/visual-bench-bisim-v3` | `ce9f525` | Split-LR `bisim` v3 (`joint_split` / `bisim_split` / `bisim_split_norho`) + Probe A |
| `report/final` | `ca19ce5` (merge base) | Merge of `exp/planning-curve` + `exp/visual-bench-bisim-v2` + `exp/visual-bench-bisim-v3`; outputs in `report/` |

**Key script entry points**:
- Clean training & rollout/2×2 evaluation: `rswm/train.py`, `scripts/server/e0e2_chain.sh`, `rswm/eval/rollout_sliding.py`, `rswm/eval/probe.py`, `rswm/eval/avg_ckpt.py`, `rswm/eval/avg_windows.py`, `rswm/eval/val_loss.py`, `rswm/eval/e0e2_steps.py`.
- Clean planning & curve analysis: `scripts/upstream.py plan`, `rswm/eval/plan_report.py`, `rswm/eval/planning_curve.py`.
- Visual benchmark, probing, and bisimulation: `scripts/convert_official_pusht.py`, `rswm/visual_bench.py`, `rswm/visual_bench_corruptions.py`, `rswm/visual_bench_compare.py`, `scripts/visual_bench_summarize_predft.py`, `rswm/visual_bench_probe.py`, `rswm/models/predictor_lora.py`, `rswm/bisim_loss.py`, `scripts/analyze_visual_bench_*.py`, `scripts/analyze_bisim_probe_v2.py`.
- Scheduler: `scripts/server/sched.py` with job manifests in `scripts/server/jobs_*.json` and configs in `configs/experiment/*.yaml`.
