# Representations for DINO-WM: Checkpoint Sensitivity and Adaptation under Visual Corruptions

*Course Final Report — wm-long-horizon (CSCI 8945, Fall 2026)*  
*Authors: Ruqing Liu and Ke Deng, University of Georgia*  
*Revision prepared for review by Ke Deng — December 1, 2026*

**Revision provenance.** This is a proposed revision of `report/final` commit `52962790fa51d4f92f0e44f3f6d3795694adccf5`. It retains the joint authorship and reported experimental measurements. Ke Deng is identified as the reviewer/reviser of this version, not as the sole author of the experiments. No new training, evaluation, or statistical recomputation was performed for this revision. Numerical results are attributed to the repository's saved reports, rather than independently revalidated here. Repository-relative source paths below refer to that pinned commit. Historical decision rules are retained as records, not treated as proofs. The separate feedback letter explains substantive changes.

## Abstract

We investigate when adapting visual representations improves DINO-WM prediction and planning on Push-T. Under clean inputs, a single training run exhibits substantial checkpoint sensitivity: frozen-encoder teacher-forcing checkpoints range from 46% to 92% planning success on the same 50 goals. Selected arithmetic weight averages achieve 92%–94%; input-latent noise plus the last-five weight average achieves 8.9 px ten-step and 13.6 px twenty-step rollout error. A trainable encoder bypass improves the mean performance of five individual checkpoints under the noise objective, but the ranking reverses after weight averaging. Under visual corruptions, paired-clean-feature supervision improves a contextual head's final block overlap by 18.8–19.1 percentage points on texture and 11.2–12.5 points on composed corruptions across two training seeds on six shared tasks. LoRA performs better on static-T occlusion, while both adapters lose performance on moving-T. Prediction-loss and bisimulation-inspired rapid adaptation do not provide a consistent improvement in the tested configurations. Re-fitted probes retain substantial positional decoding ability, while clean-trained probes often transfer poorly; this is compatible with feature–predictor mismatch but does not establish a unique mechanism. We provide explicitly conditional toy analyses showing why predictability alone need not select task-invariant features, and why neither gradient sign nor the necessity of an external anchor follows without additional assumptions. Our evidence supports checkpoint-aware evaluation and condition-specific adaptation benefits, rather than a general claim that representation learning is unnecessary or clean supervision is required.

---

## 1. Introduction

Latent world models encode observations, predict future embeddings conditional on actions, and use those predictions to choose actions. DINO-WM (Zhou et al., 2024) freezes pretrained DINOv2 features and trains a dynamics predictor. This is a useful design choice; it is not an assumption that those features are globally optimal for every dynamics or control task. Our question is whether adapting the representation yields reliable improvements once training budget, checkpoint selection, and evaluation conditions are controlled.

We study two regimes. In clean Push-T, four full-data training runs cross a frozen encoder or a zero-initialized trainable bypass with teacher forcing or input-latent noise. In corrupted Push-T, we hold task physics fixed and compare clean-feature recovery, prediction-loss adaptation, and bisimulation-inspired regularization on a released predictor. These regimes have different training budgets, planners, tasks, and metrics; we do not pool their scores.

The study makes three empirical contributions:

1. **Checkpoint-aware comparisons.** Results can change substantially along one training trajectory and under arithmetic weight averaging. The observed ranking reversal between bypass and frozen encoders motivates reporting both individual-checkpoint and weight-averaged protocols. It does not identify a universal source of optimization noise.
2. **Condition-specific visual adaptation.** A small head improves texture and composed-condition overlap across two seeds; LoRA improves static-T more strongly. Neither dominates across corruptions. The tested short prediction-loss adaptation recipes do not yield consistent benefits.
3. **Mechanism diagnostics with explicit limits.** Probe transfer, re-fitting, and conditional mathematical examples distinguish state decodability, distribution shift, and optimization dynamics. They motivate hypotheses about feature–predictor compatibility without establishing causality or a necessary training signal.

---

## 2. Motivation

Our project originated from three research questions posed in our course proposal (`PROJECT_BRIEF.md`, `notes/e2_design.md`): (RQ1) how rollout error accumulates over horizon and across environments; (RQ2) whether rollout-aware objectives reduce error accumulation relative to one-step teacher forcing; and (RQ3) whether letting representations train under long-horizon objectives improves stability relative to a frozen DINOv2 backbone.

DINO-WM's frozen-encoder design motivates testing whether general-purpose features can be improved for long-horizon prediction; freezing alone does not assert their optimality. Earlier exploratory runs on a 1,000-trajectory Push-T subset revealed that naive multi-step unroll and overlap-consistency objectives collapse toward action-insensitive mean predictions (Appendix E), whereas input-latent noise injection remained collapse-free and was compatible with a trainable representation bypass. However, evaluating representations solely under clean Push-T observations creates a subtle confound: if pre-trained DINOv2 already preserves nearly all physical state information on clean renderings, representation learning has little room to act beyond subtle geometric reshaping.

Testing the role of representations therefore requires **two regimes**: (1) **clean Push-T** at full data scale, where we measure whether representation reshaping and noise injection improve multi-step rollout and planning beyond optimization noise; and (2) **visually corrupted Push-T**, where occlusions, background textures, blur, and decoy clutter genuinely perturb visual observations, allowing a clean, controlled comparison of *which training signals* can adapt representations or predictors to preserve control performance.

---

## 3. Problem Formulation

### 3.1 Latent World Model and Autoregressive Rollout

Let $o_t \in \mathbb{R}^{3 \times 224 \times 224}$ denote an RGB frame, $p_t \in \mathbb{R}^{4}$ the agent proprioception (position and velocity in Push-T), and $a_t \in \mathbb{R}^{10}$ the concatenated five-step action block under frameskip $s = 5$. An encoder $f_\theta$ maps $o_t$ (resized internally to $196 \times 196$) to $N = 196$ patch embeddings $z_t^{\text{vis}} = f_\theta(o_t) \in \mathbb{R}^{196 \times 384}$. Learned 1D convolutions embed $p_t$ and $a_t$ into 10-dimensional vectors tiled across patches, yielding composite tokens $z_t = [z_t^{\text{vis}}, e_p(p_t), e_a(a_t)] \in \mathbb{R}^{196 \times 404}$.

A block-causal Vision Transformer predictor $g_\phi$ (depth 6, 16 heads, MLP width 2048, 20.12M parameters) takes a history window of $H = 3$ frames $z_{t-H+1:t}$ and predicts the next visual-and-proprioceptive tokens $\hat{z}_{t+1}^{\text{vp}} = g_\phi(z_{t-H+1:t})$. During training with one-step teacher forcing (`TF`), the world-model loss is the one-step mean squared error over visual and proprioceptive channels across all $H$ causal prefix positions:
$$\mathcal{L}_{\text{pred}}(\theta, \phi) = \frac{1}{H}\sum_{i=1}^{H} \left\| g_\phi(z_{1:i}) - \operatorname{sg}(z_{i+1}^{\text{vp}}) \right\|_2^2,$$
where $\operatorname{sg}(\cdot)$ denotes stop-gradient (present trivially when $f_\theta$ is frozen and enforced explicitly when $f_\theta$ is trainable). During evaluation, given $H$ real context frames, autoregressive rollout feeds each prediction $\hat{z}_{t+k}^{\text{vp}}$ paired with the true future action $a_{t+k}$ back into $g_\phi$ for $k = 1, \dots, K$.

### 3.2 Three-Tier Evaluation Metrics

To avoid conflating latent-space geometry across different encoders—whose latent scales differ—we evaluate clean-input models on three tiers:

1. **Physical state probe (readout floor and rollout error).** A lightweight spatial-softmax state probe (`rswm/eval/probe.py`, per-patch 2-layer GELU MLP of width 128 $\to$ keypoint heatmaps + sub-patch offsets + attention-pooled block-angle head) is trained exclusively on real-frame latents to predict Push-T agent $(x, y)$, T-block $(x, y)$ in 512 px world coordinates, and block angle $(\sin\alpha, \cos\alpha)$. Error on real encoded frames defines the **probe floor** (measuring state decodability using this nonlinear probe family); error on predicted rollout latents $\hat{z}_{t+k}$ defines the **$h_k$ rollout position error**.
2. **Sliding-window rollout metrics.** On the 21-scene validation split, we evaluate 229 sliding windows (stride 10 raw steps, horizon up to $h_{20}$) and report scene-mean probe position error at $h_1, h_5, h_{10}, h_{20}$, latent MSE normalized by a copy-last-frame baseline (`latent ratio`), and action sensitivity (normalized divergence under foreign-scene actions), using the repository's baseline-relative rollout protocol. MMBench2 (Hansen and Wang, 2026) is related evaluation work; these latent/probe metrics are not claimed to reproduce its benchmark protocol.
3. **Closed-loop planning.** Using upstream `plan.py`, CEM/MPC (300 samples, top-30 elites, 30 optimization steps, `goal_H = 5`, up to 3 MPC iterations) plans over 50 validation goals. A trial succeeds when final block position error $< 20\text{ px}$ and angular error $< \pi/9$; we report cumulative success after iteration 2 with Wilson 95% confidence intervals (with the actual interval depending on the observed count; no universal fixed resolution is assumed).

### 3.3 Clean 2×2 Axes and Visual Corruption Benchmark Formalization

Under clean inputs, we factor the training problem along two controlled axes: **Encoder** $\in \{\text{Frozen (frozen DINOv2)},\; \text{Bypass (zero-init parallel bypass)}\}$ and **Objective** $\in \{\text{TF (one-step teacher forcing)},\; \text{Noise (input-latent noise injection)}\}$, forming four cells: `Frozen + TF`, `Bypass + TF`, `Frozen + Noise`, and `Bypass + Noise`.

Under visual corruptions, let $\tilde{o}_t = \mathcal{C}_c(o_t)$ denote an observation corrupted under condition $c$ while the goal image $o_g$ remains clean. Given the fixed official world model $(f_0, g_0)$, adaptation introduces lightweight trainable parameters $\psi$ into either the encoder ($f_\psi(\tilde{o}_t)$ with fixed $g_0$), the predictor ($g_\psi(f_0(\tilde{o}_t))$ with fixed $f_0$), or both jointly ($(f_{\psi_f}, g_{\psi_g})$), trained with a specified supervision signal $\mathcal{L}_{\text{sig}}$ and evaluated by closed-loop CEM control (64 samples, 5 iterations, 10 cycles) measuring **final T-block overlap (%)** across six Push-T tasks.

---

## 4. Method

### 4.1 ControlNet-Style Zero-Initialized Encoder Bypass (`Bypass`)

To let representations respond to world-model gradients without forgetting pre-trained features or altering initialization, our trainable encoder bypass (`rswm/models/e2_dino_ctrl.py`, `notes/e2_design.md`) borrows the zero-initialized parallel branch design of ControlNet (Zhang et al., 2023) and ControlVLA (Li et al., 2025): it leaves all 12 blocks of DINOv2 ViT-S/14 frozen and adds a trainable parallel bypass $g_{\text{bp}}$ initialized as a deep copy of the last three transformer blocks plus final LayerNorm, feeding a zero-initialized linear projection $W_{\text{zero}} \in \mathbb{R}^{384 \times 384}$ (5.47M trainable parameters):
$$f_{\text{bp}}(o) = z_{\text{dino}}(o) + \Delta(o), \qquad \Delta(o) = W_{\text{zero}}\!\left(g_{\text{bp}}(x_{\text{mid}}(o))\right),$$
where $x_{\text{mid}}$ is the frozen output of block 9. At step 0, $\Delta \equiv 0$, so `Bypass` is element-wise identical to `Frozen`; `W_zero` is created inside `torch.random.fork_rng` so predictor and decoder initializations match `Frozen` bit-for-bit. To discourage large representation changes alongside the stop-gradient target $\operatorname{sg}(z_{t+1})$, training adds a relative residual penalty $\rho \|\Delta\|_F^2 / \|z_{\text{dino}}\|_F^2$ with $\rho = 0.1$ and bypass learning rate $10^{-4}$ (predictor $5 \times 10^{-4}$).

### 4.2 Input-Latent Noise Perturbation (`Noise`)

Motivated by perturbation-based regularization for narrowing the train–test rollout gap in world models (arXiv:2512.09929), our input-latent noise objective (`configs/objective/t3_perturb.yaml`) keeps the one-step teacher-forced loss structure but injects zero-mean Gaussian noise into the predictor's input visual and proprioceptive latents during training:
$$\tilde{z}_t^{\text{vp}} = z_t^{\text{vp}} + \epsilon_t, \qquad \epsilon_t \sim \mathcal{N}\!\left(0,\; (0.1\,\hat{\sigma}_{\text{batch}})^2 I\right),$$
where $\hat{\sigma}_{\text{batch}}$ is the per-batch latent standard deviation. Targets remain unperturbed, and validation sets $\sigma = 0$ so clean one-step validation loss is identical in definition across `TF` and `Noise`.

### 4.3 Checkpoint Weight Averaging

Upstream DINO-WM uses constant AdamW learning rates ($5 \times 10^{-4}$, no decay), and we observe substantial variation among late checkpoints. A shared loss basin is a possible motivation for averaging, not an independently established property of these runs. Inspired by Stochastic Weight Averaging (Izmailov et al., 2018), we compute the unweighted arithmetic mean of trainable parameters over a window $\mathcal{W}$ of saved checkpoints (`rswm.eval.avg_ckpt`):
$$\bar{\phi}_{\mathcal{W}} = \frac{1}{|\mathcal{W}|} \sum_{t \in \mathcal{W}} \phi_t$$
(for `Bypass`, averaging both predictor and encoder bypass weights, followed by fitting a fresh state probe on the averaged encoder). Our primary averaged model `avg5` averages the last five checkpoints (steps 49,420–61,929); to test window sensitivity we evaluate four additional windows W1–W4 for `Frozen + TF` and W1–W2 for `Frozen + Noise`.

### 4.4 Visual Corruption Benchmark Arms: Comparing Training Signals

On our Push-T visual corruption suite (`notes/visual_benchmark.md`), we compare training signals within matched lightweight adapter architectures on top of the authors' released Push-T checkpoint (`outputs/pusht_official_checkpoint/dynamics.pt`, verified to $0.0$ max-abs one-step difference against upstream `VWorldModel`):

- **Clean-target supervised adapters (12,288 params each):**
  - `head`: a contextual residual head operating on frozen DINO patch tokens combining local, fixed $3 \times 3$ neighborhood, and global patch features through a rank-8 bottleneck (residual weight 0.1).
  - `LoRA` (`DualDinoLoRA`): rank-4 LoRA (Hu et al., 2022) on the Q and V projections of the final two DINOv2 blocks blended at weight 0.1 with the frozen branch.
  Both train for 400 AdamW steps (batch 8, lr $3 \times 10^{-4}$) to minimize feature MSE against the frozen DINO encoding of the *paired clean frame*.
- **Prediction-loss encoder adaptation (`e2pred`, 12,288 params):** Uses the exact `DualDinoLoRA` architecture, initialization, and batch index stream as `LoRA`, replacing clean-frame MSE with the frozen official predictor's one-step prediction loss on corrupted 4-frame sequences (frameskip 5) plus relative residual penalty $\rho = 0.1$—requiring **no clean frames**.
- **Predictor-side (`predft`, `predft_lowlr`, 79,048 params) and joint (`joint`, 91,336 params) adaptation:** `predft` freezes the encoder and applies rank-4 Q/V LoRA (`rswm/models/predictor_lora.py`, 68,544 params, zero-initialized $B$) plus trainable LayerNorm affine parameters (10,504 params) across all 6 ViT predictor blocks, minimizing one-step prediction loss on corrupted windows (400 steps at lr $3 \times 10^{-4}$; diagnostic `predft_lowlr` uses 100 steps at lr $3 \times 10^{-5}$). `joint` trains the `predft` predictor LoRA and `e2pred` encoder LoRA simultaneously.
- **Discounted bisimulation anchor (`bisim` / `bisim_norho`, v1, v2, and v3):** Adds the JEPA-Bisim metric loss (Toso et al., 2026; extending deep bisimulation metrics of DBC, Zhang et al., 2021) and VICReg-style variance–covariance regularization (Bardes et al., 2022) to the `joint` architecture (`rswm/bisim_loss.py`), pairing each batch of 8 windows with 192 detached windows from a 1,000-entry memory bank via random permutation and independent actions:
  $$\mathcal{L}_{\text{bisim}} = \mathbb{E}\!\left[\left(d(h(z_t), h(z'_t)) - \gamma\, d_T(h(T(z_t, a_t)), h(T(z'_t, a'_t)))\right)^2\right], \qquad \gamma = 0.99,$$
  where $T$ is the adapted predictor, $d$ uses smooth-$L_1$, and $d_T$ uses a square root of time-averaged squared Euclidean distance, with feature dimensions summed. The active current-batch prediction path carries gradients; replay-memory partner computations are detached. Thus the two distance functions and gradient paths are not identical. Version **v1** computed $d$ directly in the raw $196 \times 384$ space with $\lambda = 1$ (91,336 params), exposing a $10^4\times$ loss-scale mismatch. Version **v2** adds an orthogonal-init projection head $h = \text{LayerNorm}(\text{Linear}(384, 64))$ (24,768 params, discarded at inference/probing; 116,104 total trainable params), computes per-token distances averaged over batch, time, and 196 patches, and calibrates $\lambda$ on step 0 via a single no-grad forward pass so $\lambda \mathcal{L}_{\text{bisim}} / \mathcal{L}_{\text{pred}} \approx 1$. Version **v3** keeps v2's structure, loss, and $\lambda$ calibration identical while splitting AdamW into two learning-rate groups—predictor LoRA + LayerNorm (79,048 params) at $3 \times 10^{-5}$ and encoder LoRA + projection head at $3 \times 10^{-4}$—across three arms (`joint_split`, `bisim_split`, `bisim_split_norho`).

### 4.5 Conditional Analysis: What Prediction Loss Does and Does Not Imply

The examples below are analytical counterexamples and sufficient conditions, not measured properties of DINO or new general theorems about world-model training. We distinguish the value of a loss from the **semi-gradient** used when the target is stop-gradient. For one observation pair, write
$$r=g_\phi(f_\theta(o_t),a_t)-f_\theta(o_{t+1}).$$
Holding $\phi$ fixed during an encoder update, the implemented prediction-loss gradient is
$$G_\theta=2J_{f,\theta}(o_t)^\top J_{g,z}^\top r.$$
There is no target-Jacobian term. A coordinate contributes no direct loss gradient if its residual is zero, but the total encoder gradient can still be nonzero through shared parameters and other coordinates. A large residual does not alone determine the gradient's size or direction.

#### 4.5.1 Perfectly predicted nuisance coordinates need not be suppressed

Assume a separable representation $f_\alpha(o_t)=(s_t,\alpha n)$, where $n$ is episode-static, $\alpha$ changes only nuisance coordinates, the loss is a sum across coordinates, and the predictor copies $\alpha n$ exactly without coupling it into the state prediction. The nuisance prediction loss is then zero for every $\alpha$, and its semi-gradient with respect to $\alpha$ is zero. Prediction loss therefore **does not distinguish nuisance-retaining from nuisance-suppressing representations in this idealized family**. This is a non-identifiability example, not proof that a real encoder cannot adapt.

The identity-predictor assumption is essential. For a scalar nuisance predictor $g_b(x)=bx$,
$$\ell(\alpha)=(b\alpha n-\operatorname{sg}(\alpha n))^2,
\qquad G_\alpha=2b(b-1)\alpha n^2.$$
For $\alpha>0$ and $0<b<1$, gradient descent increases $\alpha$; for $b>1$ it decreases $\alpha$; for $b=1$ it is zero. Static nuisance alone fixes none of these cases. Even at a currently exact nuisance prediction, shared encoder parameters can change its coordinates when optimizing other residuals.

A fixed image corruption is also not a fixed separable latent coordinate: occlusion and clutter interact with moving foreground objects, blur transforms state-dependent pixels, and attention can couple background texture to object tokens. We have not verified a decomposition of DINO features satisfying the toy assumptions. An unseen sinusoidal distractor similarly provides no bound on gradient magnitude merely because its motion law is unfamiliar.

#### 4.5.2 Unpredictability does not guarantee a denoising semi-gradient

Let $m_{t+1}$ be independent zero-mean noise with variance $\sigma^2$, encode it as $\alpha m_{t+1}$, and let its predictor output be identically zero, independent of its input. The numerical expected loss is $\alpha^2\sigma^2$, but the target-only dependence on $\alpha$ is detached. The implemented encoder semi-gradient is therefore **zero**, not $2\alpha\sigma^2$. A positive noise variance cannot by itself justify a nuisance-suppression gradient under the actual computational graph. A random-walk occluder is not wholly unpredictable either: its location has predictable persistence and stochastic innovations.

When encoder and predictor can both change, scaled or collapsed solutions may exist, but existence does not specify which directions optimization follows. A frozen predictor, a residual branch anchored to DINO, and proprioceptive channels further restrict these possibilities. We therefore do not claim that compressing task state is the sole descent direction or that constant visual features necessarily make the complete implemented loss zero.

#### 4.5.3 A limited bisimulation contraction example

For an isolated nuisance distance $d_n$, assume the same differentiable distance before and after an identity transition, the same parameter dependence on both sides, and no target detachment. Then
$$\ell_{\mathrm{toy}}=(d_n-\gamma d_n)^2=(1-\gamma)^2d_n^2,
\qquad \frac{\partial\ell_{\mathrm{toy}}}{\partial d_n}=2(1-\gamma)^2d_n.$$
For $0\le\gamma<1$ and $d_n>0$, this scalar loss favors contraction. If the future-distance branch is instead detached, the local derivative with respect to the current distance at equality is $2(1-\gamma)d_n$. These are different computational graphs. Neither coefficient alone determines encoder-parameter gradients.

Our actual implementation uses different distances (smooth-$L_1$ and a Euclidean construction), a learned projection with LayerNorm, time/patch reductions, predicted next features, detached replay partners, and VC regularization. Accordingly, the displayed contraction identity cannot be substituted directly into its gradient. Matching scalar loss magnitudes at initialization also does not match their gradient norms. VC terms discourage degenerate covariance but do not certify preservation of task state or selective removal of nuisance information. Actions sampled independently for the two members of a pair require an on-policy interpretation; they do not establish action-wise equivalence for all planning actions.

#### 4.5.4 Implications for the experiments

Prediction accuracy alone need not identify a useful invariant representation. Paired clean features provide a direct reference to an existing predictor's input space; this explains the design of our recovery experiment, not a theorem that such a reference is necessary or sufficient for good planning. The current results leave several possibilities open: imperfect dynamics, changes in useful feature scale, feature–predictor mismatch, goal-metric mismatch, and search sensitivity. Distinguishing them requires interventions or gradient measurements, rather than assigning a universal sign to named corruption types.

---

## 5. Data

- **Push-T clean dataset (`pusht_noise`).** The training split contains **18,685 trajectories** structured as exactly 185 distinct initial scenes $\times$ 101 noisy replays (lengths 49–246 raw steps, mean 125; `notes/experiments.md:527`, `notes/dino_wm_walkthrough.md:11`). Slicing with `num_hist = 3`, `num_pred = 1`, and `frameskip = 5` produces **1,981,721** four-frame windows; at batch size 32 (`drop_last = False`, final batch of 25 slices retained), one full epoch is **61,929 optimizer steps**.
- **Scene-disjoint validation split (`pusht_noise/val`).** The 21 validation trajectories (raw lengths 76–167) have 21 distinct initial states separated from every training scene by at least 54 px combined agent-plus-block distance (`notes/experiments.md:530–534`). Sliding starts every 10 raw steps yield **229 windows**: all 21 scenes cover steps $h_1$–$h_{13}$, 19 cover $h_{15}$, and 14 scenes (42 windows) reach $h_{20}$.
- **The authors' released checkpoint.** Inspecting `data/checkpoints/dino_wm/outputs/pusht/checkpoints/model_latest.pth` (`outputs/pusht_official_checkpoint/payload_keys.json`; Appendix D) shows `epoch = 2` and an exact Adam step count of **123,858 parameter updates** across all 69 predictor and 44 decoder parameter states—precisely $2 \times 61,929$ updates, or twice our one-epoch update budget (total samples seen cannot be determined because distributed process count is absent from the payload).[^authors_epochs]
- **Visual corruption benchmark (Push-T).** Six newly seeded physically reachable Push-T tasks (IDs `14800002`, `05`, `08`, `13`, `26`, `53`; two per translation, rotation, and combined stratum, `task_seed = 14800000`) are evaluated under seven original conditions—`clean`, `static_t` (opaque T occluder covering 20%/40% initial foreground), `moving_t` (sinusoidal image-plane path, unseen in training), `clutter` (2/5 similar T decoys behind foreground), `texture` (periodic colored background), `blur` (Gaussian radius 1.2/2.8 px), and `composed` (texture + static T + blur, unseen combination)—plus two dynamic extensions: `random_t` (Gaussian random-walk T occluder, 5-step displacement std 20.1–28.2 px across the 6 tasks) and `random_t_mild` ($\sigma$ halved to 4.49–6.32 px/env-step). Adapters train on 200 Push-T training trajectories $\times$ 2 anchor frames (balanced mild/strong severity) and validate on 20 separate trajectories; evaluation uses strong severity with clean goal images (`notes/visual_benchmark.md`).

[^authors_epochs]: Zhou et al. (2024) report training Push-T for 100 epochs in the paper; we cite "100 epochs" only as the published schedule and refer throughout to the publicly distributed weights strictly as *the authors' released checkpoint* (123,858 recorded updates).

---

## 6. Experiment Design

### 6.1 Pre-Registration and Statistical Protocol

The source repository records decision rules for the major evaluation stages in `notes/hypotheses.md` and `notes/experiments.md`, described there as written before each corresponding job. Appendix B preserves those rules and outcomes. This revision does not independently certify their timestamps. Rules fixed for a later stage do not make the whole adaptive research program independent of previously observed outcomes; many visual experiments reuse the same six tasks.

For the clean 2×2, all four cells share an identical slice permutation (`data_seed = 1234`, sha1 `5448f5df757f7fba`), identical predictor/decoder initial weights, constant learning rates (predictor/action/proprio $5 \times 10^{-4}$, decoder $3 \times 10^{-4}$, encoder bypass $10^{-4}$), and a 12-checkpoint evaluation grid (steps 10,973; 21,947; 32,920; then every 3,300 steps from 36,220 to 59,320; plus 61,929). The pre-registered primary metric is the mean valid $h_{10}$ probe position error over the last five checkpoints (49,420–61,929), with 95% confidence intervals computed via **two-level bootstrap** (resampling 21 scenes $\times$ 5 checkpoints simultaneously for 10,000 draws). Single-model and `avg5` evaluations use scene-level bootstrap (10,000 draws). These intervals are retained as originally computed. The five checkpoints are temporally dependent samples from one training run, not independent training seeds; resampling them does not estimate uncertainty across new training runs. No reanalysis is performed in this revision. State probes use $n^* = 1,600$ training trajectories (165 scenes, 20 scenes held out, 60 epochs, selected by a learning-curve check; `notes/experiments.md:610–642`): one shared probe (`probes/pusht_e0_n1600`) for `Frozen` and one freshly fitted probe per checkpoint for `Bypass`.

### 6.2 Planning Arms and Weight-Averaging Windows

Table 1 defines the planning arms, evaluated on the same 50 goals according to saved `plan_targets.pkl` hashes (`seed = 99`, `max_iter = 3`, FP32). Table 2 independently lists averaging windows; a row in one table is not paired with a row in the other.

| Arm | Model and checkpoint | Role |
|---|---|---|
| A | Frozen + TF, avg5 | Averaged baseline |
| B | Frozen + Noise, avg5 | Noise plus averaging |
| C | Bypass + Noise, step61929 | Single-checkpoint bypass candidate |
| D | Authors' released checkpoint | Public reference |
| E / F | Frozen + TF / Frozen + Noise, step61929 | Final unaveraged models |
| G / H | Frozen + TF step52720 / Frozen + Noise step59320 | Checkpoint-sensitivity comparison |
| I / J / K | Frozen + TF step49420 / step56020 / step59320 | Additional checkpoint evaluations |
| L | Frozen + TF, avgW1 | Early-window average |

| Window | Checkpoints averaged | Cells evaluated for rollout |
|---|---|---|
| avg5 | 49420, 52720, 56020, 59320, 61929 | All four clean cells |
| W1 | 36220, 39520, 42820, 46120, 49420 | Frozen + TF; Frozen + Noise |
| W2 | 56020, 59320, 61929 | Frozen + TF; Frozen + Noise |
| W3 | Nine checkpoints from 36220 through 61929 | Frozen + TF |
| W4 | 39520, 46120, 52720, 59320 | Frozen + TF |

Only the planning arms above have reported planning scores. Rollout improvements across six additional windows do not imply that all six were tested in planning.

### 6.3 Visual Benchmark Arms, Precision, and Compute

Table 3 summarizes the visual adaptation arms. The original FP16 single-seed pilot is a separate historical result. All follow-up visual runs in Table 3 enforce **FP32 planning** (`RSWM_PLAN_FP32=1`, disabling FP16 autocast in `rswm/pusht_control.plan`), use two training seeds (0 and 1, reported separately) on identical task/layout seeds (`14800000`) and batch streams (`batch_seed = 8361`), and verify reference-arm compatibility via tolerant task comparison (`rswm/visual_bench_compare.py`: exact equality on all task-definition fields, `atol = 1e-6` on derived initial-coverage floats).

| Arm | Trainable Module(s) | Trainable Params | Supervision Signal | Steps | Learning Rate | Seeds |
|---|---|---|---|---|---|---|
| `frozen` | None (official DINOv2 + ViT) | 0 | — | — | — | — |
| `head` | Contextual residual head (rank 8) | 12,288 | Clean-frame DINO MSE | 400 (1,600 mild) | $3\times 10^{-4}$ | 0, 1 |
| `LoRA` | DualDinoLoRA (last 2 blocks, rank 4, blend 0.1) | 12,288 | Clean-frame DINO MSE | 400 (1,600 mild) | $3\times 10^{-4}$ | 0, 1 |
| `e2pred` | DualDinoLoRA (identical to `LoRA`) | 12,288 | Frozen-pred 1-step MSE + $\rho=0.1$ | 400 (1,600 mild) | $3\times 10^{-4}$ | 0, 1 |
| `predft` | Predictor Q/V rank-4 LoRA + all LN | 79,048 | 1-step MSE on frozen features | 400 (1,600 mild) | $3\times 10^{-4}$ | 0, 1 |
| `predft_lowlr` | Same as `predft` | 79,048 | 1-step MSE on frozen features | 100 | $3\times 10^{-5}$ | 0, 1 |
| `joint` | `predft` + `e2pred` | 91,336 | 1-step MSE (detached tgt) + $\rho=0.1$ | 400 | $3\times 10^{-4}$ | 0, 1 |
| `bisim` / `bisim_norho` v1 | Same as `joint` (raw $196\times 384$ $L_{\text{bisim}}$) | 91,336 | Pred + $1.0\cdot(L_{\text{bisim}}+\text{VC})$ [+ $\rho$] | 400 | $3\times 10^{-4}$ | 0, 1 |
| `bisim` / `bisim_norho` v2 | `joint` + `Linear(384,64)+LN` proj. | 116,104 | Pred + $\lambda L_{\text{bisim}}+\text{VC}$ [+ $\rho$] | 400 | $3\times 10^{-4}$ | 0, 1 |
| `bisim_v3` | `joint_split` / `bisim_split` (+ `_norho`) | 91,336 / 116,104 | Same as v2, split AdamW groups | 400 | pred $3\times 10^{-5}$, enc/proj $3\times 10^{-4}$ | 0, 1 |

**Compute summary.** All experiments were run on 2–4 NVIDIA RTX A6000 (48 GB) GPUs. Each full-epoch clean training run took ~21–23.5 GPU-hours (~90 GPU-hours for the 2×2), each 50-goal closed-loop planning arm took ~6–7 GPU-hours (~87 GPU-hours across all 12 arms), and visual benchmark runs took 2–33 min per adapter training, ~35–40 s per FP32 control evaluation, and ~11–12 min per state-probe condition (Appendix A.2).

---

## 7. Results

### 7.1 Does the frozen representation lack physical state information?

| Model (valid, 21 scenes) | Probe Floor (px) | $h_1$ (px) | $h_{10}$ (px) | $h_{20}$ (14 scenes, px) | Contact Growth (px/step) | Non-Contact Growth (px/step) |
|---|---|---|---|---|---|---|
| `Frozen + TF` (`step61929`) | 3.02 | 3.4 [3.1, 3.7] | 19.0 [15.5, 23.7] | 50.6 [35.2, 69.7] | 1.77 | 0.70 |
| `Bypass + TF` (`step61929`) | 2.59 (2.50–2.70) | 4.2 [3.8, 4.6] | 25.5 [21.3, 30.4] | 64.7 [45.9, 85.5] | 2.47 | 1.53 |
| Authors' released ckpt | 3.02 | 3.3 [3.0, 3.6] | 14.6 [11.7, 18.2] | 28.0 [18.4, 40.7] | 0.96 | 0.56 |

On real validation frames, frozen DINOv2 has a position-probe error of 3.02 px, while the bypass has 2.50–2.70 px. These are low errors for the measured positions, not proof of complete state information or a sufficient statistic for control. Frozen + TF rollout error reaches 19.0 px at $h_{10}$ and 50.6 px at $h_{20}$; contact-associated growth is 1.77 versus 0.70 px/step outside contact. The mask-feature regression adds 0.018 and 0.008 to out-of-fold $R^2$ at $h_1$ and $h_5$ (Appendix E). That test concerns prediction of error from features, not direct reconstruction of contact geometry. Together these observations motivate testing dynamics and compatibility as well as representation quality; they do not rule out unmeasured representation deficiencies.

### 7.2 How large are the effects of trainable representations and noise injection in the 2×2?

| Cell / Contrast | Last-5 Mean $h_{10}$ (px) | Last-5 Mean $h_{20}$ (px) | `avg5` $h_{10}$ (px) | `avg5` $h_{20}$ (px) |
|---|---|---|---|---|
| `Frozen + TF` | 26.5 [19.9, 34.3] | 59.8 [44.2, 76.9] | 12.9 [9.7, 16.8] | 26.7 [17.5, 38.6] |
| `Bypass + TF` | 26.0 [19.5, 33.1] | 60.0 [43.6, 76.3] | 45.5 [36.8, 54.5]\* | 78.8 [62.5, 94.9]\* |
| `Frozen + Noise` | 24.8 [18.4, 31.6] | 52.1 [39.8, 65.9] | **8.9** [7.1, 11.0] | **13.6** [10.4, 16.8] |
| `Bypass + Noise` | **18.8** [14.7, 23.2] | **42.4** [30.2, 56.7] | 10.5 [8.6, 12.5] | 24.4 [16.5, 33.3] |
| Authors' released ckpt | 14.6 [11.7, 18.2] | 28.0 [18.4, 40.7] | — | — |
| (a) `Noise` − `TF` \| `Frozen` | −1.7 [−7.3, +3.6] | −7.6 [−23.0, +4.6] | **−4.0** [−7.5, −1.5] | **−13.1** [−24.1, −4.4] |
| (b) `Noise` − `TF` \| `Bypass` | **−7.2** [−13.7, −0.9] | −17.5 [−35.8, +0.6] | —\* | —\* |
| (c) `Bypass` − `Frozen` \| `Noise` | **−6.0** [−9.6, −2.2] | **−9.7** [−17.2, −1.6] | **+1.6** [+0.2, +3.1] | **+10.8** [+3.3, +18.5] |
| (d) Interaction | **−5.5** [−9.9, −0.6] | −9.9 [−25.4, +5.2] | —\* | —\* |

*\*`Bypass + TF` `avg5` fails (averaged encoder residual 0.52; excluding the step-61,929 spike yields `avg4` residual 0.12 yet still $h_{10} = 39.6$ px), so contrasts (b) and (d) are not interpreted under `avg5`.*

On the recorded primary last-five-checkpoint mean, Bypass + Noise has the lowest error. Its $h_{10}$ difference from Frozen + Noise is −6.0 px [−9.6, −2.2], with interaction −5.5 px [−9.9, −0.6] under the original bootstrap. Under weight averaging, Frozen + Noise instead has the lowest listed error: 8.9 px at $h_{10}$ and 13.6 px at $h_{20}$, versus 10.5 and 24.4 px for Bypass + Noise. We retain both outcomes. Averaging metrics across five models and evaluating a single model made by averaging their weights are different estimands and interventions; their ranking reversal is not a measured variance decomposition. With one training seed per clean cell, these intervals do not establish replication across training randomness.

### 7.3 How volatile are individual checkpoints, and does weight averaging resolve it?

| `Frozen + TF` Checkpoint / Window | Arm | $h_{10}$ Error (px) | $h_{20}$ Error (px) | Planning Success (50 goals, Wilson 95% CI) |
|---|---|---|---|---|
| `step49420` | I | 28.7 [25.1, 33.1] | 65.5 [53.2, 79.1] | 0.66 [0.52, 0.78] (33/50) |
| `step52720` | G | 38.7 [33.4, 44.3] | 83.6 [70.1, 99.0] | **0.46** [0.33, 0.60] (23/50) |
| `step56020` | J | 19.8 [16.1, 23.9] | 41.8 [33.0, 52.9] | **0.92** [0.81, 0.97] (46/50) |
| `step59320` | K | 26.4 [22.7, 30.4] | 57.4 [45.3, 71.6] | 0.88 [0.76, 0.94] (44/50) |
| `step61929` | E | 19.0 [15.5, 23.7] | 50.6 [35.2, 69.7] | **0.90** [0.79, 0.96] (45/50) |
| `avg5` (49,420–61,929) | A | **12.9** [9.7, 16.8] | 26.7 [17.5, 38.6] | **0.92** [0.81, 0.97] (46/50) |
| `avgW1` (36,220–49,420) | L | 13.1 [10.3, 16.4] | 23.3 [17.4, 29.9] | **0.94** [0.84, 0.98] (47/50) |
| *Refs*: `Frozen + Noise` `avg5` / `step61929` / `step59320` | B / F / H | 8.9 / 17.5 / 21.8 | 13.6 / 40.7 / 43.4 | **0.94** [0.84, 0.98] / 0.78 [0.65, 0.87] / 0.92 [0.81, 0.97] |
| *Refs*: `Bypass + Noise` `step61929` / Authors' released ckpt | C / D | 14.4 / 14.6 | 29.8 / 28.0 | 0.92 [0.81, 0.97] / **0.92** [0.81, 0.97] |

*(`Bypass + Noise` `step61929` $h_{20} = 29.8$ [21.1, 39.8] px from `outputs/figures/e0e2_t3/step61929/e0e2_tables.md`; 42.4 px in §7.2 is the last-5 mean.)*

Within Frozen + TF, planning success varies from 0.46 at step52720 to 0.92 at the adjacent step56020; the final checkpoint scores 0.90. The paired difference between step52720 and step56020 is −0.46 [−0.60, −0.32] under the saved goal bootstrap. All six additional averaging-window rollout checks beat their individual members' best $h_{10}$ error by 3.4–10.5 px. The evaluated planning averages avg5 and avgW1 score 0.92 and 0.94. This supports averaging as a useful intervention for these runs and windows. It does not demonstrate arbitrary-window independence, prove that optimization noise is the unique cause, or establish general performance equivalence to the released checkpoint. The bypass TF averaging failure in §7.2 is an important counterexample to a universal averaging claim.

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

Under the five-condition training mix, head improves texture overlap by 19.14/18.76 percentage points and composed overlap by 12.51/11.16 points across seeds 0/1. LoRA instead gives the larger static-T improvement: 15.59/11.83 points, versus head's 3.31/9.59. Both adapters underperform frozen on moving-T and clutter in this mix. Changing the training mix changes results (§7.8), so neither architecture should be called uniformly robust or uniformly unstable. These are two trained models evaluated on the same six tasks, not replication on two independent task sets. Both supervised methods use paired clean frames, an additional training signal unavailable to prediction-only arms.

### 7.5 Can the world model's own prediction loss replace clean supervision (`e2pred`)?

Replacing paired clean-frame MSE with prediction loss plus a relative-residual penalty in the same LoRA architecture gives lower overlap than frozen in five of the six static-T/texture/composed seed-condition cells. Static-T seed0 is an exception (+5.02 points); clutter also improves numerically (§8.4). Clean overlap falls by 5.92/6.75 points. The saved corrupt-to-clean feature MSE increases from 1.129 to 1.269/1.273, whereas head reaches 0.692/0.707. These results establish a limitation of the tested objective-and-regularization recipe, not prediction loss in every parameterization. The comparison changes both clean supervision and regularization, so it is not a completely isolated loss-only intervention. The stronger clean degradation in the 1600-step mild experiment changes the corruption setup as well as the budget and is not an isolated dose-response test.

### 7.6 Do visual corruptions destroy state information, or shift the feature distribution?

| Protocol (valid 21 scenes, px) | `clean` | `static_t` | `moving_t` | `clutter` | `texture` | `blur` | `composed` |
|---|---|---|---|---|---|---|---|
| **Protocol B** (`frozen`, re-fitted) | **3.04** | 6.21 | 6.03 | 4.55 | 3.31 | 2.95 | **7.03** |
| **Protocol A** (`frozen`, clean probe) | **3.15** | **13.19** | **13.44** | **44.67** | 6.72 | 8.06 | **27.29** |
| Protocol A $\Delta\%$ (`head` s0 / s1) | +9.0 / +11.5 | −1.6 / −0.5 | −1.3 / −0.2 | −24.0 / −17.1 | −1.4 / +1.4 | −6.4 / −6.0 | −19.3 / −19.1 |
| Protocol A $\Delta\%$ (`e2pred` s0 / s1) | **+68.4 / +64.9** | +8.3 / +7.0 | +7.2 / +6.6 | −7.3 / −6.4 | **+31.3 / +27.2** | +10.4 / +8.8 | −0.7 / +1.1 |

Protocol B re-fits a nonlinear probe for each representation/condition; Protocol A transfers the clean-trained probe unchanged. Frozen Protocol B errors range from 2.95 to 7.03 px, showing that the measured positions remain substantially decodable. Protocol A errors reach 13.19 px on static-T, 27.29 on composed, and 44.67 on clutter. This gap is consistent with readout distribution shift, but does not establish preservation of all planning-relevant information, a coordinate-level information decomposition, or the actual predictor's compatibility.

Across 49 aggregated arm-condition-seed points, the saved Spearman correlations with planning are −0.758 for A and −0.399 for B. Their originally reported point-bootstrap intervals are [−0.882, −0.560] and [−0.618, −0.115]. These cells share tasks, conditions, and models, and the point bootstrap does not account for that dependence. Corruption severity can drive between-condition association. We retain these as exploratory descriptive statistics, not independent-sample evidence or a causal comparison of two mechanisms. A future analysis should preserve pairing and group dependence, and report within-condition changes.

Importantly, head's large texture planning gain accompanies little Protocol A change (−1.4%/+1.4%). Neither head nor LoRA meets the recorded 30% probe-error reduction threshold. Thus the measured probe alignment does not itself explain the principal control gain. Effects in predictor-sensitive directions are a plausible hypothesis, not an observed mechanism.

### 7.7 Which Mechanistic Predictions Remain Testable?

| Candidate explanation | What existing results show | What would discriminate it |
|---|---|---|
| Perfectly predicted nuisance features need not be removed | A conditional example in §4.5, not a measured DINO decomposition | Matched observations and nuisance-direction residual/Jacobian measurements |
| Representation drift harms a fixed predictor | e2pred often changes features and worsens control | Controlled perturbations, matched prediction and goal-scoring diagnostics |
| Stochastic distractors promote invariance | Original random-occluder prediction was not supported | Measure the implemented semi-gradient, distinguishing innovations from persistent position |
| Bisimulation regularization promotes useful contraction | Current rapid-adaptation recipes do not show consistent control gains | Stable base, matched objectives, gradient-scale and task-information checks |

The random-occluder experiment remains useful as a falsified empirical conjecture. Its failure does not verify a competing state-compression mechanism. No directional gradient measurements in the reported suite establish the proposed decomposition.

### 7.8 Does prediction loss succeed on unpredictable distractors (`random_t` and `random_t_mild`)?

| Experiment & Condition (FP32, 6 tasks) | `frozen` | `head` (s0 / s1) | `LoRA` (s0 / s1) | `e2pred` (s0 / s1) | `e2pred − frozen` (s0 / s1) |
|---|---|---|---|---|---|
| `visual_bench_random` (400 steps): `random_t` | 46.21 | 48.82 / 41.66 | 42.27 / 44.25 | 44.10 / 41.28 | −2.11 / −4.92 |
| `visual_bench_random_mild` (1,600 steps): `clean` | 78.08 | 81.67 / 80.53 | 79.24 / 77.91 | 48.82 / 59.82 | **−29.26 / −18.27** |
| `visual_bench_random_mild` (1,600 steps): `random_t_mild` | 56.76 | **62.19 / 66.10** | 59.61 / 55.91 | **51.51 / 47.17** | **−5.25 / −9.59** |

At 400 updates on random-T, head changes overlap by +2.61/−4.55 points and e2pred by −2.11/−4.92. In the jointly modified mild-noise, 1600-update experiment, head improves by +5.43/+9.34 while e2pred declines by −5.25/−9.59 and also harms clean control. The recorded prediction that e2pred would retain performance is therefore unsupported under these settings. Because severity and training duration change together, this is not a clean dose-response experiment. It neither proves the existence of a denoising gradient nor identifies an opposing gradient that overwhelmed it. Predictor-side adaptation provides a separate intervention, examined next.

### 7.9 Can predictor-side or joint adaptation restore distribution matching (`predft`, `predft_lowlr`, `joint`)?

| Condition (FP32, 6 tasks, s0 / s1) | `predft − frozen` (lr $3\times 10^{-4}$, 400 st) | `predft_lowlr − frozen` (lr $3\times 10^{-5}$, 100 st) | `joint − predft` (lr $3\times 10^{-4}$, 400 st) |
|---|---|---|---|
| `clean` | −2.25 / −3.37 | +4.40 / +5.82 | +0.91 / −3.38 |
| `static_t` | **−11.85 / −16.36** | +1.72 / +2.93 | −1.45 / −0.64 |
| `texture` | **−25.25 / −32.93** | +1.80 / +1.05 | +0.22 / +2.78 |
| `blur` | **−35.41 / −34.37** | −1.92 / −1.09 | −0.44 / +0.21 |
| `composed` | **−30.30 / −30.88** | **−9.04 / −6.57** | +1.43 / +1.26 |
| `moving_t` | **−25.46 / −24.92** | **−12.66 / −14.60** | +8.34 / +2.62 |

Predictor Q/V LoRA plus LayerNorm at lr $3\times10^{-4}$ for 400 updates lowers corrupted-batch prediction loss from 0.4818 to 0.2617 but raises clean validation loss from 0.0603 to 0.0717 and degrades the principal control conditions. Lowering the rate and duration together to $3\times10^{-5}$ and 100 updates gives small positive static-T/texture differences, while composed and moving-T remain worse in both seeds. Joint encoder/predictor adaptation differs from predft by less than five points on the three recorded target conditions. These results show that training-loss reduction alone does not ensure improved control in this recipe. They neither establish a unique basin/mismatch cause nor rule out other predictor parameterizations, budgets, or matched regularization choices. Similar endpoint scores do not verify the zero-gradient argument rejected in §4.5.

### 7.10 Can a discounted bisimulation anchor replace clean supervision (`bisim` v1, v2, and v3)?

| Condition / Metric (s0 / s1) | `frozen` | `joint` | `bisim` v1 | `bisim` v2 | `bisim_norho` v2 | `joint_split` (v3) | `bisim_split` (v3) | `bisim_split_norho` (v3) |
|---|---|---|---|---|---|---|---|---|
| `clean` overlap (%) | 78.08 | 76.74 / 71.33 | 25.09 / 13.61 | 73.13 / 76.11 | 72.78 / 79.50 | 74.44 / 69.94 | 65.18 / 66.44 | 71.19 / 68.52 |
| `static_t` overlap (%) | 66.63 | 53.34 / 49.64 | 33.10 / 11.01 | 46.28 / 52.96 | 52.15 / 54.09 | 52.61 / 55.85 | 50.60 / 53.94 | 48.57 / 54.04 |
| `texture` overlap (%) | 54.75 | 29.72 / 24.60 | 26.73 / 28.96 | 24.63 / 32.35 | 28.67 / 27.00 | 10.22 / 10.02 | 10.57 / 11.89 | 8.82 / 12.53 |
| `composed` overlap (%) | 51.57 | 22.69 / 21.94 | 25.66 / 22.36 | 22.90 / 22.22 | 19.36 / 21.21 | 17.78 / 19.32 | 18.80 / 14.80 | 14.10 / 14.41 |
| Clean val pred loss (st 400) | 0.060 | 0.081 / 0.081 | 2.422 / 1.574 | 0.087 / 0.091 | 0.087 / 0.091 | 0.149 / 0.150 | 0.108 / 0.111 | 0.111 / 0.114 |
| Probe A $\Delta$ vs. `frozen`: `static_t` / `texture` (px) | 0 / 0 | +0.57,+0.63 / +0.89,+1.11 | +0.62,+0.85 / +1.17,+1.67 | +0.48,+0.39 / +0.26,+0.42 | +0.53,+0.44 / +0.32,+0.48 | +0.72,+0.68 / +1.33,+0.64 | +0.50,+0.50 / +1.06,+1.10 | +0.54,+0.52 / +1.13,+1.11 |

The three bisimulation-inspired attempts are negative or inconclusive within this adaptation setup. V1 has a large scalar loss-scale mismatch and substantial degradation. V2 adds a projection and scalar calibration, avoiding the most severe v1 failure without demonstrating a consistent planning improvement. V3 separates learning rates, but its joint_split base still loses 14.02/10.78 points on static-T and 44.53/44.73 on texture relative to frozen. Across the three recorded target conditions, the bisim_split and bisim_split_norho differences from joint_split stay within five points. The saved Protocol A check does not meet the specified 10% reduction threshold.

The harmful base violates the project's recorded criterion for interpreting a successful adaptation test. This limits the intended mechanism claim; it does not erase the valid descriptive comparisons between arms on that base. Bisimulation lowers some validation losses and residual measures without consistent control gains. Neither insufficient time nor an inherently ineffective objective is established as the cause. The lower predictor rate, encoder motion, projection, metric choices, replay approximation, and gradient scales are not separately isolated. V3 joint_split and predft_lowlr also differ in update count (400 versus 100). Consequently, we do not attribute the difference uniquely to predictor tracking speed or declare the signal ordering settled.

---

## 8. Discussion

### 8.1 Supported Findings and Open Mechanisms

The strongest findings are checkpoint sensitivity, improvements from particular averaging configurations, and condition-specific gains from paired-clean-feature adaptation. Feature–predictor compatibility is a plausible organizing hypothesis. It is not a uniquely identified explanation for clean checkpoint variation, corrupted-image degradation, or adaptation failures. A low probe error, a lower prediction loss, and good closed-loop control are different properties.

### 8.2 Why Surrogates Must Be Checked Against Control

Frozen + TF and Frozen + Noise have similar final one-step validation losses (~0.070), yet their averaged models differ in twenty-step error. Some checkpoints reverse the ordering of rollout error and planning success. Within Frozen + TF, the recorded correlation between ten-step error and planning is −0.899 over six models, but that small, dependent collection is not a general predictive law. Similarly, the visual probe correlations are exploratory and head's texture benefit is not accompanied by meaningful measured probe alignment. Predictor accuracy, goal-distance geometry, and search behavior must be evaluated separately before making a causal claim.

### 8.3 Relation to JEPA-Bisim

JEPA-Bisim learns a bisimulation representation on top of pretrained visual features jointly with a transition model; it is not accurately described as training the entire visual system from scratch. Its reported robustness result motivates our experiment, but our 400-step LoRA adaptation is not a faithful replication. See [Toso et al., 2026](https://arxiv.org/abs/2602.18639v2).

The project's audit of reference code `dino_bsmpc@b5ba1a0` records a 100-epoch configuration, batch 40, bisimulation learning rate $5\times10^{-5}$, and predictor rate $10^{-5}$. These are configuration values, not independent evidence of every run's realized budget. More importantly, the header of our `rswm/bisim_loss.py` explicitly states that the referenced code uses observed next-frame embeddings, whereas this adaptation uses current predicted next features. V2 also uses a simplified Linear+LayerNorm projection, different reductions, detached replay partners, and a projection discarded at inference. These choices can change gradients and the relationship between training geometry and the planner. The negative adaptation results therefore neither refute JEPA-Bisim nor establish that merely extending our training would reproduce it.

### 8.4 Exceptions Must Remain Visible

On clutter, e2pred outperforms frozen numerically in both seeds: +9.06/+16.87 points in the five-condition mix and +7.70/+5.36 in the expanded mix. Absolute overlaps remain low (about 25%–37%), and six shared tasks do not establish broad success. Nevertheless, these are exceptions to a universal “prediction loss never helps” claim. Similarly, LoRA's static-T gains must be reported beside head's texture/composed gains. A result is not removed because it fails the preferred explanation.

### 8.5 Limitations and Statistical Scope

- The clean 2×2 has one training seed per cell. Multiple checkpoints from a run are dependent, not independent retrainings.
- Visual follow-ups use two training seeds but reuse six physical tasks across many development stages. Training-seed repetition does not establish new-task generalization.
- The clean and visual protocols use different planners, task sets, and success/overlap metrics. Their percentages are not interchangeable.
- Wilson intervals and paired bootstrap intervals depend on observed outcomes and sampling assumptions. There is no universal ±7 or ±15 percentage-point resolution. The 49-cell point bootstrap and checkpoint bootstrap do not model all dependencies; no corrected intervals were computed for this revision.
- A probe measures decodability of specified labels with a specified learner. It does not measure total mutual information, Markov sufficiency, or every contact-relevant variable.
- Clean-target supervision uses paired clean frames and synthetic corruptions. Prediction-only arms have different information and sometimes different regularization; the comparison addresses practical recipes, not an isolated theorem about losses.
- The rapid-adaptation budgets, parameterizations, feature projections, and replay treatment limit conclusions about full-scale joint training or bisimulation generally.
- Averaging improves the tested frozen-model windows, but bypass TF averaging fails. No loss-landscape analysis or across-seed replication isolates a unique cause.
- The recorded public-checkpoint optimizer steps do not establish its total sample exposure without distributed-training metadata.

Decision rules fixed before a particular run can reduce discretionary interpretation. They do not prove the mechanism, certify absence of prior knowledge, correct dependent resampling, or undo reuse of development tasks. Appendix B is a historical decision ledger with this scope.

## 9. Conclusion

Our experiments support a conditional answer to whether representation adaptation improves DINO-WM. Under clean inputs, checkpoint choice and weight averaging substantially affect comparisons; bypass benefits on one summary need not persist under another. Under visual corruption, paired-clean-feature supervision improves a contextual head on texture and composed conditions across two training seeds, while LoRA is stronger on static-T. Prediction-loss and bisimulation-inspired rapid adaptations do not yield a consistent improvement in the tested configurations, with exceptions reported rather than suppressed.

Theoretical examples show that prediction loss need not uniquely prefer invariant features. They do not prove zero nuisance gradients in DINO, inevitable state compression, or the necessity of an external anchor. Probe results support substantial retained positional decodability and impaired clean-probe transfer; the causal link to planning remains open. A focused next study should hold the adaptation base and evaluation protocol fixed, use fresh tasks, and measure the actual gradient and prediction/goal-ranking changes before expanding the theoretical claim.

---


## Selected Repository Figures

These existing figures are reproduced without altering their values. They are illustrative source artifacts; the revised text governs the scope of interpretation.

![Figure R1. Planning scores across checkpoints and evaluated averages; shared goals, not independent training seeds.](assets/planning_curve.png)

![Figure R2. Visual-condition comparison, training seed 0. Benefits depend on corruption type.](assets/visual_seed0.png)

![Figure R3. Visual-condition comparison, training seed 1, evaluated on the same six tasks as seed 0.](assets/visual_seed1.png)

## References

- Agrawal, R., Kalra, N., Parthasarathy, A., LeCun, Y., Bounou, O., Izmailov, P., & Goldblum, M. (2025). [Closing the Train-Test Gap in World Models for Gradient-Based Planning](https://arxiv.org/abs/2512.09929).
- Bardes, A., Ponce, J., & LeCun, Y. (2022). [VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning](https://arxiv.org/abs/2105.04906). ICLR.
- Chi, C., et al. (2023). [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://arxiv.org/abs/2303.04137).
- Hansen, N., & Wang, X. (2026). [Hallucination in World Models is Predictable and Preventable](https://arxiv.org/abs/2606.27326). Includes MMBench2.
- Hu, E. J., et al. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). ICLR.
- Izmailov, P., Podoprikhin, D., Garipov, T., Vetrov, D., & Wilson, A. G. (2018). [Averaging Weights Leads to Wider Optima and Better Generalization](https://arxiv.org/abs/1803.05407).
- Li, P., et al. (2025). [ControlVLA: Few-shot Object-centric Adaptation for Pre-trained Vision-Language-Action Models](https://arxiv.org/abs/2506.16211).
- Oquab, M., et al. (2024). [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193).
- Toso, L. F., et al. (2026). [JEPA-Bisim: Learning Robust Visual Representations for Planning with Joint-Embedding Predictive World Models](https://arxiv.org/abs/2602.18639v2).
- Zhang, A., McAllister, R., Calandra, R., Gal, Y., & Levine, S. (2021). [Learning Invariant Representations for Reinforcement Learning without Reconstruction](https://arxiv.org/abs/2006.10742). ICLR.
- Zhang, L., Rao, A., & Agrawala, M. (2023). [Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543).
- Zhou, G., Pan, H., LeCun, Y., & Pinto, L. (2024). [DINO-WM: World Models on Pre-trained Visual Features Enable Zero-Shot Planning](https://arxiv.org/abs/2411.04983).

---

## Appendix A. Protocol Details and Compute Summary

### A.1 Data Splits, Sliding Windows, and Resampling
- **Clean Push-T training split (`pusht_noise/train`)**: 18,685 trajectories = 185 distinct initial scenes $\times$ 101 noisy replays (index $101k \dots 101k+100$ for scene $k$; constant episode length within each scene). Four-frame windows (`num_hist = 3`, `num_pred = 1`, `frameskip = 5`) yield 1,981,721 slices, deterministically permuted via `np.random.default_rng(1234)` (permutation sha1 `5448f5df757f7fba`; first 50 batch slice and state-tensor hashes verified identical across all four 2×2 cells). Batch size 32 with `drop_last = False` produces 61,929 steps/epoch (last batch 25 slices).
- **Clean Push-T validation split (`pusht_noise/val`)**: 21 trajectories (raw lengths 76–167), all scene-disjoint from train (minimum combined agent+block initial distance to nearest training scene = 54 px). Sliding starts every 10 raw steps produce 229 windows; active scene counts $n_{\text{scenes}}(t)$: 21 for $t=1\text{–}13$, 19 for $t=14\text{–}15$, 18 for $t=16$, 16 for $t=17$, 15 for $t=18$, 14 for $t=19\text{–}20$ (42 windows at $h_{20}$).
- **State probe (`rswm/eval/probe.py`)**: Per-patch 2-layer GELU MLP (`emb_dim` $\to 128 \to 128$) outputting $K=2$ keypoint logit maps (spatial softmax over $14 \times 14$ patches) + sub-patch offsets + learnable affine scale/shift to 512 px world coordinates, plus an attention-pooled 2-layer GELU MLP for block $(\sin\alpha, \cos\alpha)$. Trained for 60 epochs (batch 256, lr $10^{-3}$, 10% internal trajectory hold-out) on $n^* = 1,600$ trajectories from 165 training scenes (41,119 frameskip-5 frames), with 20 scenes held out (100 trajectories, 2,340 frames; `configs/eval_sets/probe_sets.json`). Learning curve (held-out / valid px at $n=100, 200, 400, 800, 1600$): `Frozen` 6.79 / 5.26 / 4.88 / 3.79 / 2.98 (valid 2.94); `Bypass` (`step10973`) 6.26 / 4.92 / 4.21 / 3.22 / 2.76 (valid 2.78). Neither plateaus by 1,600, so $n^* = 1,600$ is used for all probes.
- **Bootstrap and planning CIs**: Single-checkpoint and `avg5` rollout CIs use 10,000 scene-level bootstrap resamples. 2×2 last-five-checkpoint means and contrasts (a)–(d) use 10,000 two-level bootstrap draws resampling both 21 scenes and 5 checkpoints simultaneously. Planning success rates use Wilson 95% CIs on 50 goals; pairwise planning differences use 10,000 paired bootstrap draws over the 50 goals. Visual-bench probe scatter CIs originally use 10,000 point-level bootstrap draws over 49 dependent aggregate cells. These intervals are retained for traceability only, not treated as dependence-adjusted inference. Likewise, checkpoint resampling does not estimate independent-training uncertainty.
- **Planning parameters (clean Push-T)**: Upstream `plan.py` (`plan_pusht.yaml`), `seed = 99`, `n_evals = 50`, `goal_source = dset`, `goal_H = 5`, CEM 300 samples / top-30 elites / 30 optimization steps / `alpha = 1`, `planner.max_iter = 3`, FP32 throughout. Goal identity across all 12 arms verified by identical sha1 hashes on all six `plan_targets.pkl` fields (`obs_0`, `obs_g`, `state_0`, `state_g`, `gt_actions`, `goal_H`).

### A.2 Compute Summary
All experiments ran on 2–4 NVIDIA RTX A6000 (48 GB) GPUs (CUDA 13.0, PyTorch 2.9.1).

| Workload | Scope | Wall-Clock per Run | Peak VRAM |
|---|---|---|---|
| Clean 2×2 training (1 epoch, 61,929 steps) | 4 runs (`Frozen`/`Bypass` × `TF`/`Noise`) | 21.2–23.5 h (~90 GPU-h total) | 26.4–28.6 GiB |
| Weight averaging + valid evaluation | 6 windows (`Frozen + TF` W1–W4; `Frozen + Noise` W1–W2) | ~3 min | 1.8–2.1 GB |
| Clean Push-T planning (50 goals, 3 MPC iters) | 12 arms (A–L) | 6.1–7.0 h (~87 GPU-h total) | 45.4–46.7 GB (decode; ~28.9 GB planning) |
| Visual bench `e2pred` (s0/s1, 168 controls/seed) | 2 seeds × 7 conditions × 4 arms | Train 2.4 min; 35–39 s/control | Train 3.2 GB; eval 0.9 GB |
| Visual bench state probing (Protocol A + B) | 7 conditions × 7 arms (49 cells) | Prepare 4 min; 11–12 min/condition | 13.3 GB |
| Visual bench `random_t` (s0/s1, 192 controls/seed) | 2 seeds × 8 conditions × 4 arms | Train 4.3 min; ~39 s/control | 1.3 GB |
| Visual bench `predft` / `joint` & `predft_lowlr` | 2 seeds each (96 controls/seed) | Train 2–4 min; ~39 s/control | Train 0.5–4.6 GB; eval 1.2–1.3 GB |
| Visual bench `random_t_mild` (1,600 steps) | 2 seeds (60 controls/seed) | Train 6.2 min; 35–40 s/control | Train 3.7 GB; eval 1.2 GB |
| Visual bench `bisim` v1 & v2 + probes | 2 seeds × 96 controls + Protocol A/B | Train 28–33 min; 39 s/control; probe 7–16 min/cond | Train 6.4 GB; probe 13.4 GB |
| Visual bench `bisim` v3 + Probe A | 2 seeds × 144 controls (3 arms) + Protocol A | Train ~17 min; 39.5 s/control; Probe A 3.5–4.9 s/cond | Train 5.5 GB; Probe A 1.9 GB |

---

## Appendix B. Complete Pre-Registered Hypotheses and Verdicts

The following rules and verdict labels are preserved from the source draft as a **historical record**. Labels such as “verified,” “information destroyed,” “window-independent,” and “significant” describe the original rule-based reporting, not stronger claims endorsed by this revision. Their numerical outcomes remain unchanged. Timing of registration was not independently certified; see §§4.5 and 8.5 for the revised mathematical and statistical scope.

### B.1 Early 1,000-Trajectory Hypotheses (Updated with RQ1 108-Scene Audit & Full-Epoch 2×2)
- **H1** (*Error accumulation exists and worsens with under-training*; `Frozen + TF` vs. authors' released ckpt): **Verified**. On the 108-scene $h_{20}$ set (216 trajectories), `TF` − authors = +42.0 px [+35.4, +48.5] at $h_{20}$, +33.1 [+28.7, +37.7] at $h_{10}$; authors' model beats copy-last on 94% (latent) / 97% (pos) vs. `TF` 71% / 85%. *Unmet/invalidated metric*: the original $c=5$ divergence step (~9.0 for all runs) was **voided** because the old 50-trajectory held-out set was 50 replays of a single scene (scene 29) whose block begins moving at step 8.
- **H2** (*Multi-step unroll reduces error accumulation*; multi-step unroll vs. one-step `TF` on frozen encoder): **Refuted**. Multi-step unroll collapses toward mean prediction ($h_{20}$ 104 px vs. 78 ± 30; action sensitivity 0.088 < 0.3; $h_1$ 31.6 px = 3.8× `TF`; 108-scene $\Delta = +12.7$ [+8.0, +17.7] at $h_{10}$, +6.8 [+0.3, +14.2] at $h_{20}$).
- **H3** (*Original overlap consistency collapses on frozen features*): **Verified**. Action sensitivity $0.007 \pm 0.004$, $h_1$ 29–40 px, $h_{20}$ $144 \pm 4$ px (108-scene $h_{10}$ $\Delta = +16.2$ [+11.9, +20.9]).
- **H4** (*Fixed overlap consistency avoids collapse without beating multi-step unroll*): **Refuted** (1 seed). Fixed overlap consistency still collapses ($h_{20}$ 156 px, action sensitivity 0.009, $h_1$ 30.2 px = 3.7× `TF`).
- **H5** (*Trainable representation alone does not reduce error accumulation; residual < 10%*; `Bypass + TF` vs. `Frozen + TF`): **Supported under `TF`** (full-epoch 2×2 `Bypass − Frozen | TF` = −0.6 px [−4.1, +3.6]; non-spike residual 0.04–0.08 < 10%; 108-scene subset +4.6 [+0.7, +8.4]). **Refuted under `Noise` on the pre-registered 5-ckpt mean** (`Bypass − Frozen | Noise` = −6.0 [−9.6, −2.2]), though supported under `avg5` (+1.6 [+0.2, +3.1]).
- **H5b & H6** (*`Bypass` + multi-step unroll vs. `Bypass + TF`*; *`Bypass` + fixed overlap consistency vs. `Bypass` + multi-step unroll*): **No data** — automatic collapse gates triggered on multi-step unroll and overlap consistency, redirecting those runs to `Bypass + Noise`.
- **H6b** (*Representation transfer test*: frozen `Bypass + Noise` encoder + fresh `TF` predictor vs. `Frozen + TF`): **Inconclusive / unsupported** (1 seed, 1,000-traj subset: 86 px vs. 78 ± 30; 108-scene $\Delta = -1.7$ [−6.3, +3.0]; bypass residual only 3.2%).
- **H7** (*Noise objective trains representation*; `Bypass + Noise` vs. `Frozen + Noise`): **Refuted on 10-scene subset** (98 ± 12 vs. 45 px; 108-scene $\Delta = -1.7$ [−7.5, +4.2]), **reversed on full-epoch 2×2 pre-registered metric** (18.8 vs. 24.8 px, −6.0 [−9.6, −2.2]), and **reversed again under `avg5`** (10.5 vs. 8.9 px, +1.6 [+0.2, +3.1]).

### B.2 Full-Epoch 2×2 Pre-Registration
- **Primary rule**: Mean valid $h_{10}$ probe position error over last 5 checkpoints (49,420–61,929), two-level bootstrap (21 scenes $\times$ 5 checkpoints, 10,000 draws); four contrasts (a)–(d); `avg5` reported alongside.
- **Verdict**: (a) `Noise − TF | Frozen` = −1.7 [−7.3, +3.6] (n.s.); (b) `Noise − TF | Bypass` = −7.2 [−13.7, −0.9] (sig.); (c) `Bypass − Frozen | Noise` = −6.0 [−9.6, −2.2] (sig.); (d) interaction = −5.5 [−9.9, −0.6] (sig.). Under `avg5`: (a) −4.0 [−7.5, −1.5] ($h_{10}$), −13.1 [−24.1, −4.4] ($h_{20}$); (c) +1.6 [+0.2, +3.1] ($h_{10}$), +10.8 [+3.3, +18.5] ($h_{20}$); `Bypass + TF` `avg5` unusable (45.5 px, residual 0.52).

### B.3 Single-Checkpoint Planning Swing (Arms G/H)
- **Rules** (50 goals, final iteration): (i) H $\approx 0.78$ and G $\approx 0.90 \Rightarrow$ single-checkpoint weakness under `Noise` is systematic; (ii) H $\approx 0.92$ and G $\approx 0.90 \Rightarrow$ F is a single bad checkpoint; (iii) G $\le 0.80 \Rightarrow$ single-checkpoint planning swings are independent of `Noise`, and `avg5` is needed for both `TF` and `Noise`.
- **Verdict**: G = **0.46** [0.33, 0.60], H = **0.92** [0.81, 0.97] $\Rightarrow$ **Case (iii)** (plus the H half of (ii): F = 0.78 is a single bad checkpoint; G − E = −0.44 [−0.60, −0.28]).

### B.4 Weight-Averaging Window Check (W1–W4) & Arm L Trigger
- **Rules** (primary $h_{10}$ scene mean across 6 windows: `Frozen + TF` W1–W4, `Frozen + Noise` W1–W2): All 6 windows below their members' minimum $\Rightarrow$ "averaging gain is window-independent"; any window above members' median $\Rightarrow$ "window-dependent"; else report individually. Trigger: if `Frozen + TF` W1 $h_{10}$ < min member $\Rightarrow$ launch planning arm L (`avgW1`).
- **Verdict**: All 6 windows beat their minimum member by −3.4 to −10.5 px at $h_{10}$ (and on $h_5, h_{20}$) $\Rightarrow$ **"averaging gain is window-independent"**. `Frozen + TF` W1 (13.1 < 23.6) triggered arm L, which achieved 0.94 [0.84, 0.98] (47/50; L − A = +0.02 [+0.00, +0.06], L − I = +0.28 [+0.14, +0.42], identical goal-for-goal to B; no pre-registered verdict rule for L).

### B.5 Visual Benchmark: `e2pred` Arm
- **Rules** (6-task mean overlap pp on `static_t` / `texture` / `composed`, seeds 0 and 1 separately): $|$e2pred − LoRA$| \le 5 \Rightarrow$ "prediction loss suffices"; $|$e2pred − frozen$| \le 3 \Rightarrow$ "clean supervision needed"; e2pred − frozen $< -5 \Rightarrow$ "drawn away by prediction loss"; else report per cell.
- **Verdict**: 5 of 6 cells fall $< -5$ pp below `frozen` (`texture` −5.31/−9.56, `composed` −11.69/−11.20, `static_t` s1 −5.14) $\Rightarrow$ **"drawn away by prediction loss"**. Remaining cell (`static_t` s0: +5.02 vs. `frozen`, −10.57 vs. `LoRA`) sits between `frozen` and `LoRA` (unclassified). Zero cells satisfy "prediction loss suffices" or "clean supervision needed."

### B.6 State Probing on Visual Benchmark
- **Rules**: (1) Protocol B `frozen` floor $> 2\times$ clean floor ($\approx 6$ px) $\Rightarrow$ "corruption destroys information"; (2) Protocol A `head`/`LoRA` drops $> 30\%$ vs. `frozen` $\Rightarrow$ "pulled back to clean space"; `e2pred` rises or stays within $\pm 10\% \Rightarrow$ "not pulled back"; (3) 49-point scatter Spearman $|\rho| > 0.5$ with 95% CI excluding 0 $\Rightarrow$ "probe error predicts planning."
- **Verdict**:
  - Rule (1) (*partially met*): Exceeded only on `static_t` (6.21 px, 2.05×) and `composed` (7.03 px, 2.32×); **unmet** on `moving_t` (1.99×), `clutter` (1.50×), `texture` (1.09×), `blur` (0.97×).
  - Rule (2) (**unmet for `head`/`LoRA`**): Zero cells reach $-30\%$ pullback (best: `head_s0` `clutter` −24.0%, `head_s1` `composed` −19.1%; `static_t`/`texture` within ±3%, `LoRA` `texture` +8/+11%). `e2pred` rises +6.6 to +31.3% on 4 conditions and stays within ±10% on `composed` (−0.7/+1.1%) and `clutter` (−7.3/−6.4%) $\Rightarrow$ **"not pulled back"**.
  - Rule (3): Protocol A $\rho = -0.758$ [−0.882, −0.560] $\Rightarrow$ **"probe error predicts planning"**; Protocol B $\rho = -0.399$ [−0.618, −0.115] $\Rightarrow$ **unmet** ($|\rho| \le 0.5$).

### B.7 `random_t` Retraining
- **Rules** (`random_t`, both seeds): e2pred − frozen both $\ge -3 \Rightarrow$ "prediction loss removes unpredictable distractors"; both $\le -5 \Rightarrow$ "capacity-limited or compression-dominated"; opposite signs $\Rightarrow$ "undecided"; else unclassified. **Premise check**: `e2pred < frozen` on `static_t` / `texture` / `composed` for both seeds; if unmet, the overall explanation fails.
- **Verdict**: `random_t` e2pred − frozen = −2.11 (s0) / −4.92 (s1) $\Rightarrow$ **unclassified** (s0 $\ge -3$, s1 $\in (-5, -3)$). **Premise check FAILED** on seed-0 `static_t` (+0.04, 4/6 tasks above `frozen`; `texture` −6.18/−9.00, `composed` −12.86/−18.01, `static_t` s1 −3.67 held) $\Rightarrow$ overall explanation did not hold on this run.

### B.8 Predictor-Side Adaptation `predft` and `joint`
- **Rules** (`static_t` / `texture` / `composed`, both seeds): (1) predft − frozen all $\ge +5 \Rightarrow$ effective; within $\pm 5 \Rightarrow$ ineffective; all $\le -5 \Rightarrow$ harmful; (2) predft `clean` both $\ge -3 \Rightarrow$ no degradation; (3) joint − predft all within $\pm 5 \Rightarrow$ "encoder bypass gives no gain under joint training" (theoretical prediction).
- **Verdict**: (1) `static_t` −11.85/−16.36, `texture` −25.25/−32.93, `composed` −30.30/−30.88 $\Rightarrow$ **"harmful"**; (2) `clean` −2.25 / −3.37 $\Rightarrow$ **unmet** (seed 1 $< -3$); (3) joint − predft = `static_t` −1.45/−0.64, `texture` +0.22/+2.78, `composed` +1.43/+1.26 $\Rightarrow$ **"encoder bypass gives no gain under joint training"** (theoretical prediction confirmed).

### B.9 Mild Random Walk `random_t_mild`
- **Rules** (`random_t_mild`, 1,600 steps): `head` or `LoRA` both seeds $\ge +5 \Rightarrow$ "condition distinguishable"; if so, `e2pred` both $\ge -3 \Rightarrow$ positive prediction confirmed, both $\le -5 \Rightarrow$ **"positive prediction refuted"**.
- **Verdict**: `head − frozen` = +5.43 / +9.34 (`LoRA` +2.84 / −0.86) $\Rightarrow$ **"condition distinguishable"**; `e2pred − frozen` = −5.25 / −9.59 $\Rightarrow$ **"positive prediction refuted"** (clean also dropped −29.26 / −18.27).

### B.10 Diagnostic `predft_lowlr`
- **Rules** (`static_t` / `texture` / `composed`, lr $3\times 10^{-5}$, 100 steps): All 6 cells $\ge -5 \Rightarrow$ "predft harm came from step size too large"; all 6 cells $\le -5 \Rightarrow$ "harm from another cause"; else report per cell.
- **Verdict**: **Neither global rule met** — `static_t` (+1.72 / +2.93) and `texture` (+1.80 / +1.05) clear $\ge -5$ (harm due to step size), whereas `composed` (−9.04 / −6.57) remains $\le -5$ (~1/4 of original harm persists; `moving_t` also −12.66 / −14.60).

### B.11 Bisimulation v1 and v2
- **Rules** (identical verbatim for v1 and v2; `static_t` / `texture` / `composed`, both seeds): (1) bisim − frozen all $\ge +5$ / $\pm 5$ / $\le -5$ (same for `bisim_norho`); (2) bisim − joint all $\ge +5 \Rightarrow$ "bisim term is key difference"; (3) `clean` both $\ge -3 \Rightarrow$ "no degradation".
- **Verdict v1**: Both `bisim` and `bisim_norho` **"harmful"** (`static_t` −33.53/−55.62, `texture` −28.02/−25.79, `composed` −25.91/−29.21); not key difference vs. `joint`; fails `clean` (−52.99/−64.48). *Scale-mismatch caveat*: $10^4\times$ raw-space loss dominance; corrected in v2.
- **Verdict v2**: Both `bisim` v2 (`static_t` −20.36/−13.67, `texture` −30.12/−22.40, `composed` −28.66/−29.35) and `bisim_norho` v2 (−14.48/−12.55, −26.08/−27.75, −32.20/−30.36) **"harmful"**; `bisim` v2 − `joint` (−7.06/+3.33, −5.10/+7.75, +0.21/+0.27) **not key difference** (`bisim_norho` v2 − `joint` all within ±5); `clean` fails (−4.95/−1.97; `bisim_norho` −5.31/+1.42); $\lambda = 0.0056/0.0067$ stayed in [0.18, 1.06] (never drifted outside [0.1, 10]); Probe A shows no static-distractor contraction (+0.48/+0.39, +0.26/+0.42 px).

### B.12 Bisimulation v3 — Split Learning Rates
- **Rules**: (1) `joint_split − frozen` $\ge -5$ on `static_t`/`texture` (both seeds) $\Rightarrow$ "non-harmful base"; else test remains invalid (report all cells); (2) conditional on non-harmful base, `bisim_split − joint_split` $\ge +5$ / $\pm 5$ / $\le -5$ on `static_t`/`texture`/`composed` (same for `bisim_split_norho`; record only without verdict if base fails); (3) Probe A `bisim_split` reduces `static_t`/`texture` error $\ge 10\%$ vs. `joint_split` (both conditions, both seeds) $\Rightarrow$ "contracts static directions" (same for `bisim_split_norho`).
- **Verdict**:
  - **Base rule FAILED**: `joint_split − frozen` = `static_t` **−14.02 / −10.78**, `texture` **−44.53 / −44.73** (s0 / s1) $\Rightarrow$ **harmful base; bisimulation test remains invalid** (other cells: `clean` −3.64/−8.14, `moving_t` −20.19/−20.72, `clutter` −0.23/−3.01, `blur` −29.80/−32.24, `composed` −33.79/−32.24, `random_t` −5.65/−4.94).
  - **Conditional rules (recorded only)**: `bisim_split − joint_split` = `static_t` −2.01/−1.91, `texture` +0.36/+1.87, `composed` +1.02/−4.53 (all 6 cells within $\pm 5$); `bisim_split_norho − joint_split` = −4.05/−1.81, −1.39/+2.51, −3.68/−4.91 (all 6 cells within $\pm 5$; 12/12 within $\pm 5$).
  - **Probe A rule FAILED**: `bisim_split` vs. `joint_split` = `static_t` −1.6% / −1.3%, `texture` −3.4% / +6.2% (`bisim_split_norho` −1.3% / −1.1%, −2.5% / +6.3%) $\Rightarrow$ **no static-direction contraction**.
  - **Recorded diagnostics**: $\lambda = 0.0056 / 0.0067$ (identical to v2); $\lambda L_{\text{bisim}}/\mathcal{L}_{\text{pred}} \in [0.15, 0.84]$ (s0) / $[0.14, 0.78]$ (s1); step-400 clean val pred loss `joint_split` 0.149/0.150, `bisim_split` 0.108/0.111 (`bisim_split_norho` 0.111/0.114), relative residual `joint_split` 0.169/0.172, `bisim_split` 0.128/0.133; all v3 arms negative vs. `head` across all 8 conditions and both seeds.

---

## Appendix C. Complete Experimental Data Tables

### C.1 All 12 Checkpoints: Clean 2×2 $h_{10}$ Error, `TF` $h_{20}$, and Bypass Monitors
Source: `outputs/figures/2x2/tables_2x2.md`, `outputs/figures/e0_vs_e2/steps/steps_tables.md`. Valid split (21 scenes at $h_{10}$, 14 scenes at $h_{20}$).

| Step | `Frozen+TF` $h_{10}$ | `Bypass+TF` $h_{10}$ | `Frozen+Noise` $h_{10}$ | `Bypass+Noise` $h_{10}$ | `Frozen+TF` $h_{20}$ | `Bypass+TF` $h_{20}$ | `Bypass+TF` Res. / Var. | `Bypass+Noise` Res. / Var. | Val Loss (`F+TF` / `B+TF` / `F+N` / `B+N`) |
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

Training-loss spikes ($> 2\times$ median of prior 20 entries): `Frozen + TF` = 0, `Frozen + Noise` = 0, `Bypass + TF` = 13, `Bypass + Noise` = 3 (0 overlapping steps). Frozen-encoder between-frame latent variance is constant at 0.406.

### C.2 All Six Weight-Averaging Windows vs. Member Extrema
Source: `outputs/figures/avg_windows/avg_windows.md`.

| Cell | Window | $h_1$ (px) | $h_5$ (px) | $h_{10}$ (px) | $h_{20}$ (px) | $h_{10}$: Win − Min(members) / Win − Median |
|---|---|---|---|---|---|---|
| `Frozen + TF` | W1 (5 ckpts, 36k–49k) | 3.5 [3.2, 3.8] | 7.3 [6.4, 8.4] | 13.1 [10.3, 16.4] | 23.3 [17.4, 29.9] | −10.5 (min 23.6 @42820) / −12.4 (med 25.5) |
| `Frozen + TF` | W2 (3 ckpts, 56k–62k) | 3.3 [3.0, 3.5] | 7.4 [6.4, 8.5] | 14.1 [10.6, 18.2] | 29.1 [20.3, 40.4] | −5.0 (min 19.0 @61929) / −5.7 (med 19.8) |
| `Frozen + TF` | W3 (9 ckpts, 36k–62k) | 3.4 [3.1, 3.7] | 7.2 [6.4, 8.1] | 13.2 [10.5, 16.3] | 23.5 [17.1, 30.9] | −5.8 (min 19.0 @61929) / −12.3 (med 25.5) |
| `Frozen + TF` | W4 (4 ckpts, strided) | 3.5 [3.2, 3.8] | 7.9 [7.1, 8.8] | 15.1 [12.0, 18.5] | 24.1 [18.3, 30.6] | −9.8 (min 24.9 @39520) / −10.9 (med 26.0) |
| `Frozen + TF` | `avg5` (49k–62k) | 3.3 [3.0, 3.6] | 6.7 [5.8, 7.8] | 12.9 [9.7, 16.8] | 26.7 [17.5, 38.6] | −6.1 (min 19.0 @61929) / −13.5 (med 26.4) |
| `Frozen + Noise` | W1 (5 ckpts, 36k–49k) | 3.6 [3.4, 3.9] | 6.9 [6.1, 8.0] | 11.9 [9.0, 15.3] | 18.0 [14.8, 21.6] | −5.4 (min 17.3 @46120) / −13.8 (med 25.8) |
| `Frozen + Noise` | W2 (3 ckpts, 56k–62k) | 3.4 [3.1, 3.6] | 7.1 [6.2, 8.1] | 14.0 [11.3, 17.1] | 29.6 [22.6, 37.0] | −3.4 (min 17.5 @61929) / −5.1 (med 19.1) |
| `Frozen + Noise` | `avg5` (49k–62k) | 3.4 [3.1, 3.7] | 5.7 [4.9, 6.5] | **8.9** [7.1, 11.0] | **13.6** [10.4, 16.8] | −8.6 (min 17.5 @61929) / −12.9 (med 21.8) |

### C.3 All 12 Push-T Planning Arms and Key Paired Differences
Source: `outputs/figures/planning_2x2/plan_report.md` (full 66-pair table archived verbatim in `plan_report.md:46–113`).

| Arm | Model | Iter 0 / 1 / 2 | Successes | Final [Wilson 95% CI] |
|---|---|---|---|---|
| A | `Frozen + TF` `avg5` | 0.90 / 0.90 / 0.92 | 46/50 | 0.92 [0.81, 0.97] |
| B | `Frozen + Noise` `avg5` | 0.90 / 0.92 / 0.94 | 47/50 | 0.94 [0.84, 0.98] |
| C | `Bypass + Noise` `step61929` | 0.90 / 0.92 / 0.92 | 46/50 | 0.92 [0.81, 0.97] |
| D | Authors' released ckpt | 0.90 / 0.92 / 0.92 | 46/50 | 0.92 [0.81, 0.97] |
| E | `Frozen + TF` `step61929` | 0.88 / 0.90 / 0.90 | 45/50 | 0.90 [0.79, 0.96] |
| F | `Frozen + Noise` `step61929` | 0.74 / 0.78 / 0.78 | 39/50 | 0.78 [0.65, 0.87] |
| G | `Frozen + TF` `step52720` | 0.38 / 0.42 / 0.46 | 23/50 | 0.46 [0.33, 0.60] |
| H | `Frozen + Noise` `step59320` | 0.82 / 0.92 / 0.92 | 46/50 | 0.92 [0.81, 0.97] |
| I | `Frozen + TF` `step49420` | 0.56 / 0.64 / 0.66 | 33/50 | 0.66 [0.52, 0.78] |
| J | `Frozen + TF` `step56020` | 0.84 / 0.92 / 0.92 | 46/50 | 0.92 [0.81, 0.97] |
| K | `Frozen + TF` `step59320` | 0.70 / 0.88 / 0.88 | 44/50 | 0.88 [0.76, 0.94] |
| L | `Frozen + TF` `avgW1` | 0.92 / 0.94 / 0.94 | 47/50 | 0.94 [0.84, 0.98] |

Key paired differences (final iteration, 10,000 paired bootstrap draws; won-only-A / won-only-B / both):
- G − E = −0.44 [−0.60, −0.28] (3/25/20); G − J = −0.46 [−0.60, −0.32] (0/23/23); G − A = −0.46 [−0.60, −0.32] (0/23/23);
- B − F = +0.16 [+0.06, +0.26] (8/0/39); H − F = +0.14 [+0.06, +0.24] (7/0/39); C − F = +0.14 [+0.04, +0.26] (8/1/38);
- L − I = +0.28 [+0.14, +0.42] (16/2/31); L − A = +0.02 [+0.00, +0.06] (1/0/46); L − B = 0.00 [+0.00, +0.00] (0/0/47, identical);
- A − D = 0.00 [−0.08, +0.08]; B − D = +0.02 [−0.04, +0.10]; C − D = 0.00 [−0.10, +0.10]; B − A = +0.02 [+0.00, +0.06].

### C.4 Visual Benchmark Full Two-Seed Control Tables (Alongside Initial FP16 Pilot)
Source: `notes/visual_benchmark.md` (L78–97, 169–186, 223–240, 279–296, 363–385, 475–497). Values are 6-task mean final block overlap (%).

**Panel 1: `visual_bench_pilot_v1` (FP16 pilot) vs. `visual_bench_e2` (FP32, 5-cond train mix, s0 / s1)**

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
- **Conversion verification (`scripts/convert_official_pusht.py`)**: Strict loading into `rswm.pilot.Dynamics` yields **0.0** max-abs difference against upstream `VWorldModel.encode` $\to$ `predict` across 20 valid trajectories (frames 10/15/20/25; output mean abs 1.90), producing verified weights `tail.pt` (sha256 `1e5f808f...c16ef4`) and `dynamics.pt` (sha256 `e329afe6...25d0a5213`).

---

## Appendix E. Excluded Branches and Secondary Observations

- **From-scratch CNN encoder**: Excluded (`notes/e2_design.md §2`) because training a CNN from scratch on 1,000 trajectories confounds lack of pre-training with representation trainability.
- **Multi-step unroll and overlap-consistency objectives**: Tested on the 1,000-trajectory $\times$ 10-epoch subset (`notes/eval_tables.md:12–30, 180–245`). All three variants (multi-step unroll, original overlap consistency, and fixed overlap consistency) collapsed to action-insensitive mean predictions (action sensitivity 0.088, 0.007, and 0.009; $h_1$ pos error 20.5–28.3 px vs. one-step `TF` 8.1 px on 108 scenes; planning success $0.09 \pm 0.01$ for overlap consistency and 0.22 for multi-step unroll vs. $0.52 \pm 0.03$ for `TF`), accompanied by a bit-identical $K=1$ twin-run check that excludes some implementation discrepancies but not every possible multi-step issue (`diag_unroll.png`).
- **1,000-trajectory / single-scene-29 held-out lesson (RQ1 audit)**: The initial 50-trajectory held-out set (`idx 2929–2978`) turned out to be 50 replays of a single scene (scene 29) whose block starts moving at step 8, creating a spurious uniform divergence step (9.0 for every model), a non-monotone $h_{40} < h_{20}$ dip, and a 20× seed spread in action sensitivity. Re-evaluating on 108 distinct scenes (216 trajectories) resolved all three artifacts (`notes/experiments.md:415–525`, `outputs/figures/rq1/`).
- **Object-mask geometry diagnostic (`diag_mask`)**: On 2,537 windows (108 scenes, `Frozen + TF` `avg5`), 5-fold scene-grouped Ridge regression predicting $h_1$ / $h_5$ position error from 384-D DINO features (A), 14-D explicit mask/contact features (B), and A+B (C) gave pooled $R^2$: $h_1$ A 0.122, B 0.116, C 0.140 ($C-A = +0.018$); $h_5$ A 0.061, B 0.056, C 0.069 ($C-A = +0.008$), showing only a small incremental contribution of mask features to this error-regression task; it does not establish direct linear decoding of contact proximity (`notes/experiments.md:892–931`, `outputs/figures/diag_mask/r2_table.md`).
- **Unexplained `clutter` observation**: Detailed in §8.4; per-task differences archived in `outputs/visual_bench_e2_s{0,1}/paired_e2pred.json` and `outputs/visual_bench_random_s{0,1}/paired_e2pred.json`.
- **Wall and PointMaze diagnostics**: Cross-environment evaluation on the authors' released checkpoints (`notes/eval_tables.md:342–372`) shows rollout error plateaus on contact-free Wall (latent ratio 0.05 $\to$ 0.13 over $h_9$, 94% never beaten) and PointMaze (ratio 0.73–0.81 over $h_{17}$, static-background-dominated), whereas contact-rich Push-T grows through $h_{40}$ (ratio 0.22 $\to$ 0.40 $\to$ 0.61). On Wall, overlap consistency did not collapse (planning 0.86 vs. `TF` 0.78). In our initial visual-benchmark pilot on Wall (30 trajectories, open-loop), the pilot predictor's clean error (11.70) was worse than repeat-last-position (10.70), so Wall was treated only as a diagnostic and excluded from subsequent Push-T adaptation experiments (`notes/visual_benchmark.md:68`).

---

## Appendix F. Reproducibility Information

| Branch | Tip Commit | Scope / Contents |
|---|---|---|
| `origin/main` | `30a6a19` | Base framework, RQ1 & early 1,000-traj runs |
| `origin/main-e0-vs-e2` | `7a4fe62` | Full-data clean 2×2, `avg5`, planning arms A–H |
| `origin/exp/planning-curve` | `71832d7` | Planning arms I–L, averaging windows W1–W4, planning curve |
| `origin/exp/visual-bench-pilot` | `80c730c` | Visual corruption suite v1 & occlusion pilot (FP16) |
| `origin/exp/visual-bench-e2` | `692cb09` | Official ckpt conversion, FP32 switch, `e2pred` (s0/s1) |
| `origin/exp/visual-bench-probe` | `d34a3d4` | State probe Protocols A & B on visual bench (49 cells) |
| `origin/exp/visual-bench-random` | `3efe39d` | `random_t` condition and 6-condition retraining (s0/s1) |
| `origin/exp/visual-bench-predft` | `4b90e16` | `predft`, `joint`, `predft_lowlr`, `random_t_mild`, tolerant compare |
| `origin/exp/visual-bench-bisim` | `e254cf8` | `bisim` / `bisim_norho` v1 + `fit_ab` probe |
| `origin/exp/visual-bench-bisim-v2` | `af642c5` | `bisim` v2 (projection head + $\lambda$ calibration) + `fit_ab` probe |
| `origin/exp/visual-bench-bisim-v3` | `ce9f525` | Split-LR `bisim` v3 (`joint_split` / `bisim_split` / `bisim_split_norho`) + Probe A |
| `report/final` | `ca19ce5` (merge base) | Merge of `exp/planning-curve` + `exp/visual-bench-bisim-v2` + `exp/visual-bench-bisim-v3`; outputs in `report/` |

**Key script entry points**:
- Clean training & rollout/2×2 evaluation: `rswm/train.py`, `scripts/server/e0e2_chain.sh`, `rswm/eval/rollout_sliding.py`, `rswm/eval/probe.py`, `rswm/eval/avg_ckpt.py`, `rswm/eval/avg_windows.py`, `rswm/eval/val_loss.py`, `rswm/eval/e0e2_steps.py`.
- Clean planning & curve analysis: `scripts/upstream.py plan`, `rswm/eval/plan_report.py`, `rswm/eval/planning_curve.py`.
- Visual benchmark, probing, and bisimulation: `scripts/convert_official_pusht.py`, `rswm/visual_bench.py`, `rswm/visual_bench_corruptions.py`, `rswm/visual_bench_compare.py`, `scripts/visual_bench_summarize_predft.py`, `rswm/visual_bench_probe.py`, `rswm/models/predictor_lora.py`, `rswm/bisim_loss.py`, `scripts/analyze_visual_bench_*.py`, `scripts/analyze_bisim_probe_v2.py`.
