# Project Brief: Rollout-Stable Latent World Models (CSCI 8945, Fall 2026)

> 用途：交给 Claude Code 作为项目构建的规格说明。先读完整份文档再动手。
> 团队：Ruqing Liu, Ke Deng (UGA)
> 硬件：本地 RTX 5090 (32GB)；学校服务器 A6000 (48GB)。单卡训练即可。

---

## 1. 研究目标

**问题**：latent world model 做 autoregressive rollout 时，一步预测误差会逐步累积，长程预测发散。

**研究问题**：
- RQ1：误差随 rollout 步数如何累积？在哪一步发散？不同环境、不同表征下有何差异？
- RQ2：rollout-aware 训练目标（多步 unroll + 重叠轨迹一致性）能否比 one-step teacher forcing 减少误差累积？
- RQ3：不稳定性主要来自训练目标还是来自表征（encoder）？二者如何交互？

**核心原则**：架构固定，只改变 (a) 训练目标 和 (b) encoder，做受控对比。不追求 SOTA。

---

## 2. 骨架：DINO-WM

- 论文：DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning (Zhou, Pan, LeCun, Pinto, 2024). arXiv:2411.04983
- 代码：https://github.com/gaoyuezhou/dino_wm
- 结构：
  - **Encoder**：冻结的 DINOv2，输出每帧 N 个 patch embedding，z_t ∈ R^{N×E}
  - **Predictor**：causal ViT，输入过去 H 帧 latent + 动作嵌入 (+ proprio)，预测 ẑ_{t+1}
  - **Decoder**（可选）：latent → 像素，仅用于可视化和像素级指标
  - 训练完全在 latent 空间，损失是预测 latent 与真实编码 latent 的距离
- 自带 CEM/MPC 零样本规划器 (`plan.py`)

**第一步必须做**：clone 仓库，按 README 装环境（`conda env create -f environment.yaml`），下载数据，复现一次原版训练，确认 rollout 指标与论文量级一致。README 中的命令以仓库实际内容为准，下面的命令可能过时。

示例训练命令（来自 README）：
```bash
python train.py --config-name train.yaml env=point_maze frameskip=5 num_hist=3
```
示例规划命令：
```bash
python plan.py --config-name plan_pusht.yaml model_name=pusht
```

---

## 3. 数据

全部来自 DINO-WM 发布的离线数据集（OSF 链接在 README 中，`osf.io/bmw48`）。目录结构：
```
data/
├── point_maze/
├── pusht_noise/
├── wall_single/
└── deformable/{rope,granular}   # 本项目暂不用
```

| 环境 | 内容 | 轨迹数 | 轨迹长度 | history | frameskip | 动作维度 | 角色 |
|---|---|---|---|---|---|---|---|
| **Push-T** | 圆点推 T 形块，接触丰富、混沌 | ~18.5k 专家 (+20k 随机) | 100–300 | 3 | 5 | 2 | **主实验** |
| PointMaze | 2-DoF 小球迷宫导航（D4RL） | 2000 随机 | 100 | 3 | 5 | 2 | 诊断/泛化检验 |
| Wall | 两房间 + 门的 2D 导航 | 1920 固定墙 | 50 | 1 | 5 | 2 | 诊断/泛化检验 |

- 观测：224×224 RGB；数据含动作和 proprio（真实物理状态，如 T 块位姿、小球位置）——评估时要用。
- 划分：按轨迹划分 train/val/test，test 轨迹不得出现在训练中。Push-T 要保留一部分**完整长轨迹**（≥200 步）专门用于长程评估。
- 注意：Wall 上 DINO-WM 已接近饱和（原文 LPIPS 0.0016, SSIM 0.997），方法间可能无差异，这是预期之内的。

---

## 4. 实验设计（两个轴，架构不变）

### 轴 1：训练目标（主贡献）

设 T_θ 为 predictor，z_t 为真实编码 latent，ẑ 为预测。

| ID | 名称 | 描述 |
|---|---|---|
| T0 | One-step TF（基线） | 原版 DINO-WM：ẑ_{t+1} = T_θ(z_{t-H+1..t}, a)，损失只在一步，输入全为真实 latent |
| T1 | Multi-step unroll | 从真实 context 出发自回归推演 K 步，输入用自己的预测，损失 Σ_{k=1..K} w_k · d(ẑ_{t+k}, z_{t+k})。K ∈ {5, 10, 20}；w_k 可均匀或衰减，作为超参 |
| T2 | T1 + 重叠轨迹一致性 | 在 T1 基础上加：从 t 出发推演得到 ẑ^{(t)}_{t+k+m}，从 t+k 出发（context 为真实或预测 latent）推演得到 ẑ^{(t+k)}_{t+k+m}，加损失 d(ẑ^{(t)}, ẑ^{(t+k)})。考虑对其中一支 stop-gradient 防塌缩。 |
| T3 | 扰动注入（对比方法） | 训练时对输入 latent/动作加噪声或对抗扰动，模拟 rollout 误差。参考 "Closing the Train-Test Gap in World Models for Gradient-Based Planning" (arXiv:2512.09929) |
| T4（可选） | T2 + T3 | 看是否互补 |

实现要点：
- T1/T2 需要 predictor 支持可微的多步 unroll（自回归循环内保留梯度，或用 truncated BPTT）。
- 多步 unroll 显存随 K 线性增长；224×224 + ViT 在 A6000 上应可承受 K=20，先在 5090 上试 K=5/10。
- 所有变体用相同的 predictor 配置、相同的优化器、相同的训练步数或等效样本数，保证公平。
- 可考虑 curriculum：前期 K 小，后期增大。记录为单独变体，不要混入 T1。

### 轴 2：表征（encoder）

| ID | Encoder | 说明 |
|---|---|---|
| E0 | 冻结 DINOv2（原版） | patch 特征 |
| E1 | 从头训练的小 CNN encoder | 与 predictor 联合训练，加重建损失（对应原 proposal 的方案）。需要约束输出维度与 predictor 接口兼容（可用 patch-like 输出或单向量 + reshape） |
| E2（可选） | 可微调的 DINOv2 / VAE latent | 时间允许再做 |

主矩阵：{T0, T1, T2, T3} × {E0, E1} 在 Push-T 上；{T0, T2} × {E0} 在 Maze/Wall 上复核。
每个配置至少 3 个 seed。

---

## 5. 评估协议

### 5.1 Rollout 设置
- 给定真实 context（H 帧 + 对应动作），之后动作序列用数据集中的真实动作，模型自回归预测 latent。
- 评估 horizon：10, 25, 50, 100（Push-T 到 200）。**评估 horizon 必须远大于训练 unroll 步数 K**。
- 每个 horizon 报告均值 ± 标准差（跨 test 轨迹、跨 seed）。

### 5.2 指标（全部实现为随步数 t 的曲线 + 关键 horizon 的汇总表）

**Latent 空间**
1. `latent_err(t)`：d(ẑ_t, z_t)，d 取 MSE 和 cosine distance 两种，z_t 为真实帧经同一 encoder 编码。
2. `divergence_step`：latent_err 首次超过阈值 τ 的步数；τ 取基线在 t=1 时误差的 c 倍（c 作为超参，报告 c=3,5,10）。

**像素空间**（需 decoder；E0 用 DINO-WM 自带 decoder，E1 用自己的 decoder）
3. PSNR, SSIM, LPIPS（LPIPS 用 AlexNet 或 VGG 骨架，固定一种）。
4. `rollout_psnr_gain(t)` = PSNR(模型) − PSNR(repeat-last-frame baseline)。repeat-last-frame = 始终输出 context 最后一帧真值。参考 MMBench2 (Hansen et al., 2026) 的定义。

**物理状态**
5. `state_err(t)`：从预测 latent 读出物理状态（T 块位置/角度、小球位置）与数据集 proprio 真值的误差。实现方式：训一个冻结在评估阶段的线性/MLP probe，probe 只在真实 latent 上训练，再用于预测 latent。报告位置误差（像素或环境单位）和角度误差。

**动作敏感性**
6. `action_sensitivity(t)`：同一 context，两条不同动作序列 a, a'（如真实动作 vs. 随机动作），计算 d(ẑ_t^{a}, ẑ_t^{a'})，并除以真实轨迹下的对应差异做归一化。趋向 0 表示模型忽略动作。参考 MMBench2 的 ASR。

**下游规划**
7. `plan_success_rate`：用 DINO-WM 自带 CEM/MPC 规划器，在 Push-T/Maze/Wall 上报告成功率。额外扫描规划 horizon（如 5/10/25/50），考察稳定的模型能否支持更长的规划 horizon。原文参考值：Push-T SR 0.90, PointMaze 0.98, Wall 0.96（DINO-WM, E0+T0）。

### 5.3 输出
- 每个指标的曲线图（x=step, y=metric, 一条线一个变体，带阴影 std）。
- 汇总表：horizon ∈ {10, 50, 100} 处各指标。
- 定性图：同一 test 轨迹在 t=1,10,25,50,100 的真实帧 vs. 各变体解码帧。

---

## 6. 实施阶段与交付物

**Phase 0 — 环境与复现（目标 1 周）**
- [ ] 建 GitHub 仓库，按 7.1 的结构初始化：`.gitignore`、README、`environment.yaml`、`scripts/download_data.sh`、`.env.example`、`smoke_test.yaml`；dino_wm 作为 submodule 引入
- [ ] 两台机器都 clone 并装好环境，确认 torch 在 5090 和 A6000 上都能跑
- [ ] 下载 Push-T / PointMaze / Wall 数据（不进 git）
- [ ] 跑通原版训练（先 PointMaze 小规模，再 Push-T）
- [ ] 跑通 plan.py，成功率与论文量级一致
- [ ] 写 `notes/dino_wm_walkthrough.md`：数据格式、latent 形状、train/plan 流程、关键配置项

**Phase 1 — 评估框架（目标 1 周）**
- [ ] `eval/rollout.py`：给定 checkpoint + test 集，产出各 horizon 的 latent 序列
- [ ] `eval/metrics.py`：实现 5.2 中全部指标，每个指标一个函数，带单元测试
- [ ] `eval/probe.py`：状态 probe 训练与应用
- [ ] `eval/plots.py`：曲线图、汇总表、定性图
- [ ] 在 T0+E0 上跑出完整的误差累积曲线 → 这是 RQ1 的答案

**Phase 2 — 训练目标（目标 2 周）**
- [ ] 在 trainer 中加入 T1（多步 unroll），参数：K, 权重 w_k, 是否 curriculum
- [ ] 加入 T2（一致性损失），参数：k, m, 是否 stop-grad, 损失权重 λ
- [ ] 加入 T3（扰动注入）
- [ ] Push-T 上跑 {T0,T1,T2,T3} × E0 × 3 seeds，出图

**Phase 3 — 表征轴（目标 1–2 周）**
- [ ] 实现 E1（可训练 CNN encoder + decoder + 重建损失），接入同一 predictor
- [ ] Push-T 上跑 {T0,T1,T2,T3} × E1
- [ ] Maze/Wall 上跑 {T0,T2} × E0 复核

**Phase 4 — 规划与收尾**
- [ ] 各变体规划成功率 + 规划 horizon 扫描
- [ ] 汇总图表、写报告

---

## 7. 工程要求

### 7.1 协作与 GitHub（两人协作，两台机器：本地 5090 + 服务器 A6000）

**仓库结构**：建一个新的 GitHub 仓库作为项目主仓库，**不要直接在 dino_wm 的 fork 上开发**。dino_wm 以 git submodule 引入（固定到某个 commit），我们的代码放在自己的包里，通过 import / 继承调用它：

```
rollout-stable-wm/
├── PROJECT_BRIEF.md          # 本文件（或 CLAUDE.md）
├── README.md                 # 一页：项目简介、环境安装、如何跑一个实验、如何评估
├── .gitignore
├── environment.yaml          # 或 requirements.txt + pyproject.toml；锁定版本
├── third_party/
│   └── dino_wm/              # git submodule，固定 commit，不直接修改
├── rswm/                     # 我们的代码（包名可改）
│   ├── data/                 # 数据加载包装、长轨迹划分
│   ├── models/               # E1 encoder/decoder，predictor 包装
│   ├── objectives/           # T1 multi-step, T2 consistency, T3 perturbation
│   ├── train.py
│   └── eval/                 # rollout.py, metrics.py, probe.py, plots.py
├── configs/                  # Hydra 配置：env/, encoder/, objective/, experiment/
├── scripts/
│   ├── download_data.sh      # 从 OSF 下载数据到 data/，不把数据提交到 git
│   ├── setup_env.sh
│   └── slurm/                # A6000 服务器的提交脚本（如果服务器用 SLURM）
├── notes/                    # walkthrough、实验记录（markdown，提交到 git）
├── tests/                    # 指标的单元测试
├── data/                     # gitignore
└── outputs/                  # gitignore
```

如果 submodule 在服务器上不方便，退而求其次：把 dino_wm 作为 pip 可安装的依赖（`pip install -e third_party/dino_wm`），但仍然不要把它的源码拷进我们的包里改。确需修改 dino_wm 内部时，用 monkey-patch 或子类覆盖，并在 `notes/dino_wm_patches.md` 记录每处改动及原因。

**.gitignore 必须包含**（第一次 commit 之前就写好，避免误传大文件）：
```
# data & outputs
data/
outputs/
checkpoints/
*.ckpt
*.pt
*.pth
*.safetensors
*.npz
*.h5
*.hdf5
*.zarr/

# experiment tracking
wandb/
runs/
tensorboard/
mlruns/
*.log

# hydra
outputs/
multirun/
.hydra/

# python
__pycache__/
*.py[cod]
*.egg-info/
.eggs/
build/
dist/
.venv/
venv/
.ipynb_checkpoints/

# editor / os
.vscode/
.idea/
.DS_Store
Thumbs.db

# secrets
.env
*.key
wandb_api_key*

# large plots / videos (keep small pngs for notes if needed)
*.mp4
*.gif
```
生成的图表若要留档，只提交小尺寸 png 到 `notes/figures/`，大批量图表留在 `outputs/`。

**数据与模型文件**：数据、checkpoint、wandb 日志一律不进 git。两台机器各自运行 `scripts/download_data.sh` 获取数据；checkpoint 需要共享时走 wandb artifacts 或服务器共享目录，不走 git。注意 GitHub 单文件 100MB 硬限制，别指望 git-lfs。

**路径不要硬编码**：数据根目录、输出根目录通过 config 或环境变量（如 `RSWM_DATA_DIR`, `RSWM_OUTPUT_DIR`）指定，两台机器各自设置。提供 `.env.example`。

**环境可复现**：`environment.yaml` 锁定 python / torch / cuda 版本。5090 需要支持 Blackwell 的 PyTorch 版本（CUDA 12.8+），A6000 不需要；确认选定的 torch 版本在两张卡上都能用，写进 README。

**分支与提交流程**：
- `main` 保持可运行；功能在分支上做（`feat/multistep-unroll`, `feat/eval-metrics`, `exp/pusht-axis1` 等），通过 PR 合并，哪怕只是自己 review 一下 diff。
- commit 信息写清楚做了什么；实验相关的改动在 commit 或 PR 里附上对应的 wandb run 链接。
- 两人分工建议：一人负责评估框架 + E1 encoder，一人负责训练目标 T1–T3；接口（latent 形状、checkpoint 格式、metrics 函数签名）先在 `notes/interfaces.md` 里约定好再各自开工。
- 用 GitHub Issues 或 `notes/TODO.md` 跟踪第 6 节的任务清单。

**实验记录**：每个实验变体的结果写入 `notes/experiments.md`（日期、config 名、wandb 链接、关键数字、结论）。这是最后写报告的素材，也是两人同步进度的地方。

### 7.2 代码规范

- 用 Hydra/YAML 配置（dino_wm 已用 Hydra，沿用）。每个实验变体 = 一个 config，不要用硬编码分支。
- 实验追踪用 wandb（团队共享一个 project），记录 config、seed、git commit hash、训练曲线、评估指标。
- 所有随机性可控：seed 固定并记录。
- 评估脚本必须能独立于训练运行：输入 checkpoint 路径，输出指标 JSON + 图。
- checkpoint、日志、图表存到 `outputs/<env>/<encoder>/<objective>/<seed>/`。
- 代码先在 PointMaze 小数据子集上跑通（几分钟），再上 Push-T 全量。提供一个 `configs/experiment/smoke_test.yaml`，任何人改完代码都先跑它。
- 指标函数要有单元测试（如：完美预测时误差为 0；repeat-last-frame 的 psnr_gain 为 0）。

---

## 8. 关键参考

- DINO-WM, arXiv:2411.04983 — 骨架、数据、规划器
- DreamerV3, Hafner et al. 2023 — 主流 latent world model 参照
- Closing the Train-Test Gap in World Models for Gradient-Based Planning, arXiv:2512.09929 — 扰动注入对比方法；同样用 DINO-WM 数据
- Back to the Features: DINO as a Foundation for Video World Models, arXiv:2507.19468 — 同样用 DINO-WM 数据做动作条件预测
- MMBench2 (Hansen et al., 2026) — rollout PSNR gain、action sensitivity、hallucination 评估协议
- Srivastava et al. 2015 (Moving MNIST) — 原 proposal 数据，已弃用为主数据

---

## 9. 待定决策（实现时遇到再定，先按默认值走）

- T2 一致性损失中第二支 context 用真实 latent 还是预测 latent：默认先用真实 latent（更稳），再试预测。
- E1 encoder 输出形状：默认模仿 DINOv2 的 patch 网格（如 16×16×E），避免改 predictor。
- 训练预算：默认与原版相同的 epoch 数；若多步 unroll 显著更慢，改为相同 wall-clock 并注明。
- LPIPS 骨架：默认 AlexNet。
- 发散阈值倍数 c：默认 5，同时报告 3 和 10。
