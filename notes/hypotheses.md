# Hypotheses (plan of 2026-11-11; verdicts are written back here as results arrive)

判定标准：A 优于 B 需同时满足 (1) h20 探针位置误差更低，(2) 动作敏感度 h20 ≥ 0.3，(3) 发散步数（c = 5，τ 取 T0）不更早。
E0 与 E2 之间不比 latent 误差绝对值（latent 空间不同），只比探针位置误差、动作敏感度、发散步。
每个 run 报 epoch 10 的四个数（h20 位置误差、动作敏感度 h20、发散步 c=5、相对残差范数 ‖Δ‖/‖z_dino‖，后者仅 E2）；
多 seed 报均值 ± 标准差。数据截止 2026-11-17 12:00 UTC，之后的结果标 pending，未训完的 run 用 epoch 3 作初步结果并注明。

| ID | 假设 | 比较 | 状态 | 依据 |
|---|---|---|---|---|
| H1 | 误差累积存在且随训练不足加剧 | E0+T0 vs 作者 checkpoint | **已验证**（11-17 用场景级 eval 集 + copy-last 基线复核） | 旧证据：T0 (3 seeds, e10) h20 位置误差 78 ± 30 px，作者模型 12 px；c=5 发散步 9.0 vs 13.4（experiments.md 2026-11-09/11）。**新证据（RQ1，eval_tables 末节）**：场景级 h20 集（108 个场景 × 2 次重放 = 216 条轨迹，seed 先平均再按轨迹配对，按场景 bootstrap）上 T0 − 作者 = +42 px [+35, +49]（h20）、+33 px [+29, +38]（h10）；latent MSE / copy-last 比值 T0 0.59 → 0.68 vs 作者 0.22 → 0.40（h10 → h20）；作者模型在 94 %（latent）/ 97 %（位置）的轨迹上整个 horizon 都优于 copy-last 基线，T0 为 71 % / 85 %。**旧发散步指标作废**：所有 run 都在第 9 步越过 τ，是因为旧 held-out 集的 50 条轨迹是同一场景（scene 29）的重放，T 块在第 8 步开始运动；该指标反映数据而非模型（experiments.md 2026-11-17 step 1）。误差随步数的形状（作者模型，Push-T）：接触开始前后超线性，之后近似线性增长、到 h40 仍未平台（latent 比值 0.61，skill horizon never 86 %） |
| H2 | 多步训练减少长程误差累积 | E0+T1 vs E0+T0 | **不成立**：多步 MSE 目标在不确定的长程未来上收敛到均值预测，表现为动作不敏感 | T1 s0 (e10) h20 位置误差 104 px vs T0 78 ± 30，动作敏感度 0.088（< 0.3），h1 位置误差 31.6 px = 3.8 × T0，两条塌缩判据都触发；发散步 9.0 持平。实现已排错（2026-11-13，experiments.md）：K=1 与 T0 逐步 bit 级一致、动作/目标对齐有单元测试；训练中 T1 的 step-1 损失恒为 T0 的 1.8 倍，step 2–10 平坦（diag_unroll.png） |
| H3 | 原版一致性在冻结表征上塌缩 | E0+T2 | **已验证** | T2 (3 seeds, e10) 动作敏感度 0.007 ± 0.004，h1 位置误差 29–40 px（T0: 8 px），h20 144 ± 4 px（experiments.md 2026-11-11/13） |
| H4 | 修复后的一致性不塌缩但不优于多步 | E0+T2-v2 vs E0+T1 | **不成立**（1 seed） | E0+T2-v2 s0 仍塌缩：e10 h20 156 px（T1 104，T2 144 ± 4），动作敏感度 0.009，h1 位置误差 30 px = 3.7 × T0，e3 已是 32 px；λ 0.1 + 预热 + 只对后段加一致性都没能阻止塌缩。训练期监控（valid 划分，h10）从 epoch 2 起一直在 0.34–0.48，没看出塌缩——监控划分的动作敏感度不可信（experiments.md 2026-11-14） |
| H5 | 仅让表征可训练不改变误差累积；残差 < 10 % | E2+T0 vs E0+T0 | **成立**（3 seeds，弱） | E2+T0 (e10) h20 107 ± 3 px vs E0+T0 78 ± 30（三个 seed 106/110/103 vs 44/90/101）：没有减少误差累积，甚至略差，差值在 T0 的 seed 离散之内；发散步 9.0 持平；残差 2.6 ± 0.1 %（< 10 % 成立）；h1 7.5–10.3 px 与 T0 持平。动作敏感度 0.049 ± 0.010（T0 0.82 ± 0.83，该指标 seed 间极不稳定，valid 划分上两者相同 0.66 vs 0.68）。按判定规则 E0+T0 "胜" E2+T0（h20 更低），但只是 seed 离散范围内的差距。动作敏感度随 horizon（fig6，eval_tables 末节）：valid 上两者整条曲线重合（h20 0.99 ± 0.10 vs 1.00 ± 0.13），held-out 上 E2 平在 0.05 而 E0 被发散轨迹推到 > 1——held-out 的该指标不能区分两者（experiments.md 2026-11-17） |
| H5b | 多步训练在可训练表征上的收益与冻结表征相近 | (E2+T1 − E2+T0) vs (E0+T1 − E0+T0) | **无数据** | T1 门判定 T1 塌缩（2026-11-13），GPU 4 的第二个 E2 run 改为 E2+T3 s0 → 数据归 H7；H5b 不再有 run |
| H6 | **核心**：一致性目标训练表征减少误差累积；残差更大；提升幅度大于 E0 上 T2-v2 vs T1 | E2+T2-v2 vs E2+T1 | **无数据** | T2-v2 门判定 E0+T2-v2 e3 塌缩（2026-11-14 16:05），GPU 5 的 E2 run 换成 E2+T3 s0——它已在 GPU 4 训完，链直接跳过；E2+T2-v2 和 E2+T1 都没有训练。防塌缩的多步/一致性目标是下一步（presentation_outline §6） |
| H6b | 表征本身变好（与共训预测器解耦） | 迁移测试(E2 编码器, 新 T0 预测器) vs E0+T0 | 待定（1 seed 不支持） | 冻结 E2+T3 编码器 + 新 T0 预测器 s0 (e10) h20 86 px vs E0+T0 78 ± 30（在 T0 三个 seed 44/90/101 的范围内），与共训的 E2+T3 本身（87 px）一样；h1 6.6 px 与 T0 持平，动作敏感度 0.042（该指标不稳定）。表征没有变好也没有变坏——残差 3.2 % 的旁路几乎没改动表征。GPU 5 的第二个迁移测试与之完全相同（同一编码器、同一 seed），链跳过 |
| H7 | （可选）噪声目标训练表征 | E2+T3 vs E0+T3 | **不成立**（E2 3 seeds，E0+T3 1 seed） | E2+T3 (e10) h20 98 ± 12 px（87/99/110）vs E0+T3 s0 45 px；动作敏感度 0.27 ± 0.20（0.38/0.39/0.034）vs 0.17；发散步 9.0 持平；残差 3.1 %。噪声在 E2 上只把 107 → 98 px，在 E0 上是 78 → 45（1 seed）。与 H5 同向：可训练旁路没有减少误差累积。E0+T3 只有 1 seed 是这一行最大的不确定（experiments.md 2026-11-17） |


**注（2026-11-17，RQ1）**：表中 "发散步 c=5" 一栏不再作为判据——它由旧 eval 集的单一场景决定（见 H1），改用 copy-last-frame 基线的 skill_horizon 与配对 Δ（eval_tables.md 末节）。在场景级集上 T3 ≈ T0（−2.8 px [−8.8, +3.1]），E2+T0 − T0 = +4.6 px [+0.7, +8.4]，E2+T3 − T3 = −1.7 px [−7.5, +4.2]；H2/H3/H4 的塌缩结论不变（T1/T2/T2-v2 在 h10 和 h20 都显著差于 T0，CI 不含 0）。


**主实验（2026-11-18，E0-T0 vs E2-T0，全量 train split 32 920 步，valid 21 场景滑动起点，场景级 CI，单 seed；eval_tables 末节）**：H5 的最终判定——可训练旁路（ρ = 0.1，残差 0.056）**没有**减少误差累积：最终 checkpoint 上 Δ(E2 − E0) 位置误差 h5 +2.6 px [+1.8, +3.3]、h10 +7.5 [+4.6, +10.7]、h20 +14.8 [+6.8, +23.1]，latent/copy-last 比值 h10 +0.08 [+0.03, +0.12]；h1 略好（−0.4 px）。训练中途（1/3、2/3）E2 曾领先（h10 −8.5、−4.5 px），最后三分之一反而退步而 E0 继续进步——表征在训练中持续移动导致预测目标漂移是最可能的解释，但只有一个 seed，无法与 run 间差异区分。未塌缩（latent 方差 0.419，动作敏感度 h10 0.90 vs E0 0.96）。H5 成立（表征可训练不减少误差累积），且比之前的 10 场景子集结论更稳。

## 自动门（队列中的分岔，不等人工确认；判定写入 experiments.md）
- **T1 门**（GPU 4，决定第二个 E2 run）：T1 s0 的 epoch-10 评估满足 动作敏感度 h20 ≥ 0.3 且 h1 位置误差 ≤ 2 × T0 → "T1 未塌缩" → E2+T1；否则 E2+T3 s0，迁移测试改用 E2+T3 编码器。
- **T2-v2 门**（GPU 5）：E0+T2-v2 s0 的 epoch-3 评估若疑似塌缩（动作敏感度 h20 < 0.3 或 h1 位置误差 > 2 × T0）→ 后续 E2+T2-v2 换成 E2+T3 s0，迁移测试改用 E2+T3 编码器。
- 不早停；疑似塌缩只标记（`<eval_dir>/collapse_check.json` + experiments.md 一行）。

**主实验续跑到 1 个完整 epoch（2026-11-19，61 929 步，同一流水线，单 seed；eval_tables 末节）**：H5 判定不变。最终 checkpoint 上 Δ(E2 − E0) h5 +3.9 px [+2.8, +5.1]、h10 +6.5 [+3.0, +10.3]、h20 +14.2 [+2.4, +26.7]，但该 checkpoint 恰在 E2 的一次训练 loss 尖峰之后（残差 0.20，验证 loss 0.096），对 E2 偏不利；续跑段 9 个 checkpoint 的 Δ h10 均值 +1.1 px（5 负 3 正），相邻 checkpoint 之间的摆动大于两者之差且两者同涨同落。32 920 步时读出的"E2 最后三分之一退步"是波动，不是趋势。结论：可训练旁路不减少误差累积、也不明显增加；它的训练不如冻结编码器稳定（14 次 loss 尖峰 vs 0），表征逐渐向冻结特征靠拢（残差 0.076 → 0.04–0.05，latent 方差 0.434 → 0.407）。

**2×2 完整结果（2026-11-20，E0/E2 × T0/T3 各 1 epoch，预注册主指标 = 最后 5 档 h10 均值，两层 bootstrap，单 seed；eval_tables 末节）**：H5（表征可训练不改变误差累积）在 T0 下成立（E2 − E0 | T0 = −0.6 px [−4.1, +3.6]），但在 T3 下**不成立**：E2+T3 比 E0+T3 低 6.0 px [2.2, 9.6]，交互 −5.5 px [−9.9, −0.6]。H7（噪声目标训练表征）改判：E2+T3 是四格中最好的（18.8 px vs E2+T0 26.0，T3 − T0 | E2 = −7.2 [−13.7, −0.9]），与 11-17 子集（10 场景）上的"不成立"相反——旧结论是训练数据多样性不足导致的。T3 对 E0 的效果（RQ2）：单档上 −1.7 px [−7.3, +3.6] 不显著，权重平均后 −4.0 [−7.5, −1.5]（h10）、−13.1 [−24.1, −4.4]（h20），E0+T3 avg5 = 8.9 / 13.6 px 为全部模型最好。权重平均对 E2+T0 不适用（平均 encoder 残差 0.52）。

**Push-T 规划的单档摆动（2026-11-21，预先写好的判读规则，G/H 启动前记录）**：A–F 中 F（E0+T3 step61929）规划成功率 0.78 明显低于其 avg5（B 0.94）和 E（E0+T0 step61929，0.90）。补两个单档臂：G = E0+T0 step52720（最后 5 档里 h10 最差的一档，38.7 px），H = E0+T3 step59320（倒数第二档，h10 21.8 px）。判读规则（最终迭代成功率，50 个目标，±7 pt 分辨率）：
(i) H ≈ 0.78 且 G ≈ 0.90 → T3 单档规划偏弱是系统性的，avg5 修复；
(ii) H ≈ 0.92 且 G ≈ 0.90 → F 是单次坏档，单档规划会摆动，T0/T3 皆可能；
(iii) G ≤ 0.80 → 单档规划摆动与 T3 无关，avg5 对 T0 和 T3 都需要。
跑完按此规则判一次，写明落在哪一种。
**判定（2026-11-22，G/H 跑完）**：G = 0.46 [0.33, 0.60]，H = 0.92 [0.81, 0.97] → 落在 **(iii)**：单档规划的摆动与 T3 无关（T0 的次档比 T3 的最差单档还低 0.32），avg5 对 T0 和 T3 都需要。附带：H（T3 倒数第二档）与 B（T3 avg5）只差 1 个目标，F 的 0.78 是单次坏档（情况 (ii) 的那一半也成立）；G − E = −0.44 是 8 臂里最大的差值，而两档的 h10 误差只差 12 px。

## 权重平均的窗口检查（预先判读，写于 2026-11-23 19:37 UTC，跑之前）
分支 `exp/planning-curve`（接 278ca6d）。E0+T0 `0_full33k` 另做四个窗口平均（`rswm.eval.avg_ckpt`，与 avg5 同一算法）：W1 = 36220/39520/42820/46120/49420，W2 = 56020/59320/61929，W3 = 36220 … 61929（八档），W4 = 39520/46120/52720/59320；E0+T3 `0_full1ep` 做 W1、W2。每个平均走 steps 流水线（`scripts/server/e0e2_chain.sh eval`：valid、stride 10、horizon 20、探针 probes/pusht_e0_n1600），得到 h1/h5/h10/h20 探针位置误差（场景均值，场景 bootstrap 95% CI），与各自成员的单档数和现有 avg5 并排，加两列"平均 − 成员最小值""平均 − 成员中位数"。
判读（主指标 h10，场景均值；h5/h20 同列只记录）：
- 所有窗口（六个）的平均都低于其成员最小值 → "平均收益与窗口无关"；
- 任一窗口高于其成员中位数 → "窗口依赖"；
- 其余（有窗口介于成员最小值和中位数之间，且没有窗口高于中位数）→ 逐个写明，不归类。
触发规则：若 E0+T0 W1 的 h10 低于其成员最小值（28.7 px 是 49420；成员最小值取五档里最小者），则对 W1 跑规划臂 L（协议与 A 完全相同：plan_pusht.yaml 默认、seed 99、50 目标、max_iter 3、mem_gib 46），排在全部其他任务之后；否则不跑并写明原因。
**判定（2026-11-23 19:46 UTC，六个窗口跑完）**：h10 场景均值（px）：E0+T0 W1 13.1（成员最小 23.6 @42820，中位 25.5）、W2 14.1（19.0 @61929，19.8）、W3 13.2（19.0，25.5）、W4 15.1（24.9 @39520，26.0）；E0+T3 W1 11.9（17.3 @46120，25.8）、W2 14.0（17.5 @61929，19.1）。六个窗口在 h10 都低于其成员最小值（差 −3.4 … −10.5），没有窗口高于其成员中位数 → **"平均收益与窗口无关"**。h5、h20 同样六个全低于最小值；h1 差在 −0.0 … −0.2 px 内（W3、W4 与最小成员几乎相等）。
触发规则：E0+T0 W1 的 h10 13.1 < 成员最小值 23.6 → **触发规划臂 L**（avgW1，协议同 A），排在第二、三部分全部任务之后。
**L 的结果（2026-11-24 12:40 UTC，L 跑完；预先未对 L 写判读规则，以下只记录数并与已有臂并排）**：L E0+T0 avgW1 iter 0/1/2 累计 0.92 / 0.94 / 0.94 [0.84, 0.98]（47/50），GPU 7，6.89 h，rc 0。L − A avg5 = +0.02 [+0.00, +0.06]（1 / 0 / 46）；L − I 49420（W1 唯一跑过规划的成员）= +0.28 [+0.14, +0.42]（16 / 2 / 31）；L − E 61929 = +0.04 [−0.04, +0.14]；L 与 B E0+T3 avg5 逐目标完全相同。读法：只含 ≤ 49 420 步五档的平均，规划与晚期 avg5、最终档、作者 checkpoint 处于同一水平（差 ≤ 2 个目标），与探针侧"平均收益与窗口无关"一致；不构成 avgW1 优于 avg5 的证据（50 目标、单 seed）。

## 视觉干扰适配：e2pred 臂（预先判读，写于 2026-11-22 21:55 UTC，跑之前）
e2pred = 与 lora 同构的 DualDinoLoRA，只是训练信号换成冻结官方 predictor 的一步预测损失（不用干净特征）。PushT 六任务、fp32 规划、
seed 0 和 seed 1 分开判，看 static_t / texture / composed 三个条件的平均最终重合度（百分点）：
- e2pred 与 lora 的差在 ±5 个点内 → "预测损失足以驱动抗干扰适配"；
- e2pred 接近 frozen（|e2pred − frozen| ≤ 3 个点）→ "需要干净监督"；
- e2pred 低于 frozen 5 个点以上 → "被预测损失带偏"。
其余情况（例如 e2pred 高于 lora 5 个点以上，或在 frozen 与 lora 之间）按条件逐个写明，不归入上面三类。跑完对号，一次判定。
附带观察项（不参与判定）：训练期相对残差、塌缩检查（帧间方差比 < 0.5 标红）、验证集"干扰输入 → 干净特征" MSE 是否下降。

**判定（2026-11-23 00:15 UTC，跑完）**：按上面的规则逐格看 e2pred − lora 与 e2pred − frozen（百分点）：
seed 0：static_t +5.02 / −10.57、texture −5.31 / −12.39、composed −11.69 / −12.61；seed 1：static_t −5.14 / −16.96、texture −9.56 / −16.44、composed −11.20 / −11.13。
六格里五格 e2pred 低于 frozen 5 个点以上 → **"被预测损失带偏"**；剩下的一格（seed 0 static_t）e2pred 高于 frozen 5.0 个点、低于 lora 10.6 个点，介于两者之间，不属于三类中的任何一类。没有一格落入"预测损失足以驱动抗干扰适配"（±5 内）或"需要干净监督"（接近 frozen）。
附带观察：相似物干扰（不在判定条件内）两个 seed 的 e2pred 都是四臂最高（29.2 / 37.0 vs frozen 20.1，4/6 任务改善）；干净条件下 e2pred 也低于 frozen 6–7 个点；训练期残差 0.18、帧间方差比 0.86–0.88 未触发塌缩标红；验证集"干扰 → 干净特征" MSE 上升（1.13 → 1.27），即预测损失把特征推离了干净特征的方向。单 seed 六任务，逐任务差的符号在条件内不一致（例如 static_t seed 0 一个任务 +62.3）。

## 探针：干扰对信息的破坏与适配器的修复（预先判读，写于 2026-11-23 03:52 UTC，跑之前）
分支 `exp/visual-bench-probe`。特征 = 适配后进入 predictor 的 z（196 × 384，与 visual_bench 规划一致），PushT valid 21 场景，位置误差 px（512 px 世界坐标）。
协议 A = 主线干净探针 `probes/pusht_e0_n1600` 不重训直接套用；协议 B = 每个 臂 × 条件 在自己的训练帧特征（主线 n* = 1600 轨迹）上重拟。
臂：frozen、head/lora/e2pred × training seed 0/1。规则（跑完一次对号）：
- 协议 B 下某条件的 frozen 底线超过 clean 底线的 2 倍（约 6 px）→ "干扰破坏了信息"；
- 协议 A 下 head / lora 相对 frozen 同条件降 30 % 以上 → "拉回干净空间"；e2pred 升高、或变化在 ±10 % 内 → "未拉回"（e2pred 降低超过 10 % 不在规则内，逐条写明）；
- 探针误差（valid）对 visual_bench_e2 最终重合度的散点（每点 = 臂 × 条件 × seed，frozen 每条件一点）：Spearman ρ 的点 bootstrap 95 % CI 不含 0 且 |ρ| > 0.5 → "探针误差预测规划"。
附带记录项（不判读）：e2pred 在相似物条件下两种协议的探针误差；留出 20 场景的同一组数。

**判定（2026-11-23 05:00 UTC，跑完）**：
- 协议 B 底线规则：static_t 6.21 px（2.05 × clean 3.04）和 composed 7.03 px（2.32×）超过 2 倍 → "干扰破坏了信息"；moving_t 6.03 px（1.99×）、clutter 4.55（1.50×）、texture 3.31（1.09×）、blur 2.95（0.97×）未超过。
- 协议 A 拉回规则：head / lora 在任何干扰条件下相对 frozen 都没有降 30 % 以上（最大 head_s0 clutter −24.0 %、head_s1 composed −19.1 %；static_t / moving_t / texture 在 ±3 % 内，lora texture +8 / +11 %）→ 没有一格达到"拉回干净空间"。e2pred 在 static_t / moving_t / texture / blur 相对 frozen 升高（+6.6 … +31.3 %），composed 在 ±10 % 内（−0.7 / +1.1 %）→ "未拉回"；clutter −7.3 / −6.4 %，在 ±10 % 内 → "未拉回"。
- 散点规则：协议 A ρ = −0.758 [−0.882, −0.560]，CI 不含 0 且 |ρ| > 0.5 → "探针误差预测规划"；协议 B ρ = −0.399 [−0.618, −0.115]，|ρ| ≤ 0.5 → 不满足。
附带：协议 B 下同一条件七个臂的误差差 < 0.3 px；e2pred 在 clean 的协议 A 误差 5.3 / 5.2 px（frozen 3.15），即它把干净帧的特征也移出了干净探针可读的空间。

## random_t 条件与重训（预先判读，写于 2026-11-23 05:20 UTC，跑之前）
分支 `exp/visual-bench-random`。random_t = static/moving T 的同一遮挡物，中心按高斯随机游走移动（每个 env 步一步，边界反射，σ 取"一个 frameskip 内位移的标准差 = 强度 strong 遮挡物尺寸的一半"），每个 episode 的 RNG 由 (task id, task seed) 派生，训练窗口内沿同一游走。
适配器训练混合 = 原五种 + random_t（等比例），head / lora / e2pred 用 training seed 0 和 1 各重训一次（配置 `configs/experiment/visual_bench_random_s{0,1}.yaml`，其余与 visual_bench_e2 相同，fp32 规划）；八个条件全部重新评估。
规则（random_t 条件，6 任务平均最终重合度，百分点，两个 seed 分别看）：
- e2pred − frozen 两个 seed 都 ≥ −3 → "预测损失能去掉不可预测干扰"；
- 两个 seed 都 ≤ −5 → "容量不足或预测损失仍以压缩为主"；
- 一正一负 → "未定"；其余组合（例如一个在 (−5, −3) 内）逐个写明，不归类。
前提检查：静态条件（static_t / texture / composed）的 e2pred 仍低于 frozen（两个 seed）；若不成立，整个解释不成立，要写出来。跑完对号，一次判定。
附带记录：训练期 e2pred 的预测损失、相对残差、帧间方差比；原六条件与 visual_bench_e2 同 seed 的并排（唯一差异来源 = 训练混合改变）。

### random_t 对号（写于 2026-11-23 09:10 UTC，跑完后一次判定）
random_t 条件 e2pred − frozen（6 任务平均，百分点）：seed 0 **−2.11**（改善 2/6 任务），seed 1 **−4.92**（1/6）。
- 两个 seed 都 ≥ −3？否（seed 1 为 −4.92）。两个 seed 都 ≤ −5？否（seed 0 为 −2.11，seed 1 为 −4.92）。一正一负？否（都为负）。
- 落入"其余组合"：seed 0 在 ≥ −3 内，seed 1 在 (−5, −3) 内。按规则不归类，逐个写明如上；两个 seed 的 e2pred 均低于 frozen，但幅度都小于 random_t 以外多数条件的 e2pred−frozen（移动 T −13.1 / −11.7、模糊 −14.5 / −12.2、组合 −12.9 / −18.0）。e2pred − lora 在 random_t 上 seed 0 +1.83、seed 1 −2.96，一正一负。
- 前提检查（静态条件 e2pred 仍低于 frozen，两个 seed）：texture −6.18 / −9.00，composed −12.86 / −18.01 成立；static_t seed 1 −3.67 成立，**seed 0 为 +0.04（4/6 任务 e2pred 高于 frozen），不低于 frozen**。前提在 seed 0 的 static_t 上不成立，按预先规则，"预测损失去掉不可预测干扰"的整套解释在本次数据上不成立；static_t 的 e2pred 在 e2（seed 0 +5.02 / seed 1 −5.14）和本次（+0.04 / −3.67）都跨 seed 变号。
- 附带：与 e2 并排，random_t 进训练混合后 head / lora / e2pred 在原六条件的变化在 −14.25（lora 静态 T seed 0）到 +9.56（lora 组合 seed 1）之间，多数单元 |差| < 3，方向跨 seed 不一致；frozen 逐次相同。

## 预测器侧适应 predft / joint（预先判读，写于 2026-11-23 19:48 UTC，跑之前）
分支 `exp/visual-bench-predft`（自 exp/visual-bench-random 2579002）。配置 `configs/experiment/visual_bench_predft_s{0,1}.yaml`：与 visual_bench_random 相同的任务（task_seed 14800000）、layout、8 个条件、训练混合（clean / static_t / clutter / texture / blur / random_t 等比例）、batch 索引流、fp32 规划；arms 只有 predft、joint；frozen / head / lora / e2pred 的数直接引用 outputs/visual_bench_random_s{0,1}/results.json（同任务、同训练 seed、同精度，不重跑）。
- predft：编码器与 tail 冻结（特征不变）；预测器 Dynamics.f 每个 block 的 to_qkv 的 Q、V 加 rank 4 LoRA（68 544 参数），所有 LayerNorm 仿射参数可训（10 504），共 79 048 可训参数；损失 = rswm.pilot.prediction_loss（teacher-forced 一步），输入 = 训练混合的干扰 4 帧窗口，目标 = 冻结编码器的下一帧特征；400 步、batch 8、lr 3e-4、AdamW、wd 0.01，training_seed 0 / 1；每 100 步记训练损失、干净验证窗口（20 条验证轨迹 × 2 锚点 = 40 窗口）的预测损失，与冻结预测器在同一窗口的损失并排。
- joint：predft 的预测器 LoRA + e2pred 的编码器 DualDinoLoRA（rank 4、blend 0.1，12 288 参数）联合训练，损失 = 预测损失 + ρ‖z − z_frozen‖²/‖z_frozen‖²，ρ = 0.1，目标 = 适配后下一帧特征（detach），其余同 predft；记录相对残差和帧间方差比。
- 另对 joint 的特征跑探针协议 A（主线干净探针直接套用，valid，7 个原条件），与 frozen、e2pred 的协议 A 数并排（e2pred 用 visual_bench_random 的权重，frozen 同时重算以对账 visual_bench_probe 的数）。
判读（PushT 6 任务平均最终重合度，百分点，两个 seed 分别看）：
- predft − frozen 在 static_t / texture / composed 两个 seed 都 ≥ +5 → "预测器侧适应有效且无需干净监督"；都在 ±5 内 → "无效"；都 ≤ −5 → "有害"；其余逐格写明。
- predft 在 clean 两个 seed 都 ≥ −3 → "无退化"。
- joint − predft 在 static_t / texture / composed 两个 seed 都在 ±5 内 → "编码器旁路在联合训练下无增益"（理论预测）；都 ≥ +5 → "旁路有增益，理论错误"；都 ≤ −5 → "旁路有害"；其余逐格写明。
- predft 与 head、lora 逐条件比较只记录不判定。

**判定（2026-11-24 04:28 UTC，跑完；summarize 用宽容任务比较完成，见 visual_benchmark.md 末节）**：
- predft − frozen（百分点，seed 0 / seed 1）：static_t −11.85 / −16.36，texture −25.25 / −32.93，composed −30.30 / −30.88 → 三个条件两个 seed 都 ≤ −5 → **"有害"**。其余格：clean −2.25 / −3.37，moving_t −25.46 / −24.92，clutter +4.53 / −0.10，blur −35.41 / −34.37，random_t −8.23 / −2.69。
- predft 在 clean：seed 0 −2.25（≥ −3），seed 1 −3.37（< −3）→ **不满足"无退化"**。
- joint − predft：static_t −1.45 / −0.64，texture +0.22 / +2.78，composed +1.43 / +1.26 → 三个条件两个 seed 都在 ±5 内 → **"编码器旁路在联合训练下无增益"**（理论预测成立）。其余格：clean +0.91 / −3.38，moving_t +8.34 / +2.62，clutter +2.02 / +12.03，blur −0.44 / +0.21，random_t +7.20 / +4.24。
- 只记录：predft − head 在 static_t / texture / composed 为 −21.6 / −43.0 / −37.8（seed 0）、−18.9 / −51.1 / −40.8（seed 1）；predft − lora 为 −13.2 / −31.5 / −31.0、−21.1 / −39.3 / −40.4。
- 旁注（不是预注册规则）：predft 的干净验证预测损失 0.0717 高于冻结预测器的 0.0603（两 seed 相同），训练中几乎不下降；干扰 batch 上比冻结低 46 %。下一步的诊断臂 predft_lowlr（lr 3e-5、100 步）在第三部分预注册。

## 可修版 random_t（random_t_mild；预先判读，写于 2026-11-23 20:05 UTC，跑之前）
分支 `exp/visual-bench-predft`（第二部分之后）。新条件 random_t_mild = random_t 的随机游走 σ 减半（每个 env 步 N(0, (σ/2)²)，边界反射、每 episode 真随机、跨帧延续，其余与 random_t 相同）。配置 `configs/experiment/visual_bench_random_mild_s{0,1}.yaml`：只跑 clean 和 random_t_mild 两个条件；臂 frozen、head、lora、e2pred、predft 全部重训，训练混合只含 clean 和 random_t_mild（等比例），训练步数 1600（其他超参不变：batch 8、lr 3e-4、AdamW、wd 0.01、ρ 0.1），training_seed 0 和 1；任务、layout、规划器、fp32 与 visual_bench_random 相同。输出 outputs/visual_bench_random_mild_s{0,1}。
判读（random_t_mild 条件，6 任务平均最终重合度，百分点，两个 seed 分别看）：
- head − frozen 或 lora − frozen 两个 seed 都 ≥ +5 → "条件可区分"；此时 e2pred − frozen 两个 seed 都 ≥ −3 → "预测损失对不可预测干扰的正面预测成立"，都 ≤ −5 → "正面预测否定"，其余逐个写明；
- head 和 lora 都未达到"两个 seed 都 ≥ +5" → "条件仍不可区分，该方向关闭"，不对 e2pred 判定；
- predft 在此条件只记录，不判定。

**判定（2026-11-24 05:46 UTC，跑完）**：random_t_mild 条件（百分点，seed 0 / seed 1）：head − frozen +5.43 / +9.34（两个 seed 都 ≥ +5），lora − frozen +2.84 / −0.86（未达标）→ 由 head 判 **"条件可区分"**。此时 e2pred − frozen −5.25 / −9.59，两个 seed 都 ≤ −5 → **"正面预测否定"**（预测损失对不可预测但较温和的干扰并不给出 ≥ −3 的保持）。predft − frozen +3.61 / +1.20，只记录。旁注（非规则）：e2pred 在 clean 也掉了 −29.26 / −18.27，相对残差 0.357 / 0.367（1600 步），其 random_t_mild 的下降与 clean 的下降同源，不能只归于条件本身。

### 诊断臂 predft_lowlr（预先判读，写于 2026-11-24 04:29 UTC，跑之前；用户在第二部分判定"有害"后加入第三部分）
配置 `configs/experiment/visual_bench_predft_lowlr_s{0,1}.yaml`：与 visual_bench_predft_s{0,1} 完全相同（任务、layout、8 个条件、训练混合含 random_t、batch 流、rank 4 Q/V LoRA + LayerNorm、AdamW wd 0.01、batch 8、fp32），只把 lr 改为 3e-5、训练步数改为 100；arms 只有 predft（本臂名 predft_lowlr），training_seed 0 和 1；frozen / head / lora / e2pred 引用 outputs/visual_bench_random_s{0,1}，summarize 用宽容任务比较（scripts/visual_bench_summarize_predft.py）。输出 outputs/visual_bench_predft_lowlr_s{0,1}。记录 step 100 的干净验证预测损失与冻结预测器并排，以及与 visual_bench_predft 的 predft（lr 3e-4、400 步）的逐条件差（只记录）。
判读（static_t / texture / composed，6 任务平均最终重合度，百分点，两个 seed 分别看）：
- predft_lowlr − frozen 三个条件两个 seed 都 ≥ −5 → "predft 的损害来自更新幅度过大"；
- 三个条件两个 seed 都仍 ≤ −5 → "损害来自别的原因"；
- 其余逐格写明，不归类。

**判定（2026-11-24 05:22 UTC，跑完）**：predft_lowlr − frozen（百分点，seed 0 / seed 1）：static_t +1.72 / +2.93，texture +1.80 / +1.05，composed −9.04 / −6.57。static_t 与 texture 两个 seed 都 ≥ −5（损害消失），composed 两个 seed 都 ≤ −5（损害仍在，但从 predft 的 −30.30 / −30.88 缩到 −9.04 / −6.57）。两条整体规则都不满足 → 不归类，逐格写明：**static_t、texture 的损害来自更新幅度过大；composed 的损害在小更新下仍有约 1/4 残留，不能只归于更新幅度**。其余格：clean +4.40 / +5.82，moving_t −12.66 / −14.60，clutter −1.34 / +0.58，blur −1.92 / −1.09，random_t −3.80 / −9.63。干净验证预测损失 step 100：lowlr 0.0600 / 0.0600，冻结预测器 0.0603，predft（3e-4）0.0723 / 0.0725。

## bisimulation 臂（JEPA-Bisim 训练信号；预先判读，写于 2026-11-28 02:17 UTC，跑之前）
分支 `exp/visual-bench-bisim`（自 exp/visual-bench-predft 4b90e16，即用户给的 ada9c68 的改写后同内容提交）。配置 `configs/experiment/visual_bench_bisim_s{0,1}.yaml`：与 visual_bench_random / visual_bench_predft 相同的任务（task_seed 14800000）、layout、8 个条件、训练混合（clean / static_t / clutter / texture / blur / random_t 等比例）、batch 索引流（batch_seed 8361）、fp32 规划；arms 只有 bisim、bisim_norho；frozen / head / lora / e2pred 的数引用 outputs/visual_bench_random_s{0,1}，joint 的数引用 outputs/visual_bench_predft_s{0,1}（同任务、同训练 seed、同精度，不重跑；宽容任务比较 rswm/visual_bench_compare.py）。
- bisim：结构 = joint（编码器 DualDinoLoRA rank 4 blend 0.1 共 12 288 参数 + 预测器 Q/V LoRA rank 4 68 544 + LayerNorm 10 504，其余冻结）；损失 = 预测损失（teacher-forced，目标 = 适配后下一帧特征 detach，与 joint 相同）+ λ_bisim·[L_bisim + VC-Reg] + ρ‖z − z_frozen‖²/‖z_frozen‖²（ρ = 0.1）。L_bisim = mean_(b,t) (d(z_t, z'_t) − γ·d_T(T(z_t,a_t), T(z'_t,a'_t)))²，配对 = batch 8 条 + 记忆缓冲区（1000 条 detach 的历史窗口）抽 192 条合成 200 条后一次随机置换、只取 batch 行的损失（缓冲区不足 192 条前只在 batch 内置换）；距离先对 196 个 patch 取均值再算（d = smooth-L1 对 384 维求和，d_T = L2，对 3 个时间步取均方根）；γ = 0.99、λ_bisim = 1、VC-Reg = VICReg 式方差铰链（目标 0.5，ε 1e-4）+ 逐 patch 协方差项（系数 1），PCA 变体不启用（参考代码的配置里 PCAloss_epoch 2000 > epochs 100，从未切换）；T = 当前（LoRA 适配中的）预测器一步输出的 384 个特征通道，不 detach（代码里无 detach）。这些值与形式抄自参考代码（文件行号见 visual_benchmark.md 新小节与 rswm/bisim_loss.py 的文档串）；论文未给 γ、λ_bisim 的数值。
- bisim_norho：同上，去掉 ρ 残差惩罚。
- 两臂 400 步、batch 8、lr 3e-4、AdamW、wd 0.01，training_seed 0 / 1；每 100 步记预测损失、L_bisim、d(z,z')、γ·d_T、VC 两项、相对残差、帧间方差比（6 个条件）、验证集"干扰特征 → 干净特征" MSE、干净验证窗口预测损失（与冻结预测器并排）、记忆配对数；训练结束做与 e2pred 相同的塌缩检查（方差比 < 0.5 标红）。
- 评估：两臂 × 两 seed × 48 次 fp32 控制（8 条件 × 6 任务）；探针协议 A（干净探针直接套用，valid，7 个原条件）和协议 B（逐臂 × 条件重拟）对 bisim、bisim_norho、joint（predft 权重）、e2pred（random 权重）、frozen 同一作业并排（`rswm.visual_bench_probe fit_ab`，帧与探针实验逐位相同，sha256 核对）。
判读（PushT 6 任务平均最终重合度，百分点，两个 seed 分别看）：
- bisim − frozen 在 static_t / texture / composed 两个 seed 都 ≥ +5 → "bisim 信号足以驱动抗干扰适配，无需干净帧"；都在 ±5 内 → "无效"；都 ≤ −5 → "有害"；其余逐格写明。bisim_norho 同样判。
- bisim − joint 在 static_t / texture / composed 两个 seed 都 ≥ +5 → "bisim 项是与 joint 的关键差异"。
- 干净条件 bisim − frozen 两个 seed 都 ≥ −3 → "无退化"。
- bisim 与 head 逐条件比较只记录不判定；探针 A / B 只记录：看协议 A 下 static_t / texture 的误差相对 frozen 的变化（bisim 是否收缩了静态干扰方向）。
资源：GPU 2 不用，任何时刻最多两张卡（作业依赖链保证：两个 train 并行，shard 两两串行，探针作业排在最后），走 scripts/server/sched.py；冒烟（visual_bench_bisim_smoke：random_smoke 的任务、两条件、200 步）先通过。

**判定（2026-11-28 16:30 UTC，控制 04:19 UTC 跑完、探针 16:19 UTC 跑完）**：bisim − frozen（百分点，seed 0 / seed 1）：static_t −33.53 / −55.62，texture −28.02 / −25.79，composed −25.91 / −29.21，三个条件两个 seed 都 ≤ −5 → **bisim "有害"**；bisim_norho 与 bisim 的 96 次 control 逐任务差 ≤ 0.1 点，同样的数 → **bisim_norho "有害"**。bisim − joint：static_t −20.24 / −38.63，texture −2.99 / +4.35，composed +2.97 / +0.41 → 不满足两 seed ≥ +5，**不能说 bisim 项是与 joint 的关键差异**（texture / composed 与 joint 在 ±5 内，static_t 更差）。干净条件 bisim − frozen −52.99 / −64.48 → **不满足"无退化"**。只记录：bisim − head 8 个条件两 seed 全为负（−3.5 ～ −68.4）；协议 A 下 static_t / texture 误差相对 frozen +0.62 / +0.85、+1.17 / +1.67 px（joint +0.57 / +0.63、+0.89 / +1.11），没有收缩；协议 B 全条件在 ±0.2 px 内。
**附注（v1 的损失量级失配）**：本实现把 L_bisim 算在 196 × 384 的原特征空间上（d(z,z′) 对 384 维求和后 55–128，平方项 2×10³–1.2×10⁴），而预测损失 0.2–0.3；λ = 1 下 bisim 项是预测项的约 10⁴ 倍，训练实际上只在最小化 bisim 项，预测损失 0.29 → 3–4，干净验证预测损失 0.17 → 2.42 / 1.57（冻结 0.060）。参考代码在独立投影头（384 → 64 + LayerNorm）的潜变量上算距离，量级不可比。因此上面的"有害"判定只针对"λ = 1、原特征空间距离"这一实现，不构成对 bisim 信号本身的否定；修正版见下一节（exp/visual-bench-bisim-v2）。

## bisimulation 臂 v2（投影头 + λ 校准；预先判读，写于 2026-11-28 16:23 UTC，跑之前）
分支 `exp/visual-bench-bisim-v2`（自 exp/visual-bench-bisim e254cf8）。配置 `configs/experiment/visual_bench_bisim_v2_s{0,1}.yaml`：除 bisim 块外与 visual_bench_bisim_s{0,1} 逐项相同（task_seed 14800000、同 layout、8 个条件、同训练混合、batch_seed 8361、400 步、batch 8、lr 3e-4、AdamW wd 0.01、training_seed 0 / 1、fp32 规划）；frozen / head / lora / e2pred 引用 outputs/visual_bench_random_s{0,1}，joint 引用 outputs/visual_bench_predft_s{0,1}，v1 的 bisim / bisim_norho 引用 outputs/visual_bench_bisim_s{0,1}（同任务、同训练 seed、同精度，不重跑；宽容任务比较）。
与 v1 的全部差别（照参考代码 models/bisim.py:80-93、conf:61 的投影做法）：
- 独立投影头 BisimProjection = Linear(384, 64) + LayerNorm(64)（正交初始化、零偏置，24 768 参数），与编码器 LoRA、预测器 LoRA 同一优化器一起训练，只参与 bisim / VC 项，不参与预测损失，推理与控制评估不用（控制、探针只用 tail.pt 里的编码器 LoRA 与预测器 LoRA，与 v1 相同）。
- 距离只在投影输出上算，原 196 × 384 特征空间不再算距离：逐 token d(z,z′) = smooth-L1 对 64 维求和，d_T = √(mean_t Σ_d Δ²)（T 仍是当前适配中的预测器一步输出，不 detach，投影后比较）；L_bisim = mean over (batch 行, t, 196 patch) 的 (d − γ·d_T)²；配对方式（batch 8 + 记忆 192，一次置换，取 batch 行；记忆存 detach 的原特征，用时在 no_grad 下投影）、γ 0.99、VC-Reg（方差铰链目标 0.5 + 逐 patch 协方差项，系数 1，作用于投影后的 cat(z_src, z_tgt)，不乘 λ）与 v1 相同。
- 总损失 = 预测损失 + λ·L_bisim + VC + ρ‖z − z_frozen‖²/‖z_frozen‖²（bisim ρ 0.1；bisim_norho 无 ρ 项）。λ 在第 0 步更新前、对同一首个 batch（batch_seed 流的第一个索引）做一次 no_grad 前向求 λ = 预测损失 / L_bisim（两位有效数字），使第 0 步 λ·L_bisim / 预测损失 ≈ 1；两臂、两 seed 各自校准（同 seed 两臂的 batch 与初始化相同，λ 应相同），λ 与校准用的两项写入 training/*.json 的 lambda_calibration。每 50 步把 (预测损失, L_bisim, λ·L_bisim, 两项比值, VC, VC / 预测损失) 写进 ratio_trace。
其余（评估 96 次 fp32 control / seed、每 100 步诊断、塌缩检查）与 v1 相同。探针阶段跳过 frozen 臂，只对 bisim_v2 / bisim_norho_v2 × 两 seed 做协议 A / B（`fit_ab --arms`，帧缓存整文件读入内存，sha256 核对），frozen、joint、e2pred、v1 的两臂直接复用 outputs/visual_bench_probe（frozen）与 outputs/visual_bench_bisim_probe（其余），帧 sha256 须与两者一致。
判读（PushT 6 任务平均最终重合度，百分点，两个 seed 分别看；与 v1 的规则逐字相同）：
- bisim − frozen 在 static_t / texture / composed 两个 seed 都 ≥ +5 → "bisim 信号足以驱动抗干扰适配，无需干净帧"；都在 ±5 内 → "无效"；都 ≤ −5 → "有害"；其余逐格写明。bisim_norho 同样判。
- bisim − joint 在 static_t / texture / composed 两个 seed 都 ≥ +5 → "bisim 项是与 joint 的关键差异"。
- 干净条件 bisim − frozen 两个 seed 都 ≥ −3 → "无退化"。
- bisim 与 head 逐条件比较只记录不判定；探针 A / B 只记录：看协议 A 下 static_t / texture 的误差相对 frozen 的变化。
- 额外只记录（不判定）：v2 − v1 逐条件差；训练中 λ·L_bisim / 预测损失 的轨迹是否停在 1 附近（第 0 步按构造 ≈ 1，之后若比值漂到 > 10 或 < 0.1 写明）；干净验证预测损失 v2 / v1 / joint / 冻结并排。v1 的损失量级失配（原特征空间 L_bisim 10³–10⁴ 对预测损失 0.3，λ = 1）见上一节附注；v2 是对该失配的修正，不改变判读规则。
资源：GPU 2 不用，任何时刻最多两张卡（作业依赖链：冒烟 → s0 / s1 train 并行 → shard 两两串行 → 探针单卡），走 scripts/server/sched.py；冒烟（visual_bench_bisim_v2_smoke：random_smoke 的任务、两条件、200 步、两臂）先通过。任何一步失败：保留日志、停下报告，不改配置。

**判定（2026-11-28 23:45 UTC，控制 18:19 UTC 跑完；探针首次作业 22:33 UTC 因同卡他人进程占满显存 OOM，重试一次 2026-11-29 06:14 UTC 跑完，探针数附在段末）**：bisim v2 − frozen（百分点，seed 0 / seed 1）：static_t −20.36 / −13.67，texture −30.12 / −22.40，composed −28.66 / −29.35，两 seed 都 ≤ −5 → **bisim v2 "有害"**；bisim_norho v2 − frozen：−14.48 / −12.55，−26.08 / −27.75，−32.20 / −30.36 → **"有害"**。bisim v2 − joint：static_t −7.06 / +3.33，texture −5.10 / +7.75，composed +0.21 / +0.27 → 不满足两 seed ≥ +5，**不是关键差异**（bisim_norho v2 − joint：−1.19 / +4.45，−1.05 / +2.39，−3.33 / −0.74，全在 ±5 内）。干净 bisim v2 − frozen −4.95 / −1.97（seed 0 低于 −3）→ **不满足"无退化"**；bisim_norho v2 −5.31 / +1.42 → 不满足。只记录：bisim v2 − head 8 条件两 seed 全负；v2 − v1：clean +48.0 / +62.5，static_t +13.2 / +42.0，moving_t +9.9 / +46.6，random_t +7.3 / +27.4，texture −2.1 / +3.4，blur +1.9 / +1.8，composed −2.8 / −0.1；λ = 0.0056 / 0.0067，λ·L_bisim / 预测损失 每 50 步在 0.18–1.06（s0）、0.18–0.99（s1），没有漂出 [0.1, 10]；干净验证预测损失 step 400：v2 0.087 / 0.091，v1 2.422 / 1.574，joint 0.081，冻结 0.060。
**对 v1 量级失配的结论**：修正后 v1 相对 joint 的额外损害（干净 −52 / −58，static_t −20 / −39）消失，v2 与 joint 在 8 个条件上都在 ±12 内、三个判读条件在 ±8 内；剩下的相对 frozen 的损害与 joint 共有，不随 bisim 项的量级变化。
**探针（只记录，2026-11-29 06:30 UTC）**：协议 A 下 static_t / texture 相对 frozen：bisim v2 +0.48 / +0.39、+0.26 / +0.42 px（v1 +0.62 / +0.85、+1.17 / +1.67；joint +0.57 / +0.63、+0.89 / +1.11），仍为正，没有收缩静态干扰方向；clutter −1.49 / −1.27（joint +3.27 / +3.03）；协议 B 7 个条件两臂两 seed 全在 ±0.2 px 内。帧 sha256 与探针实验、v1 作业逐位相同。


## bisimulation 臂 v3（拆分学习率；预先判读，写于 2026-11-30 02:31 UTC，跑之前）
分支 `exp/visual-bench-bisim-v3`（自 exp/visual-bench-bisim-v2 af642c5）。动机：joint / bisim v2 相对 frozen 的损害与 predft 共有，来自预测器 LoRA 在 lr 3e-4 下被推离盆地（predft_lowlr：lr 3e-5、100 步消除了 static_t / texture / blur 上的损害，composed 仍 −9 / −7）；v2 的 bisim 项叠在这个有害底座上，无法判断自身效果。
配置 `configs/experiment/visual_bench_bisim_v3_s{0,1}.yaml`（冒烟 `_smoke`）：结构、步数（400）、batch 流（8361）、λ 校准方式、VC-Reg、训练混合、任务 / layout / 8 条件、seed 0 / 1、fp32 规划都与 visual_bench_bisim_v2 相同；只改优化器分组（两个 AdamW 参数组，wd 0.01）：预测器 Q/V LoRA + LayerNorm（79 048 参数）lr 3e-5（predictor_lr），编码器 DualDinoLoRA（12 288）+ 投影头（24 768，bisim 臂）lr 3e-4。三条臂：
- joint_split：无 bisim 项，损失 = 预测损失 + ρ 残差项（ρ 0.1）；底座对照。
- bisim_split：v2 的 bisim 项（投影头、token 均值、λ 第 0 步校准）+ VC + ρ 残差项（ρ 0.1）。
- bisim_split_norho：同上，无残差惩罚。
引用（宽容任务比较，不重跑）：frozen / head / lora / e2pred ← outputs/visual_bench_random_s{seed}；predft_lowlr ← outputs/visual_bench_predft_lowlr_s{seed}；joint ← outputs/visual_bench_predft_s{seed}；bisim / bisim_norho v2 ← outputs/visual_bench_bisim_v2_s{seed}。评估：三臂 × 两 seed × 48 次 fp32 控制（8 条件 × 6 任务）；探针只跑协议 A（`visual_bench_probe apply_a`，valid，7 个原条件，帧整文件读入，sha256 核对），frozen 复用 outputs/visual_bench_probe，v2 两臂复用 outputs/visual_bench_bisim_v2_probe_r2 的协议 A 部分。
判读（PushT 6 任务平均最终重合度，百分点，两个 seed 分别看）：
- joint_split − frozen 在 static_t / texture 两个 seed 都 ≥ −5 → "底座无害"；否则本次测试仍不成立，照实写（并逐格列出 composed、clean 等）。
- 底座无害的前提下：bisim_split − joint_split 在 static_t / texture / composed 两个 seed 都 ≥ +5 → "bisim 信号有增益"；都在 ±5 内 → "无增益"；都 ≤ −5 → "有害"；其余逐格写明。bisim_split_norho 同判。底座不成立时这两条只记录，不判定。
- 协议 A 下 bisim_split 在 static_t / texture 相对 joint_split 的误差下降 ≥ 10 %（两个条件、两个 seed 都满足）→ "收缩了静态方向"；bisim_split_norho 同判。
- 只记录：joint_split − predft_lowlr、joint_split − joint、bisim_split − bisim v2、bisim_split − bisim_split_norho、各臂 − head；训练期 λ·L_bisim / 预测损失 每 50 步的轨迹与 v2 并排；干净验证预测损失与 joint、predft_lowlr、冻结并排。
资源：GPU 2 不用，任何时刻最多两张卡（作业依赖链：冒烟 → s0 / s1 train 并行 → shard 两两串行 → 探针单卡），走 scripts/server/sched.py；冒烟（visual_bench_bisim_v3_smoke：random_smoke 的任务、两条件、200 步、三臂）先通过。任何一步失败：保留日志、停下报告，最多重试一次（新 id），不改配置。

### v3 对号（写于 2026-11-30 05:10 UTC，三臂两 seed 控制 + 协议 A 全部跑完后一次判定）
- 底座：joint_split − frozen static_t **−14.02 / −10.78**，texture **−44.53 / −44.73**（seed 0 / 1）→ 不满足"两 seed 都 ≥ −5"，**底座有害，本次 bisim 测试仍不成立**。逐格：clean −3.64 / −8.14，moving_t −20.19 / −20.72，clutter −0.23 / −3.01，blur −29.80 / −32.24，composed −33.79 / −32.24，random_t −5.65 / −4.94。joint_split − joint：texture −19.51 / −14.59（10.2 / 10.0 对 29.7 / 24.6），static_t −0.73 / +6.21，blur +6.05 / +1.92，clutter −6.78 / −14.93；joint_split − predft_lowlr：static_t −15.74 / −13.71，texture −46.34 / −45.78，blur −27.88 / −31.15，composed −24.74 / −25.68。动机里"损害来自预测器 LoRA 在 3e-4 下被推离盆地"对 texture 不成立：预测器降到 3e-5 后，编码器 DualDinoLoRA 以 3e-4 训练 400 步本身就把 texture 压到 10（本 run 与 predft_lowlr 同时差编码器旁路和步数，两者不能再分）。
- 条件规则只记录、不判定：bisim_split − joint_split static_t −2.01 / −1.91，texture +0.36 / +1.87，composed +1.02 / −4.53（六格都在 ±5 内）；bisim_split_norho − joint_split −4.05 / −1.81，−1.39 / +2.51，−3.68 / −4.91（六格都在 ±5 内）；bisim_split − bisim_split_norho +2.04 / −0.09，+1.75 / −0.64，+4.70 / +0.39。
- 协议 A（valid）bisim_split 相对 joint_split 误差变化：static_t −1.6 % / −1.3 %，texture −3.4 % / +6.2 % → 不满足"两条件两 seed 都 ≤ −10 %"，**没有收缩静态方向**；bisim_split_norho −1.3 % / −1.1 %，−2.5 % / +6.3 % → 同否。
- 只记录：λ 0.0056 / 0.0067（与 v2 逐位相同）；λ·L_bisim / 预测损失 每 50 步 s0 0.15, 0.54, 0.48, 0.39, 0.83, 0.51, 0.84, 0.39、s1 0.14, 0.46, 0.53, 0.49, 0.78, 0.40, 0.32, 0.30（v2 0.18–1.06 / 0.18–0.99）；干净验证预测损失 step 400：joint_split 0.149 / 0.150，bisim_split 0.108 / 0.111，joint 0.081，v2 0.087 / 0.091，predft_lowlr 0.060，冻结 0.060；相对残差 joint_split 0.169 / 0.172，bisim_split 0.128 / 0.133；各臂 − head 8 条件两 seed 全负；bisim_split − bisim v2 texture −14.05 / −20.47，blur +13.81 / +7.66。全表见 notes/visual_benchmark.md 末节。
