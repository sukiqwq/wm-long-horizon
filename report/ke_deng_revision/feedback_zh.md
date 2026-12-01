# 关于 final report 的修订反馈

**反馈人：Ke Deng，University of Georgia**  
**日期：2026 年 12 月 1 日**  
**对应版本：`report/final`，commit `52962790fa51d4f92f0e44f3f6d3795694adccf5`**  
**配套文件：`report_ke_deng_revised.md` / `.docx`**

大家好，

我看了目前的 draft，也整理了一份修改版。我的总体意见是：现有实验已经能支持“checkpoint 选择会影响比较结果，以及配对干净特征监督能改善部分视觉干扰下的控制表现”，但还不能支持“静态干扰的预测损失梯度必为零”“状态压缩是唯一下降方向”或“外部锚点在理论上必不可少”。原稿主要把理想模型下的可能性写成了实际 DINO 的普遍性质，同时把 probe 相关性写成了因果机制。修改版保留了实验数字、负结果和历史判定规则，重点补齐理论假设、区分 stop-gradient 下的实际更新与损失值变化，并将结论改为条件性的实验证据。

## 一、最需要修改的理论推导：§4.5 和 §7.7

### 1. 静态干扰不等于零梯度

原稿从“干扰满足 $n_{t+1}=n_t$”直接推出“去掉干扰的方向上，预测损失梯度恒为零”。中间至少缺少四个假设：表征中的状态和干扰可分离；当前 predictor 已经完美复制干扰；干扰不影响状态预测；改变干扰坐标的参数不会同时改变其他坐标。

一个反例就能说明问题。设编码后的干扰为 $\alpha n$，冻结 predictor 为 $g_b(x)=bx$，则

$$\ell=(b\alpha n-\operatorname{sg}(\alpha n))^2,$$
$$G_\alpha=2b(b-1)\alpha n^2.$$

当 $\alpha>0$、$0<b<1$ 时，梯度下降反而增大干扰幅度；$b>1$ 时减小；$b=1$ 时为零。因此，“存在一个可以完美复制的 predictor”不能代替“当前 predictor 就是那个映射”。即使干扰残差恰好为零，共享参数仍可能受到其他预测残差的梯度。

**建议表述：**“在可分离且干扰被完美预测的理想模型中，预测损失可能不区分保留干扰与去除干扰的表征。”这说明预测目标可能存在不确定的解，不证明 DINO 必然没有去噪梯度。

此外，固定纹理、固定遮挡、固定 blur 参数并不等于固定的潜在干扰坐标：遮挡随物体运动改变被遮住的内容，blur 作用在变化的物体上，注意力也会耦合背景与物体特征。不能直接把四种 corruption 都代入该假设。对于 moving-T，“没见过其运动规律”也推不出“梯度很小”。

### 2. 不可预测噪声的方差，不等于存在去噪梯度

原稿由不可预测噪声产生 $\operatorname{Var}(m)$ 的误差，推断训练必然推动 encoder 丢弃它。但目标分支用了 stop-gradient，不能对完整损失数值作普通求导，再把导数当成实现中的更新。

例如，未来噪声是零均值的 $m$，其编码为 $\alpha m$；该坐标的 predictor 恒输出 0，且不依赖输入。此时损失的期望数值为 $\alpha^2\sigma^2$，但 $\alpha$ 只在被 detach 的目标端出现，实际 encoder 梯度为 **0**。这足以否定“不可预测就一定产生去噪梯度”的一般论断。随机游走的位置也包含可预测的持续部分，只有创新项是随机的。

**建议修改：**保留 random-T 实验和未达到预期的结果，把“存在去噪梯度但被状态压缩压过”改为“原先的去噪收益猜想未获支持；当前没有梯度分解证据解释失败原因”。

### 3. 删除“状态压缩是唯一下降方向”

实际更新还可能改变尺度、坐标混合、状态与干扰的耦合、对固定 predictor 的可访问性和目标距离。难预测不自动意味着梯度沿着压缩方向。若 predictor 冻结，且存在 proprio、残差约束，常数视觉编码也不保证整个实现损失为零。

**建议修改：**将状态压缩列为一个可能的退化机制，而不是唯一机制。降低误差也可能来自改善动力学表示、修正耦合或适配 predictor。现有实验没有排除这些解释。

### 4. Bisimulation 的梯度因子、距离定义和实现需要分开

即使假设当前与未来使用同一个距离 $d$、恒等转移、两侧梯度均保留，也有

$$L=(d-\gamma d)^2=(1-\gamma)^2d^2,$$
$$\frac{\partial L}{\partial d}=2(1-\gamma)^2d.$$

若未来距离被 detach，则在数值相等的位置，对当前距离的局部导数才是 $2(1-\gamma)d$。原稿将残差的缩放、距离的梯度和 encoder 参数梯度混为一谈。

更重要的是，我们实现的两种距离并不相同：一侧是 smooth-L1，另一侧是按时间归约后的 Euclidean 距离；还有 projection、LayerNorm、patch/time reduction、detach 的 replay partner 和 VC 项。因此不能把上面的 toy identity 当成实际训练梯度。初始时匹配两项 loss 的标量大小，也不等于匹配梯度大小。

**建议修改：**只保留“相同距离与恒等转移下，折扣项可以偏好收缩”的条件性示例；明确实际梯度方向仍需测量。VC 能约束协方差退化，不保证保留的一定是任务状态，也不保证只收缩干扰。

### 5. 不应将本实验称为 JEPA-Bisim 的完整复现

`rswm/bisim_loss.py` 的文件头已经注明：所审计的参考实现使用 observed next-frame embeddings，而本实验用 current predictor 的预测；v2 还简化了 projection，并改变了归约方式，且 projection 在推理时被丢弃。这些不只是训练步数差异，会影响目标、梯度和规划所用空间。

此外，JEPA-Bisim 在预训练视觉特征之上训练 bisimulation representation 和 transition model，不能笼统说成“整个视觉系统从零训练”。修改版将其称为 **bisimulation-inspired rapid adaptation**，保留负结果，但不将其解释为反驳原方法，也不认定“只要训练更久就能解决”。参考：[JEPA-Bisim 论文](https://arxiv.org/abs/2602.18639v2)。

## 二、实验结论和统计解释需要同步收紧

1. **Probe 测的是指定标签的可解码性，不是全部信息。** Protocol B 的低误差说明位置仍能被这个 probe 读出，不证明表征完整、满足 Markov 性或含有所有接触相关信息。Protocol A 变差支持 clean probe 的迁移失配，但不直接测量动力学 predictor 的失配。

2. **49 个点不是49个独立任务。** 相关性散点共享六个任务、条件和模型，点 bootstrap 没有覆盖这种依赖；corruption 难度可能驱动跨条件相关性。原相关系数可以保留为描述性结果，但应取消因果解释，并建议后续按真实独立单位分组、保留配对关系，报告条件内变化。此次没有重算置信区间。

3. **最强 head 收益与所测 alignment 并不一致。** texture 上 head 提升约19个百分点，但 Protocol A 几乎不变。不能把“恢复了 predictor-sensitive subspace”写成已经验证的事实；它是待验证解释。

4. **对 head 与 LoRA 要使用对称标准。** head 在 texture/composed 上更好；static-T 上 LoRA 是82.22%/78.46%，高于 head 的69.94%/76.22%。两者在 moving-T 都退化。修改版采用条件特异的结论，并保留 e2pred 在 clutter 上的数值改善，避免一面强调 head 的优势，一面将其他方法的优势全部归为例外。

5. **权重平均不等于只换一种评价方式。** “五个 checkpoint 指标的均值”与“平均权重之后得到的新模型的指标”是两个不同对象。排序反转不能直接被解释成已估计出的 evaluation-protocol variance。多个 checkpoint 也不是多个独立训练 seed；相应 bootstrap 不能替代跨训练随机性的复验。

6. **限制 averaging 和失败实验的外推。** 六个测试窗口的 rollout 改善不等于任意窗口都有效，且不是六个窗口都做了 planning；Bypass+TF 平均后失败也应保留。harmful adaptation base 限制机制解释，但并不使各臂的描述性结果作废。学习率与步数一起变动、mild corruption 与训练预算一起变动，都不能称为单因素因果对照。

7. **预先写判定规则有帮助，但不证明机制。** 后续实验仍复用已有任务；预注册不能让这些任务重新变成独立测试集，也不能“证明之前不知道结果”。修改版保留原始 verdict ledger，并明确这些是历史规则标签，不是数学证明。

## 三、修改版做了什么

- 保留 Ruqing Liu 和 Ke Deng 的共同作者名单；另注明 **Revision prepared for review by Ke Deng**，没有改成单独署名。
- 重写摘要、§4.5、§7.7、Discussion 和 Conclusion，使所有章节采用相同的证据范围。
- 保留原始实测数字、核心结果表、完整附录数据与不利结果；历史预注册标签明确标为历史记录。
- 将§6.2错误并排的 planning arms 与 averaging windows 拆成两张表，避免把 arm B 的 avg5 误读成 W1。
- 加入三张仓库已有图片，分别展示 checkpoint 曲线和两个 seed 的视觉实验结果。
- 更正 JEPA-Bisim、MMBench2、ControlVLA 等参考文献的题名/作者信息，并补齐论文链接；没有引入新的实验数据。

我建议报告最终把主结论落在：**checkpoint-aware evaluation 很重要；配对干净特征监督对部分干扰有效；预测损失快速适配尚未取得稳定收益；表征与 predictor 不匹配是合理但尚未被唯一确认的解释。** 这样既保留项目的发现，也不会让一段假设不充分的理论承担整篇报告的结论。

这是供讨论的修订稿。原稿保留，共同作者是否接受这些修改仍需讨论。

Ke Deng  
University of Georgia
