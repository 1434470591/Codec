# 结果图实验分析

本文对 `patent/output/04_result_plots/` 目录下的三张结果图进行实验解读。三张图均围绕 `CS5G1 / QPSK / 标称 SIR=0 dB / sample000000` 场景展开，其中单样本频谱图展示下游分离效果，Codec 图展示离散表征与重建路径，AR Transformer 损失图展示下游 token 预测模型的训练收敛情况。以下分析仅基于当前图中可见结果，不将单样本现象扩展为全数据集结论。

## 1. 单样本频谱分离结果

![四频谱对比](cs5g1_qpsk_sinr_plus0_sample000000_four_spectra.pdf)

该图给出了同一样本下的四路频谱：混合信号、监督目标信号（SOI）、干扰信号以及 CycleSwitch+AR 分离输出。四个子图使用一致的频率范围和功率坐标，便于直接观察目标信号、干扰成分和分离输出之间的谱形差异。该样本的标称场景为 `QPSK` 调制、`SIR=0 dB`、`CS5G1` 干扰，实际样本强度约为 `-1.449767 dB`。图中指标为 `MSEDB=-17.280236 dB`、`BERDB=-20.253059 dB`。

从频谱结构看，混合信号包含目标信号与 CS5G1 干扰的叠加，监督 SOI 频谱提供了分离任务的参考目标。CycleSwitch+AR 分离输出在中心频段内恢复出与监督 SOI 相关的主要频谱结构，且该单样本的 MSEDB 和 BERDB 相比更强干扰场景更低。该图主要用于呈现模型在 `CS5G1 / QPSK / SIR=0 dB` 条件下的真实分离状态，不将该单样本结果外推为全数据集平均性能。

## 2. CycleSwitch Codec 离散表征与重建结果

![CycleSwitch Codec 离散表征与重建](cycle_switchcodec_soi_token_reconstruction_cs5g1_qpsk_sinr_plus0_sample000000.pdf)

该图展示了 CycleSwitch Codec 的离散瓶颈数据流：`2560 complex -> 1×5120 I/Q -> 1×160×3 z -> 1×160 token -> 1×160×3 zq -> 1×5120 I/Q -> 2560 complex`。左侧为监督 SOI 的局部 I/Q 波形，右侧为由离散 token 解码得到的重建 SOI，中间为连续潜变量 `z` 到量化潜变量 `zq` 的三维离散量化空间。当前显示片段为复采样点 `1888–2143`，该片段由真实干扰信号 `mixture - SOI` 的 I/Q 变化最大准则选取；在该片段内，干扰信号的 `I` 与 `Q` 分量标准差分别为 `1.009666085` 和 `0.9513063431`，因此更适合观察干扰变化区域内的目标信号重建行为。

图中 Codec 重建 MSE 为 `2.110183959e-05`，说明在仅经过 160 个复合 token 的离散瓶颈后，Codec 仍能较好恢复监督 SOI 的局部 I/Q 波形。中间离散空间用于展示连续潜变量到量化潜变量的映射关系，说明离散化瓶颈能够作为后续解码恢复时域 I/Q 信号的中间表示。

本样本解析出的复合 token 范围为 `149–3738`，残差索引范围为 `2–24`，基础索引范围为 `5–68`。其中复合 token 使用频次较高的编号包括 `3288:40`、`149:31`、`1146:17`、`1344:16`、`3437:16`、`1493:14`、`2093:9` 和 `3090:9`。这些离散编号表示本样本在 160 个 token 位置上的离散表征结果，说明 Codec 在时域波形和离散 token 空间之间建立了可解码的中间表示。

## 3. AR Transformer 训练收敛结果

![AR Transformer 验证集交叉熵损失](cs5g1_ar_transformer_validation_cross_entropy_loss.pdf)

该图展示了 `CS5G1` 场景下 AR Transformer 的验证集交叉熵损失曲线。曲线包含 `284` 个验证点，最优验证交叉熵为 `0.4526689053`，对应训练步数为 `41869`。由于 AR Transformer 的任务是从混合信号条件下预测目标 SOI 的离散 token，该损失下降并趋于稳定说明下游模型能够学习混合信号条件与目标 token 序列之间的统计映射关系。

该图与 Codec 离散表征图形成对应关系：Codec 先把 SOI 表示为复合 token，AR Transformer 再学习在混合信号条件下预测这些 token。验证损失的收敛支持“冻结 Codec tokenizer + 下游 AR Transformer token 预测”的训练路径是可学习的，也说明离散 token 可以作为下游分离任务的监督目标。

## 4. 综合结论

三张图从不同层面支持本方法的数据流闭环。频谱图展示了 CycleSwitch+AR 在 `CS5G1 / QPSK / SIR=0 dB` 单样本场景下的分离输出及其误差水平；Codec 图展示了监督 SOI 经连续潜变量、离散复合 token、量化潜变量再到重建波形的完整离散表征路径；AR Transformer 损失图展示了下游 token 预测模型在 `CS5G1` 场景验证集上的收敛趋势。

综合来看，当前结果能够说明：CycleSwitch Codec 的离散 token 不是单纯的类别编号，而是连接波形重建与下游分离任务的中间表征；离散量化瓶颈在压缩 I/Q 波形的同时保留了可重建信息；AR Transformer 则利用该 token 空间完成从混合信号到目标 SOI 表征的预测。上述结论用于解释当前三张结果图的实验意义，不替代完整多干扰源、多强度点统计结果。
