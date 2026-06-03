# 最终稿代码一致性核查

- CycleSwitch token 级循环特征：正文式（5）和式（6）对应 `CycleFeatureExtractor` 的 log power、rho2、rho4、共轭延迟相关、非共轭延迟相关五维输出。
- 专家路由：正文式（9）至式（12）对应路由网络 softmax、训练阶段随机硬路由/直通梯度、编码阶段 argmax 路由和残差专家聚合。
- 复合 token：正文式（13）至式（16）对应专家编号、残差索引、基础索引的整数编码与解析。
- 下游 AR Transformer：正文式（20）至式（25）对应冻结 CycleSwitch tokenizer、teacher forcing 交叉熵训练、argmax 验证解码和 generate 推理。
- WaveNet 基线：正文仅作为波形监督学习基线描述，不写入 token 或循环路由机制。
- 专利正文未写入源码路径或代码对应表；代码证据仅保留在本核查报告中。
