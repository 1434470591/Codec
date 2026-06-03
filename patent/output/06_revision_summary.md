# 修订摘要

## 方法描述修订

- 将主要数学表达式从等宽文本块规范化为 Markdown display math，以便转换为 Word 原生公式。
- 保持 `2.2` 的 codec/tokenizer 与 AR Transformer 两类技术方案划分。
- 补充 `DecoderBlock.attn_2` / `Transformer.forward` 作为 cross-attention 代码证据。
- 明确 BER 为评估指标，不是训练损失；下游优化目标为 token 交叉熵。

## 删除、弱化或标记的无代码支撑内容

- FRESH-like 频移分支未发现代码实现，标记为 `[TODO: 缺少代码证据]`。
- BER 近似损失、调制一致性损失、专家分离损失等只保留为替代方案，不写成当前实施例。
- cs3/emi 的 CycleSwitch 对比结果未发现成对 CSV，标记为 `[ASK USER: 需要提供实验结果]`。

## 新增图、表和结果对比图

- 新增 `02_model_figures/model_architecture.drawio`，包含图1-图6。
- 新增 `02_model_figures/model_architecture.png/.svg` 作为预览图。
- 新增 cs2/cs5g1 平均与逐 SINR 结果表。
- 新增 BER/MSE vs SINR 曲线图和平均 BER/MSE 柱状图。

## 公式转换状态

- 主要公式已转为 Markdown display math，并通过 pandoc 生成 docx 时转换为 OMML。
- 仍需人工在 Word 中抽查公式排版和编号是否满足代理人提交习惯。

## 待确认事项

- [ASK USER: 需要提供实验结果] cs3/emi 的 CycleSwitch + AR Transformer 成对对比结果。
- [ASK USER: 需要提供实验结果] zero-shot、专家使用率和消融实验结果。
- [需代理人确认] 下游 AR Transformer 是否进入独立权利要求。
- [需代理人确认] FRESH-like 频移分支是否作为未实现替代实施例纳入。
