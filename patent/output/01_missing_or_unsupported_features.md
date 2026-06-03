# 缺失或无代码支撑内容清单

## 文档中写了但当前代码没有或仅作为替代方案的内容

| 内容 | 状态 | 处理建议 |
|---|---|---|
| FRESH-like 频移分支 / 显式频移 branch | [TODO: 缺少代码证据] | 不写成当前实施例；如代理人认为有保护价值，只能放入“在一些实施例中”并标注待实现。 |
| BER 近似损失、调制一致性损失、专家分离损失、循环谱保持损失 | [TODO: 缺少代码证据] | 当前仅在替代方案中出现；不得写入现有训练目标。 |
| 专家数扩展到 3 个或更多、支持 16QAM/OFDM 等 | [ASK USER: 需要发明人确认] | 可作为替代实施例，但当前实验只验证 BPSK/QPSK、num_experts=2。 |
| cs3/emi 的 CycleSwitch + AR Transformer 与 WaveNet 完整对比图表 | [ASK USER: 需要提供实验结果] | 当前 `results_wavenet.csv` 有 WaveNet 四干扰源结果，但 CycleSwitch 对比 CSV 仅覆盖 cs2/cs5g1。 |
| zero-shot 跨干扰源完整结果、专家使用率分析、消融实验 | [ASK USER: 需要提供实验结果] | 相关脚本或方向已准备，但未发现正式结果文件。 |

## 代码中有但初稿可进一步强调的内容

| 内容 | 代码证据 | 建议 |
|---|---|---|
| Decoder cross-attention 的实现路径 | `models/transformer.py::DecoderBlock.attn_2`、`Transformer.forward` | 在 AR Transformer 结构说明和图注中补充。 |
| 训练阶段 target token 来自干净 SOI，而非调制标签或干扰标签 | `train_transformer_decoder_torchrun.py::get_loss_quantized_llm` | 保持表述，避免被误解为分类监督。 |
| BER 是评估指标，不是 loss | `train_transformer_decoder_torchrun.py::val_step_quantized_llm`、`eval.py` | 在技术效果部分明确。 |
| 单进程 WaveNet 评估修复 | `train_transformer_decoder_torchrun.py` | 仅作为工程说明，不建议写入专利核心方案。 |

## 需要代理人确认

- [需代理人确认] 是否将“下游 AR Transformer 分离”作为独立权利要求保护，还是仅作为 codec/tokenizer 应用场景。
- [需代理人确认] “循环平稳感知”是否应覆盖广义循环统计特征，而不限定为当前 5 维 token 级特征。
- [需代理人确认] 未实现但可想到的 FRESH/频移分支是否纳入从属权利要求或替代实施方式。
