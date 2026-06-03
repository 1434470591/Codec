# 模型附图说明与代码证据

| 图号 | 图题 | 主要代码证据 |
|---|---|---|
| 图1 | 一种循环平稳感知的射频信号分离方法总体流程图 | `quant/models/cycle_switchcodec.py`；`models/transformer_quant.py`；`train_transformer_decoder_torchrun.py` |
| 图2 | 循环平稳感知 tokenizer / codec 模块结构示意图 | `CycleFeatureExtractor`、`CycleSwitchAutoencoder`、`CycleSwitchQuantizer` |
| 图3 | 残差专家量化与路由模块结构示意图 | `CycleRouter.forward`；`ResidualFSQExpertBank`；`CycleSwitchQuantizer.encode/decode` |
| 图4 | 基于离散表征预测的 RF Transformer 分离模型结构示意图 | `QuantOutputTransformer.forward/generate`；`models/transformer.py::DecoderBlock.attn_2` |
| 图5 | 训练阶段流程图 | `quant/train.py`；`train_transformer_decoder_torchrun.py::get_loss_quantized_llm` |
| 图6 | 推理阶段流程图 | `QuantOutputTransformer.generate`；`Transformer.generate_quantized`；`CycleSwitchAutoencoder.decode` |

实线框表示当前代码中已有实现。虚线框表示可选扩展或待实现内容，例如更多专家数、更高阶调制方式或 FRESH-like 频移分支。
