# CycleSwitch Tokenizer Excalidraw 图说明

文件：`figures/quant-cycle-switch-tokenizer.excalidraw`

该图只展示 `quant/models/cycle_switchcodec.py` 中 `CycleSwitchAutoencoder.encode(x)` 的 tokenizer 路径。输入 `I/Q sequence x (B x 2L)` 同时进入两条分支：`CycleFeatureExtractor` 从原始 I/Q 序列恢复复数片段并计算 token 级循环平稳特征，`DownSampler` 输出连续潜变量并通过 `Rearrange b c n -> b n c` 得到 `z (B x T x d)`。

量化部分对应 `CycleSwitchQuantizer.encode(z, features)`：`CycleRouter` 由 `[z, features]` 产生专家概率并取 `argmax` 得到 `expert_id`；`Shared FSQ` 得到 `base` 与 `base_idx`；`residual = z - base` 进入 `ResidualFSQExpertBank`，先由所有 `FSQ expert` 生成候选残差索引，再用 `expert_id` gather 得到 `residual_idx`；最后将 `expert_id`、`residual_idx` 和 `base_idx` 打包为 `Composite tokens (B x T)`。

本图刻意不展示 `decode(tokens)`、`UpSampler`、`Reconstruction`、`detokenizer` 或训练重构输出路径。
