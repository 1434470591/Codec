# CycleSwitchAutoencoder AAAI 风格 Draw.io 图说明

文件：`figures/cycleswitch-autoencoder-aaai-style.drawio`

该图参照 `paper/Tokenizer/Chen 等 - 2025 - SAC neural speech codec with semantic-acoustic dual-stream quantization.pdf` 的 Figure 2 视觉语言绘制，但只迁移其横向数据流、双支路布局和浅色模块风格，不迁移参考图中的音频业务模块。图中内容来自 `quant/models/cycle_switchcodec.py` 与 `quant/fsq.py`，展示完整 CycleSwitchAutoencoder 的 forward 重建路径，并从量化器处给出 deterministic token export 接口。

左侧 I/Q 输入同时进入循环特征支路 `CycleFeatureExtractor` 和神经编码支路 `DownSampler`；中部由 `CycleRouter`、`Shared FSQ` 与 `ResidualFSQExpertBank` 完成循环特征引导的基础量化和残差专家量化；右侧保留 `UpSampler` 重建输出，并单独给出 `pack` 后的复合 token 输出。

粗边框表示可更新参数模块：`E_\theta`、`g_\phi`、`R_\psi` 和 `D_\theta`。浅灰块表示确定性或固定操作，例如 `reshape`、`argmax`、`gather` 和 `pack`；`Q_0` 表示有限标量量化器，按固定量化操作绘制。变量不作为单独节点出现，只作为箭头标签，并全部使用 Draw.io LaTeX 数学形式 `\[\cdot\]`：张量/序列使用 `\mathbf{}` 或 `\boldsymbol{}`，标量索引使用普通数学斜体。

使用方式：打开 https://app.diagrams.net/ ，选择 `File -> Open From -> Device`，导入 `.drawio` 文件后即可编辑；可在 Draw.io 中导出 PNG、SVG 或 PDF。建议论文图题为：`CycleSwitchAutoencoder architecture with cyclostationary routing and residual FSQ expert quantization.`
