# CycleSwitch Tokenizer Draw.io 图说明

文件：`figures/quant-cycle-switch-tokenizer-sac-style.drawio`

该图只展示 `./quant/` 中 CycleSwitch tokenizer 的数据流，不展示 detokenizer、上采样解码、重建波形或下游 AR Transformer。整体从左到右阅读：输入 I/Q 序列进入循环统计支路与神经编码支路，二者共同驱动专家路由；潜变量经过共享 FSQ 与残差专家量化后，被打包为复合 token 序列。

图中只把可更新参数的网络组件作为核心模块突出显示：`E_\theta` 表示 DownSampler 编码器，`g_\phi` 表示专家路由器，`R_\psi` 表示残差专家库中的可学习输入/输出缩放与偏置。它们使用较粗边框表示。`Φ_c`、`Q_0`、`argmax`、`gather` 和 `pack` 等为确定性统计、固定量化或索引操作，使用浅色操作块表示。

变量不作为单独节点绘制，只作为连线标签出现。向量或序列变量用粗体字母表示，例如 **x**、**f**、**z**、**π**、**c**；标量索引用斜体字母表示，例如 *e*、*r*、*b*。右侧橙色 token 栈只表示离散复合 token 的输出形态，不表示额外网络层。

图中内容对应 `quant/models/cycle_switchcodec.py` 与 `quant/fsq.py` 的 tokenizer/encode 路径：同一输入 **x** 同时进入循环特征统计和 DownSampler；`[z, f]` 进入路由器得到 **π**，编码阶段由 `argmax` 得到专家索引 *e*；共享 FSQ 产生基础量化结果与基础索引 *b*，残差进入残差专家库并经 `gather` 得到残差索引 *r*；最后 `pack` 将 *e*、*r*、*b* 组合为复合 token **c**。

使用方式：打开 https://app.diagrams.net/ ，选择 `File -> Open From -> Device`，导入 `.drawio` 文件后即可编辑，并可导出 PNG、SVG 或 PDF。
