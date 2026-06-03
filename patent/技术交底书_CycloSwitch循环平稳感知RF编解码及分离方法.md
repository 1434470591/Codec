# 技术交底书

案号：待填写

交底书名称：一种循环平稳感知的多专家无线通信信号编解码及分离方法

发明人：待填写

中国电子科技集团公司第七研究所

撰写人：待填写

撰写人电话：待填写

E-mail：待填写

## 1、相关技术背景（背景技术），与本发明最相近似的现有实现方案（现有技术）

### 1.1 背景技术

在无线通信、频谱感知、电子侦察、认知无线电和复杂电磁环境信号处理等应用中，接收端常需要从含干扰的复基带 IQ 信号中恢复目标通信信号。目标信号可能采用 BPSK、QPSK 等不同数字调制方式，干扰源可能来自不同通信系统、宽带噪声、共信道信号或其他非合作发射源。由于目标信号与干扰信号在时域和频域上可能存在重叠，传统线性滤波或固定波形恢复模型难以在多调制混合场景下同时保持较好的重构精度和误码率性能。

数字通信信号通常具有由符号率、脉冲成形、载波、星座结构和过采样率引入的周期性统计特征。循环平稳理论和循环 Wiener/FRESH 滤波理论表明，通信信号在循环频率、谱相关、延迟相关和高阶统计量上可能呈现非平稳但周期性重复的结构。不同调制方式的相位集合、星座对称性和符号周期相关性不同，例如 BPSK 具有二相结构，QPSK 具有四相结构，因此二阶、四阶和延迟相关等特征可以作为调制结构差异的统计依据。

近年来，神经网络 codec/tokenizer 被用于将连续 IQ 波形压缩为离散 token，再由 Transformer 等序列模型执行信号恢复或分离任务。这类方法可以减少下游模型直接预测高维连续波形的难度。然而，若 codec 使用固定共享码本处理所有调制方式，则 BPSK、QPSK 等不同调制信号会在同一离散空间中竞争量化容量，且生成的 token 缺少显式的调制自适应含义。另一方面，端到端波形模型可以直接从混合信号回归目标波形，但其内部表征通常缺少可解释的调制/周期性路由机制，难以说明模型如何适配不同调制方式。

因此，需要一种面向 RF 通信信号的神经编解码方法，使 codec/tokenizer 在统一模型内同时处理多种调制方式，并利用循环平稳/周期性统计特征自适应分配专家量化器，从而为下游信号分离提供包含调制结构信息的离散 token 表征。

### 1.2 与本发明相关的现有技术一

#### 1.2.1 现有技术一的技术方案

现有 RF Transformer 类方法通常包括两个阶段。第一阶段训练一个神经 codec/tokenizer，将输入 IQ 波形映射为离散 token，并通过解码器重构原始信号。第二阶段冻结训练好的 tokenizer，使用 Transformer 或自回归 Transformer 从含干扰混合信号中预测干净目标信号的 token，再通过 tokenizer 解码得到恢复波形。

该方案的典型处理流程为：输入复基带信号经卷积或 Transformer 编码器得到潜变量；潜变量经向量量化或有限标量量化形成离散索引；解码器根据离散索引恢复目标波形；下游模型以混合信号作为条件输入，训练目标为预测干净 SOI 的 token 序列。

#### 1.2.2 现有技术一的缺点

a）固定 codec/tokenizer 通常使用统一码本或统一量化空间处理所有信号，不区分 BPSK、QPSK 等调制方式的循环周期性差异，容易导致不同调制信号共享有限量化容量并产生表征混叠。

b）固定离散 token 只表示量化索引本身，通常不显式携带专家编号或调制结构相关信息，下游 Transformer 难以直接利用 codec 层面学习到的调制自适应特征。

c）现有方案虽然可以实现信号分离，但 codec 阶段缺少与无线通信物理统计特性相对应的可解释机制，例如符号周期相关、共轭相关、二阶/四阶相位结构等。

### 1.3 与本发明相关的现有技术二

#### 1.3.1 现有技术二的技术方案

另一类现有技术是端到端波形恢复模型或通用内容自适应 codec。端到端波形模型，例如 WaveNet 类模型，直接将混合信号作为输入，将干净目标信号作为监督输出，通过均方误差等连续波形损失训练。通用内容自适应 codec，例如音频领域的 SwitchCodec 思想，通过为不同内容或不同残差成分分配不同专家来提高编码质量。

#### 1.3.2 现有技术二的缺点

a）端到端波形模型缺少显式离散 token 表征，难以与 RF Transformer 类自回归 token 预测框架结合，也难以解释不同调制方式在模型内部如何被区分。

b）音频领域的专家 codec 主要面向语音、音乐等内容变化，其专家路由依据不是 RF 通信信号的循环平稳性、符号周期、星座对称性或高阶相关统计，不能直接说明 BPSK/QPSK 等调制信号的物理差异。

c）若仅使用普通 MoE 结构而不引入循环周期性特征，则专家选择可能缺少通信信号处理意义，难以形成可解释的专利技术关键点。

## 2、本发明技术方案的详细阐述（发明内容）

### 2.1 本发明所要解决的技术问题

本发明提出一种循环平稳感知的多专家无线通信信号编解码及分离方法，核心目标是在统一 codec/tokenizer 中适配 BPSK、QPSK 等不同调制方式，并将调制相关的循环周期性信息编码进离散 token，用于后续自回归 Transformer 信号分离。

本发明要解决的技术问题包括：

a）多调制混合训练条件下，固定码本 codec 难以兼顾不同调制方式的重构质量和 token 可分性；

b）现有神经 codec 未将循环平稳/周期性统计作为专家路由依据，导致量化专家缺少通信物理意义；

c）下游信号分离模型通常只使用连续波形或固定 token，难以利用 BPSK/QPSK 等调制差异所带来的周期性先验；

d）需要在不为每种调制方式单独训练 tokenizer 的情况下，使一个统一模型对不同调制方式产生自适应量化表征。

### 2.2 本发明提供的完整技术方案

本发明的完整技术方案按两个大类展开：第一类为 CycleSwitch codec/tokenizer，用于把多调制 RF 目标信号编码为含专家编号的复合离散 token；第二类为 AR Transformer 下游信号分离，用于在冻结 tokenizer 的条件下，从含干扰混合信号预测干净 SOI 的 token 序列，并解码恢复目标信号。两类技术方案之间的边界是：codec 负责学习和提供离散表征，AR Transformer 负责条件自回归 token 预测。

图1 一种循环平稳感知的多专家无线通信信号编解码及分离方法总体流程图

原始目标信号 → 循环周期性特征提取 → 神经编码器 → 共享基础量化 → 循环特征引导的专家路由 → 残差专家量化 → 复合 token → 解码重构；下游阶段为：混合信号 + 历史目标 token → 自回归 Transformer → 预测目标 token → CycleSwitch 解码恢复 SOI。

#### 2.2.1 CycleSwitch codec/tokenizer 技术方案

##### 2.2.1.1 输入格式与 token 切片

CycleSwitch codec/tokenizer 的输入为复基带 IQ 信号。令长度为 L 的复信号为 `s_n = I_n + jQ_n`，神经网络输入采用 I/Q 交织实数序列：

```text
x ∈ R^(B×2L)
x[:, 0::2] = I, x[:, 1::2] = Q
```

当前实施例中，`L=2560`，因此 codec 输入长度为 `5120`。循环特征提取模块将输入恢复为复数序列并按 token 切片：

```text
x_c = I + jQ
T = (2L) / (patch_channels × 2^(len(channels)-1))
token_samples = L / T
```

在 `patch_channels=8`、`channels=[128,256,256]` 时，`T=160`。上述输入变换和 token 切片对应 `CycleFeatureExtractor.forward()` 与 `CycleSwitchAutoencoder.get_token_count()`。

##### 2.2.1.2 循环周期性特征提取

本发明在 codec 的 token 级局部片段上提取循环周期性统计特征，而不是仅在模型输出后进行后处理。对于第 t 个 token 对应的复信号片段 `s_{t,n}`，提取以下特征：

```text
P_t = mean_n |s_{t,n}|^2
M4_t = mean_n |s_{t,n}|^4
rho2_t = |mean_n s_{t,n}^2| / (P_t + eps)
rho4_t = |mean_n s_{t,n}^4| / (M4_t + eps)
C*_t(tau) = |mean_n s_{t,n+tau} s^*_{t,n}| / (P_t + eps)
C_t(tau) = |mean_n s_{t,n+tau} s_{t,n}| / (P_t + eps)
```

其中，`P_t` 为平均功率，`M4_t` 为四阶幅度矩，`rho2_t` 和 `rho4_t` 分别反映二阶和四阶相位结构，`C*_t(tau)` 为共轭延迟相关，`C_t(tau)` 为非共轭延迟相关。上述特征组合为 token 级路由特征：

```text
f_t = [log(P_t + eps), rho2_t, rho4_t, C*_t(tau), C_t(tau)]
```

当前实施例中，`samples_per_symbol=16`，延迟取 `tau=samples_per_symbol/2=8`。该模块对应 `CycleFeatureExtractor.forward()` 中的 `power`、`fourth_power`、`rho2`、`rho4`、`cyclic_corr` 和 `conjugate_corr` 计算。

图2 token 级循环周期性特征提取流程图

##### 2.2.1.3 神经编码器与共享基础量化

输入信号 `x` 首先经过神经编码器 `E_theta` 得到 token 级潜变量：

```text
z = E_theta(x), z ∈ R^(B×T×d)
```

当前实施例中，`d=3`。然后使用共享基础 FSQ 量化器 `Q0` 对潜变量进行基础量化：

```text
base_t = Q0(z_t)
r_t = z_t - base_t
```

其中 `base_t` 表示所有调制方式共享的基础量化结果，`r_t` 表示基础量化残差。共享基础量化器用于捕获 BPSK、QPSK 等通信信号的共性波形结构。该部分对应 `CycleSwitchQuantizer.forward()` 与 `CycleSwitchQuantizer.encode()` 中的 `base = self.shared_fsq(z)` 和 `residual = z - base`。

##### 2.2.1.4 循环周期性引导的专家路由

本发明将潜变量 `z_t` 与循环周期性特征 `f_t` 拼接后输入路由网络 `g_phi`：

```text
pi_t = softmax(g_phi([z_t, f_t]) / tau_r)
```

其中 `pi_t` 是第 t 个 token 对应的专家概率分布，`tau_r` 为路由温度参数。编码时取最大概率专家：

```text
e_t = argmax_k pi_{t,k}
```

训练前向过程中，当启用随机硬路由时，专家编号可由 `pi_t` 的多项式分布采样；编码阶段使用 `argmax` 得到确定专家编号。当前实施例中，专家数为 `num_experts=2`，用于 BPSK/QPSK 混合 codec 场景，但代码中没有使用 BPSK/QPSK 人工标签监督专家，专家路由由重构损失和辅助正则共同学习得到。该模块对应 `CycleRouter.forward()` 和 `CycleSwitchQuantizer.forward()/encode()`。

##### 2.2.1.5 多专家残差量化

对基础残差 `r_t`，本发明设置多个残差 FSQ 专家。第 k 个专家包含独立的残差量化器及输入/输出尺度参数。代码中的专家输入变换、FSQ 量化和专家输出变换可表示为：

```text
code_{k,t} = Q_k(r_t × exp(a^in_k) + b^in_k)
out_{k,t} = code_{k,t} × exp(a^out_k) + b^out_k
```

硬路由时，按专家编号 `e_t` 选择对应专家输出；软路由时，可由专家概率加权：

```text
residual_q_t = sum_k w_{t,k} out_{k,t}
zq_t = base_t + residual_q_t
```

其中 `w_{t,k}` 为硬 one-hot 路由权重或软路由概率。该模块对应 `ResidualFSQExpertBank._expert_code()`、`ResidualFSQExpertBank._expert_output()` 和 `ResidualFSQExpertBank.forward()`。

图3 共享基础 FSQ 与多专家残差 FSQ 结构示意图

##### 2.2.1.6 复合 token 生成与解析

本发明将专家编号、残差量化索引和基础量化索引组合为一个复合离散 token：

```text
token_t = ((expert_id_t * V_residual) + residual_idx_t) * V_base + base_idx_t
```

其中，`base_idx_t` 为基础量化索引，`residual_idx_t` 为残差量化索引，`expert_id_t` 为专家编号，`V_base` 为基础码本大小，`V_residual` 为残差码本大小。

当前实施例中：

```text
V_base = 6 × 4 × 3 = 72
V_residual = 3 × 3 × 3 = 27
num_experts = 2
V_total = 2 × 27 × 72 = 3888
```

因此，每个 token 不仅表示量化码字，还显式携带专家编号，使下游模型可利用 codec 层面形成的调制/周期性自适应信息。该公式对应 `CycleSwitchQuantizer.encode()`。

图4 复合 token 编码与解析示意图

解码时，首先从复合 token 中解析出：

```text
base_idx_t = token_t mod V_base
tmp_t = floor(token_t / V_base)
residual_idx_t = tmp_t mod V_residual
expert_id_t = floor(tmp_t / V_residual)
```

然后恢复量化潜变量：

```text
zq_t = Q0^-1(base_idx_t) + Qexpert^-1(residual_idx_t, expert_id_t)
```

最后通过解码器 `D_theta` 恢复信号：

```text
x_hat = D_theta(zq)
```

上述解析和解码对应 `CycleSwitchQuantizer.decode()` 与 `CycleSwitchAutoencoder.decode()`。

##### 2.2.1.7 codec 训练目标

codec 训练损失由波形重构损失和辅助正则项组成：

```text
L_codec = MSE(x_hat, x)
        + lambda_cycle × ||F(x_hat) - F(x)||_1
        + lambda_balance × KL(mean_t(pi_t) || U)
        - lambda_entropy × H(pi_t)
```

其中，`F(.)` 为循环周期性特征提取器，`U` 为均匀专家分布。代码中辅助损失返回 `lambda_cycle * cycle_loss + lambda_balance * balance_loss + lambda_entropy * entropy_loss`，且 `entropy_loss = -H(pi)`，因此上式等价于源码实现。该训练目标对应 `CycleSwitchAutoencoder._aux_loss()`；主重构 MSE 来自 codec 训练配置中的 `torch.nn.MSELoss`。

#### 2.2.2 AR Transformer 下游信号分离技术方案

##### 2.2.2.1 冻结 CycleSwitch tokenizer

下游分离阶段冻结训练好的 CycleSwitch codec/tokenizer。模型初始化时加载 `CycleSwitchAutoencoder` checkpoint，执行 `requires_grad_(False)` 并切换为 `eval()`，因此下游训练只更新 AR Transformer 参数，不更新 codec 参数。该流程对应 `QuantOutputTransformer.__init__()` 中 `tokenizer_type="cycle_switchcodec"` 的分支。

##### 2.2.2.2 下游训练输入、输出和监督数据

下游训练样本定义为：

```text
mixture = SOI + interference
target = clean SOI
```

其中 SOI 来自 50% BPSK + 50% QPSK 数据集，干扰来自 `cs2`、`cs3`、`cs5g1` 或 `emi`。监督信号不是干扰标签，也不是调制标签，而是干净目标 SOI 的波形及其经 tokenizer 得到的离散 token。目标信号经 CycleSwitch tokenizer 编码为复合 token：

```text
y = Encode_CycleSwitchCodec(target)
```

该操作对应 `QuantOutputTransformer.encode()` 和训练器中的 `target_tokens = self.model.encode(target)`。

##### 2.2.2.3 条件输入与 teacher forcing 自回归预测

AR Transformer 的条件输入来自混合信号 `mixture` 的窗口化上下文特征：

```text
cond = PrepareMixture(mixture)
```

在 `llm_style=True` 条件下，训练前向过程对目标 token 右移一位，并在首位放入起始 token：

```text
y_in = shift_right(y)
y_in[:, 0] = start_token
logits = Transformer(y_in, cond)
```

该流程对应 `QuantOutputTransformer.forward()` 中 `torch.roll(target, shifts=1, dims=1)`、`target[:, 0] = self.transformer.start_token` 和 `self.transformer(target, cond)`。

##### 2.2.2.4 下游训练损失和推理恢复

下游训练目标为 token 交叉熵：

```text
L_AR = CrossEntropy(logits, y)
```

该公式对应 `train_transformer_decoder_torchrun.py` 中 `get_loss_quantized_llm()` 的 `token_cross_entropy(preds, target_tokens)`。训练日志中的 `train/shift_mse` 是将当前 logits 经 argmax token 解码后的波形 MSE 监控项，不是优化目标。

验证时可直接对每个位置的 logits 取最大概率 token 并解码：

```text
x_shift_hat = Decode_CycleSwitchCodec(argmax(logits))
```

推理或测试时，AR Transformer 根据混合信号条件自回归生成 token，再由 CycleSwitch tokenizer 解码得到恢复 SOI：

```text
y_hat = Transformer.generate(cond)
x_soi_hat = Decode_CycleSwitchCodec(y_hat)
```

上述操作分别对应 `QuantOutputTransformer.decode_logits()`、`QuantOutputTransformer.generate()` 和 `val_step_quantized_llm()`。

##### 2.2.2.5 下游评估指标

下游验证和测试统计交叉熵、波形 MSE 和 BER。训练优化目标为 token 交叉熵；MSE 用于衡量恢复波形误差；BER 通过 BPSK/QPSK 解调器对恢复信号与目标信号进行比特级比较得到。BER 是评估指标，不写入训练损失。

图5 CycleSwitch codec 与自回归 Transformer 下游分离流程图

#### 2.2.3 实施例参数与实验验证

本节仅说明实施参数和阶段性效果，不作为第三类独立技术方案。

##### 2.2.3.1 实施例参数

本实施例中 codec 训练参数如下：

- 输入信号长度：`signal_length=2560`，I/Q 交织输入长度为 `5120`；
- token 数：`160`；
- patch 通道数：`patch_channels=8`；
- 编码器通道：`channels=[128,256,256]`；
- Transformer blocks：`num_transformer_blocks=4`；
- 基础 FSQ levels：`[6,4,3]`；
- 残差 FSQ levels：`[3,3,3]`；
- 专家数：`num_experts=2`；
- 每符号采样点：`samples_per_symbol=16`；
- codec 训练轮数：`1000`；
- codec batch size：`256`；
- 学习率策略：余弦退火，`1e-4` 到 `1e-6`。

下游 AR Transformer 实施例参数如下：

- tokenizer：冻结的 CycleSwitch codec；
- tokenizer 词表大小：`3888`；
- 最大 token 长度：`160`；
- Transformer encoder/decoder 层数：`14/14`；
- embedding 维度：`768`；
- attention heads：`12`；
- 下游训练 batch size：`128`；
- 训练干扰源：`cs2`、`cs3`、`cs5g1`、`emi`。

##### 2.2.3.2 仿真结果及分析

本实施例已完成 codec 训练，最优 checkpoint 为：

```text
runs/cycle_switchcodec_bpsk_qpsk_patent_bs256_cosine_lr1e-4_to1e-6/best_val.ckpt
```

该模型在第 `994` 个 epoch 取得最优验证重构损失：

```text
best val/loss = 2.1736745111411437e-05
```

下游分离实验使用四类干扰源构造测试集，包括 `cs2`、`cs3`、`cs5g1`、`emi`。每个测试集分别包含 `test_bpsk_2560` 和 `test_qpsk_2560`，每个调制方式覆盖 `-30 dB` 到 `0 dB` 的 11 个 SINR 点，每个 SINR 点 50 个样本。

表1 数据集和测试条件

```text
SOI 训练数据：9500 BPSK + 9500 QPSK
验证数据：500 BPSK + 500 QPSK
下游测试调制：BPSK、QPSK 分开测试
干扰源：cs2、cs3、cs5g1、emi
测试 SINR：[-30, -27, -24, -21, -18, -15, -12, -9, -6, -3, 0] dB
```

当前已有阶段性对比结果覆盖 `cs2` 与 `cs5g1` 两个干扰源。WaveNet 对照模型 checkpoint step 为 `2970`，CycleSwitch + AR Transformer 使用各自 best checkpoint。结果显示，WaveNet 在部分场景下平均 MSE 更低，而 CycleSwitch + AR Transformer 在 BER 指标上多数组合更优，说明基于离散 token 的调制自适应表征对数字通信比特恢复具有潜在优势。

表2 `cs2` 与 `cs5g1` 干扰源下阶段性平均 MSE/BER 对比

```text
cs2/BPSK: WaveNet avg MSE=0.047967, CycleSwitch avg MSE=0.058099, WaveNet avg BER=0.031984, CycleSwitch avg BER=0.028268
cs2/QPSK: WaveNet avg MSE=0.082226, CycleSwitch avg MSE=0.104931, WaveNet avg BER=0.056238, CycleSwitch avg BER=0.052333
cs5g1/BPSK: WaveNet avg MSE=0.169958, CycleSwitch avg MSE=0.204446, WaveNet avg BER=0.125523, CycleSwitch avg BER=0.099154
cs5g1/QPSK: WaveNet avg MSE=0.271255, CycleSwitch avg MSE=0.404636, WaveNet avg BER=0.205683, CycleSwitch avg BER=0.199314
```

在全部 11 个 SINR 点上统计，CycleSwitch + AR Transformer 的 BER 胜出次数如下：

```text
cs2/BPSK: 7/11
cs2/QPSK: 8/11
cs5g1/BPSK: 11/11
cs5g1/QPSK: 8/11
```

上述实验结果为阶段性工程验证结果，应在后续补充四个干扰源完整结果、zero-shot 跨干扰源测试结果、专家使用率分析和消融实验后，进一步作为专利技术效果支撑。

##### 2.2.3.3 技术方案与源代码对应关系

表3 技术方案、公式和源代码对应关系

```text
IQ 交织输入与复数恢复：
  quant/models/cycle_switchcodec.py::CycleFeatureExtractor.forward
  代码操作：x.reshape(b, signal_length, 2)，torch.complex(iq[...,0], iq[...,1])

token 数计算：
  quant/models/cycle_switchcodec.py::CycleSwitchAutoencoder.get_token_count
  代码操作：(signal_length * 2) // (patch_channels * 2 ** (len(channels) - 1))

循环周期性特征 f_t：
  quant/models/cycle_switchcodec.py::CycleFeatureExtractor.forward
  代码操作：power、fourth_power、rho2、rho4、cyclic_corr、conjugate_corr

循环特征引导路由 pi_t：
  quant/models/cycle_switchcodec.py::CycleRouter.forward
  代码操作：softmax(net(cat(z, features)) / temperature)

共享基础量化与残差：
  quant/models/cycle_switchcodec.py::CycleSwitchQuantizer.forward / encode
  代码操作：base = shared_fsq(z)，residual = z - base

残差专家量化：
  quant/models/cycle_switchcodec.py::ResidualFSQExpertBank
  代码操作：_expert_code、_expert_output、one_hot/probability weighted selection

复合 token：
  quant/models/cycle_switchcodec.py::CycleSwitchQuantizer.encode
  代码操作：((expert_id * residual_vocab_size) + residual_idx) * base_vocab_size + base_idx

复合 token 解码：
  quant/models/cycle_switchcodec.py::CycleSwitchQuantizer.decode
  代码操作：mod/div 解析 base_idx、residual_idx、expert_id 后恢复 base + residual_q

codec 辅助损失：
  quant/models/cycle_switchcodec.py::CycleSwitchAutoencoder._aux_loss
  代码操作：cycle_loss、balance_loss、entropy_loss

冻结 CycleSwitch tokenizer：
  models/transformer_quant.py::QuantOutputTransformer.__init__
  代码操作：CycleSwitchAutoencoder 加载 checkpoint，requires_grad_(False)，eval()

目标 token 监督：
  models/transformer_quant.py::QuantOutputTransformer.encode
  train_transformer_decoder_torchrun.py::get_loss_quantized_llm
  代码操作：target_tokens = self.model.encode(target)

teacher forcing 与 token 交叉熵：
  models/transformer_quant.py::QuantOutputTransformer.forward
  train_transformer_decoder_torchrun.py::get_loss_quantized_llm
  代码操作：shift target token，start_token，Transformer(target, cond)，token_cross_entropy

下游恢复与评估：
  models/transformer_quant.py::decode_logits / generate
  train_transformer_decoder_torchrun.py::val_step_quantized_llm
  代码操作：argmax logits 或 generate token 后 tokenizer_decode，统计 val/loss、val/shift_mse、val/recon_mse
```

## 3、针对2中的技术方案，是否还有别的替代方案同样能完成发明目的

有。可采用以下替代方案或扩展方案实现相同或相近目的：

a）专家数量不限定为 2。对于 BPSK、QPSK、OFDM-BPSK、OFDM-QPSK、16QAM 等更多调制方式，可将专家数扩展为 3 个或更多，并允许多个调制方式共享同一专家。

b）循环周期性特征不限于本实施例中的二阶、四阶和延迟相关特征，也可采用循环谱峰值、循环频率能量、符号率估计、高阶累积量、循环自相关矩阵或其神经网络近似特征。

c）专家路由方式不限于硬路由，可采用软路由、随机硬路由、Gumbel-Softmax 路由、Top-k 路由或基于先验调制标签的半监督路由。

d）基础量化器和残差量化器不限于 FSQ，也可采用 VQ、RVQ、LFQ 或其他可微分离散量化方法。

e）下游模型不限于自回归 Transformer，也可使用非自回归 Transformer、扩散模型、状态空间模型或其他序列生成模型，但仍使用包含专家编号的 CycleSwitch 复合 token 作为目标离散表示。

f）训练目标可在现有 MSE、循环特征保持、专家均衡和熵正则基础上，增加 BER 近似损失、调制一致性损失、专家分离损失或循环谱保持损失。

## 4、本发明的技术关键点和欲保护点是什么

本发明的技术关键点和欲保护点包括：

1）一种在无线通信信号 codec/tokenizer 中引入循环周期性统计特征的机制。该机制在 token 级局部 IQ 片段上提取功率、二阶相位结构、四阶相位结构、共轭延迟相关和非共轭延迟相关等特征，并将其用于量化专家路由。

2）一种共享基础量化器与多专家残差量化器相结合的无线信号离散表征方法。共享基础量化器捕获跨调制共性，残差专家量化器根据循环周期性特征捕获 BPSK/QPSK 等调制方式的差异。

3）一种循环周期性引导的专家路由方法。路由网络同时接收神经编码潜变量和循环周期性特征，输出专家概率分布，并据此选择残差量化专家。

4）一种包含专家编号的复合 token 构造方法。该 token 由专家编号、残差量化索引和基础量化索引组合而成，使离散 token 显式携带 codec 专家选择信息。

5）一种循环周期性保持的 codec 训练目标。该目标不仅最小化输入与重构波形之间的 MSE，还约束重构信号与原始信号在循环周期性统计特征上的一致性，并通过专家均衡正则避免专家坍缩。

6）一种将上述 CycleSwitch codec/tokenizer 应用于下游无线信号分离的方法。该方法冻结训练好的 tokenizer，使用自回归 Transformer 从混合信号中预测干净目标信号的复合 token，再通过 CycleSwitch 解码器恢复目标 SOI。

7）本发明相较于固定 codec 的区别在于：固定 codec 只产生普通量化索引，而本发明通过循环周期性特征引导专家量化，并将专家编号写入 token；相较于普通波形回归模型，本发明产生可解释的调制自适应离散表征，便于下游 token 级信号分离和模型行为分析。
