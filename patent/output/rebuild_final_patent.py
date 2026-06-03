#!/usr/bin/env python
import csv
import math
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
TABLE_DIR = ROOT / "03_result_tables"
MD_PATH = ROOT / "最终润色版.md"

INTERFERENCES = ("cs2", "cs3", "cs5g1", "emi")
TRANSFER_TARGETS = ("cs3", "cs5g1", "emi")
MODULATIONS = ("bpsk", "qpsk")
SINRS = (-30, -27, -24, -21, -18, -15, -12, -9, -6, -3, 0)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits=6):
    return f"{float(value):.{digits}f}"


def key_sinr(value):
    return str(float(value))


def validate_keys(rows, expected, fields, name):
    seen = {tuple(r[field] if field != "sinr_db" else key_sinr(r[field]) for field in fields) for r in rows}
    missing = expected - seen
    extra = seen - expected
    if missing or extra:
        raise RuntimeError(f"{name} key mismatch: missing={missing}, extra={extra}")


def build_same_source_tables():
    cycle_path = TABLE_DIR / "cycle_switchcodec_ar_best_four_interference_raw.csv"
    wave_path = TABLE_DIR / "wavenet_last_four_interference_raw.csv"
    cycle_rows = read_csv(cycle_path)
    wave_rows = read_csv(wave_path)
    if len(cycle_rows) != 88:
        raise RuntimeError(f"CycleSwitch same-source expected 88 rows, got {len(cycle_rows)}")
    if len(wave_rows) != 88:
        raise RuntimeError(f"WaveNet same-source expected 88 rows, got {len(wave_rows)}")
    expected = {
        (interference, modulation, key_sinr(sinr))
        for interference in INTERFERENCES
        for modulation in MODULATIONS
        for sinr in SINRS
    }
    validate_keys(cycle_rows, expected, ("interference", "modulation", "sinr_db"), "CycleSwitch same-source")
    validate_keys(wave_rows, expected, ("interference", "modulation", "sinr_db"), "WaveNet same-source")
    cycle = {(r["interference"], r["modulation"], key_sinr(r["sinr_db"])): r for r in cycle_rows}
    wave = {(r["interference"], r["modulation"], key_sinr(r["sinr_db"])): r for r in wave_rows}

    long_rows = []
    wide_rows = []
    for interference in INTERFERENCES:
        for modulation in MODULATIONS:
            for sinr in SINRS:
                c = cycle[(interference, modulation, key_sinr(sinr))]
                w = wave[(interference, modulation, key_sinr(sinr))]
                long_rows.extend(
                    [
                        {
                            "model": "CycleSwitch+AR",
                            "interference": interference,
                            "modulation": modulation.upper(),
                            "sinr_db": sinr,
                            "mse": c["mse"],
                            "msedb": c["msedb"],
                            "ber": c["ber"],
                            "checkpoint": Path(c["checkpoint_path"]).name,
                        },
                        {
                            "model": "WaveNet",
                            "interference": interference,
                            "modulation": modulation.upper(),
                            "sinr_db": sinr,
                            "mse": w["mse"],
                            "msedb": w["msedb"],
                            "ber": w["ber"],
                            "checkpoint": Path(w["checkpoint_path"]).name,
                        },
                    ]
                )
                wide_rows.append(
                    {
                        "interference": interference,
                        "modulation": modulation.upper(),
                        "sinr_db": sinr,
                        "cycle_msedb": c["msedb"],
                        "cycle_ber": c["ber"],
                        "wavenet_msedb": w["msedb"],
                        "wavenet_ber": w["ber"],
                    }
                )
    write_csv(
        TABLE_DIR / "four_interference_same_source_full.csv",
        long_rows,
        ["model", "interference", "modulation", "sinr_db", "mse", "msedb", "ber", "checkpoint"],
    )
    write_csv(
        TABLE_DIR / "four_interference_same_source_full_wide.csv",
        wide_rows,
        ["interference", "modulation", "sinr_db", "cycle_msedb", "cycle_ber", "wavenet_msedb", "wavenet_ber"],
    )

    md = [
        "#### 2.3.4 同源测试逐 SINR 结果",
        "",
        "下列表格列出同源测试的完整逐 SINR 结果。表中 CycleSwitch+AR 表示本发明实施例模型，WaveNet 表示波形监督学习基线；MSEDB 按式（27）由 MSE 换算得到。",
        "",
    ]
    for interference in INTERFERENCES:
        for modulation in MODULATIONS:
            rows = [r for r in wide_rows if r["interference"] == interference and r["modulation"] == modulation.upper()]
            md.extend(
                [
                    f"表 {interference}-{modulation.upper()} 同源测试结果",
                    "",
                    "| SINR(dB) | CycleSwitch+AR MSEDB | CycleSwitch+AR BER | WaveNet MSEDB | WaveNet BER |",
                    "|---:|---:|---:|---:|---:|",
                ]
            )
            for r in rows:
                md.append(
                    f"| {r['sinr_db']} | {fmt(r['cycle_msedb'])} | {fmt(r['cycle_ber'])} | {fmt(r['wavenet_msedb'])} | {fmt(r['wavenet_ber'])} |"
                )
            md.append("")
    text = "\n".join(md).rstrip() + "\n"
    (TABLE_DIR / "four_interference_same_source_full.md").write_text(text, encoding="utf-8")
    return text


def build_zero_shot_tables():
    raw_path = TABLE_DIR / "zero_shot_cs2_to_cs3_cs5g1_emi_all_raw.csv"
    mixed_path = TABLE_DIR / "zero_shot_cs2_to_cs3_cs5g1_emi_mixed_by_sinr.csv"
    raw_rows = read_csv(raw_path)
    mixed_rows = read_csv(mixed_path)
    if len(raw_rows) != 132:
        raise RuntimeError(f"zero-shot all raw expected 132 rows, got {len(raw_rows)}")
    if len(mixed_rows) != 66:
        raise RuntimeError(f"zero-shot mixed expected 66 rows, got {len(mixed_rows)}")
    raw_expected = {
        (model, "cs2", target, modulation, key_sinr(sinr))
        for model in ("cycle_switchcodec_ar", "wavenet")
        for target in TRANSFER_TARGETS
        for modulation in MODULATIONS
        for sinr in SINRS
    }
    validate_keys(
        raw_rows,
        raw_expected,
        ("model_kind", "train_interference", "test_interference", "modulation", "sinr_db"),
        "zero-shot raw",
    )
    if {r["is_zero_shot"] for r in raw_rows} != {"True"}:
        raise RuntimeError("zero-shot raw has non-True is_zero_shot values")
    mixed_expected = {
        (model, "cs2", target, key_sinr(sinr))
        for model in ("cycle_switchcodec_ar", "wavenet")
        for target in TRANSFER_TARGETS
        for sinr in SINRS
    }
    validate_keys(mixed_rows, mixed_expected, ("model_kind", "train_interference", "test_interference", "sinr_db"), "zero-shot mixed")
    if {r["mixed_definition"] for r in mixed_rows} != {"mean_bpsk_qpsk_50_50"}:
        raise RuntimeError("unexpected mixed definition")

    raw = {
        (r["model_kind"], r["test_interference"], r["modulation"], key_sinr(r["sinr_db"])): r
        for r in raw_rows
    }
    mixed = {
        (r["model_kind"], r["test_interference"], key_sinr(r["sinr_db"])): r
        for r in mixed_rows
    }

    md = [
        "#### 2.3.5 zero-shot 迁移测试逐 SINR 结果",
        "",
        "zero-shot 迁移测试使用在 cs2 干扰源上训练得到的模型，直接测试 cs3、cs5g1 和 emi 三类未作为该模型训练干扰源的测试集。下列表格先给出 BPSK 与 QPSK 分调制结果，再给出两类调制按 50/50 合并的 mixed 结果。",
        "",
    ]
    label = {"cycle_switchcodec_ar": "CycleSwitch+AR", "wavenet": "WaveNet"}
    for target in TRANSFER_TARGETS:
        for modulation in MODULATIONS:
            md.extend(
                [
                    f"表 cs2->{target}-{modulation.upper()} zero-shot 迁移测试结果",
                    "",
                    "| SINR(dB) | CycleSwitch+AR MSEDB | CycleSwitch+AR BER | WaveNet MSEDB | WaveNet BER |",
                    "|---:|---:|---:|---:|---:|",
                ]
            )
            for sinr in SINRS:
                c = raw[("cycle_switchcodec_ar", target, modulation, key_sinr(sinr))]
                w = raw[("wavenet", target, modulation, key_sinr(sinr))]
                md.append(
                    f"| {sinr} | {fmt(c['msedb'])} | {fmt(c['ber'])} | {fmt(w['msedb'])} | {fmt(w['ber'])} |"
                )
            md.append("")

    md.extend(
        [
            "#### 2.3.6 zero-shot mixed BPSK/QPSK 汇总结果",
            "",
            "mixed 指标按照相同模型、相同目标干扰源和相同 SINR 下 BPSK 与 QPSK 两个测试子集各占 50% 的方式计算。mixed MSE 与 mixed BER 为算术平均，mixed MSEDB 由 mixed MSE 按式（27）重新换算，而不是直接对两个 MSEDB 数值求平均。",
            "",
        ]
    )
    for target in TRANSFER_TARGETS:
        md.extend(
            [
                f"表 cs2->{target} zero-shot mixed 迁移测试结果",
                "",
                "| SINR(dB) | CycleSwitch+AR mixed MSEDB | CycleSwitch+AR mixed BER | WaveNet mixed MSEDB | WaveNet mixed BER |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for sinr in SINRS:
            c = mixed[("cycle_switchcodec_ar", target, key_sinr(sinr))]
            w = mixed[("wavenet", target, key_sinr(sinr))]
            md.append(
                f"| {sinr} | {fmt(c['mixed_msedb'])} | {fmt(c['mixed_ber'])} | {fmt(w['mixed_msedb'])} | {fmt(w['mixed_ber'])} |"
            )
        md.append("")
    text = "\n".join(md).rstrip() + "\n"
    (TABLE_DIR / "zero_shot_full_tables.md").write_text(text, encoding="utf-8")
    return text


METHOD_AND_EXPERIMENT = r"""
### 2.2 本发明提供的完整技术方案

本发明的实施例包括两个相互配合的处理阶段。第一阶段为 CycleSwitch codec/tokenizer，其对干净目标通信信号进行神经编解码和离散化，输出包含专家编号、共享基础量化索引和残差量化索引的复合 token。第二阶段为自回归（Autoregressive，AR）Transformer 下游分离模型，其冻结前述 tokenizer，并在含干扰混合信号条件下预测目标感兴趣信号（Signal of Interest，SOI）的复合 token 序列，再由同一 tokenizer 的解码器恢复目标波形。

参见图1，本实施例的总体流程为：目标 SOI 波形首先转换为同相/正交（In-phase/Quadrature，IQ）交织序列；CycleSwitch codec/tokenizer 在 token 级局部片段上提取循环周期性统计特征，并将该特征与编码器潜变量共同输入专家路由；量化器先执行共享有限标量量化（Finite Scalar Quantization，FSQ），再对基础量化残差执行多专家残差 FSQ；编码阶段将专家编号、残差索引和基础索引组合为复合 token。下游阶段中，AR Transformer 以混合信号窗口特征为条件，通过 teacher forcing 训练，并在测试时自回归生成目标 SOI 的复合 token。

![模型架构预览](02_model_figures/model_architecture.png)

#### 2.2.1 CycleSwitch codec/tokenizer 技术方案

CycleSwitch codec/tokenizer 面向复基带 IQ 信号。令 $B$ 为批量大小，$L$ 为单条复基带信号的采样点数，$b$ 为批量索引，$n$ 为采样点索引，$I_{b,n}$ 为同相分量，$Q_{b,n}$ 为正交分量，$j$ 为虚数单位，则复基带采样点表示为：

$$
s_{b,n}=I_{b,n}+jQ_{b,n},\quad b=1,\ldots,B,\quad n=0,\ldots,L-1 \qquad\text{(1)}
$$

其中，$s_{b,n}$ 为第 $b$ 条信号的第 $n$ 个复采样点。为适配实值神经网络输入，令 $x$ 为 IQ 交织实数张量，$x_{b,m}$ 为第 $m$ 个实数位置的取值，则：

$$
x\in\mathbb{R}^{B\times 2L},\quad x_{b,2n}=I_{b,n},\quad x_{b,2n+1}=Q_{b,n} \qquad\text{(2)}
$$

其中，偶数位置保存 I 分量，奇数位置保存 Q 分量。令 $P$ 为初始补丁通道数，$C$ 为编码器通道层数，$T$ 为 token 数，$S$ 为每个 token 对应的复采样点数，则代码中的 token 数关系为：

$$
T=\frac{2L}{P\cdot 2^{C-1}},\quad S=\frac{L}{T} \qquad\text{(3)}
$$

其中，$P\cdot 2^{C-1}$ 对应编码器从 IQ 交织输入到 token 序列的总步幅。令 $t$ 为 token 索引，$q$ 为 token 内局部采样索引，则第 $t$ 个 token 对应的局部复片段为：

$$
s_{b,t,q}=s_{b,tS+q},\quad t=0,\ldots,T-1,\quad q=0,\ldots,S-1 \qquad\text{(4)}
$$

在每个局部片段上，CycleSwitch 特征提取器计算 5 维循环周期性特征。令 $\epsilon$ 为防止除零的正数常量，$R_s$ 为每符号采样点数，$\Delta=\min(\max(\lfloor R_s/2\rfloor,1),S-1)$ 为实现中采用的延迟量，$|\cdot|$ 为复数模，$(\cdot)^*$ 为共轭运算，$\operatorname{mean}_{q}$ 为沿 token 内采样点求平均，则：

$$
\begin{aligned}
P_{b,t} &= \operatorname{mean}_{q}|s_{b,t,q}|^2,\\
M4_{b,t} &= \operatorname{mean}_{q}|s_{b,t,q}|^4,\\
\rho2_{b,t} &= \frac{|\operatorname{mean}_{q}s_{b,t,q}^2|}{P_{b,t}+\epsilon},\\
\rho4_{b,t} &= \frac{|\operatorname{mean}_{q}s_{b,t,q}^4|}{M4_{b,t}+\epsilon},\\
C^*_{b,t}(\Delta) &= \frac{|\operatorname{mean}_{q}s_{b,t,q+\Delta}s^*_{b,t,q}|}{P_{b,t}+\epsilon},\\
C_{b,t}(\Delta) &= \frac{|\operatorname{mean}_{q}s_{b,t,q+\Delta}s_{b,t,q}|}{P_{b,t}+\epsilon}
\end{aligned}
\qquad\text{(5)}
$$

其中，$P_{b,t}$ 为平均功率，$M4_{b,t}$ 为四阶幅度矩，$\rho2_{b,t}$ 和 $\rho4_{b,t}$ 分别对应二阶和四阶相位结构，$C^*_{b,t}(\Delta)$ 和 $C_{b,t}(\Delta)$ 分别对应共轭延迟相关和非共轭延迟相关。上述六个中间量在实现中被组织为 5 维路由特征向量：

$$
f_{b,t}=[\log(P_{b,t}+\epsilon),\rho2_{b,t},\rho4_{b,t},C^*_{b,t}(\Delta),C_{b,t}(\Delta)] \qquad\text{(6)}
$$

其中，$\log(\cdot)$ 为自然对数，方括号表示特征拼接。令 $E_\theta$ 为编码器，$d$ 为潜变量维度，$z_{b,t}$ 为第 $t$ 个 token 的潜变量，则：

$$
z=E_\theta(x),\quad z\in\mathbb{R}^{B\times T\times d} \qquad\text{(7)}
$$

其中，$z$ 是编码器输出并经维度重排得到的 token 级潜变量。量化阶段先执行共享 FSQ。令 $Q_0$ 为共享基础量化器，$\mathrm{base}_{b,t}$ 为基础量化结果，$r_{b,t}$ 为基础量化残差，则：

$$
\mathrm{base}_{b,t}=Q_0(z_{b,t}),\quad r_{b,t}=z_{b,t}-\mathrm{base}_{b,t} \qquad\text{(8)}
$$

其中，$Q_0(\cdot)$ 对所有 token 和调制样本共享。专家路由网络将潜变量和循环特征拼接后输出专家概率。令 $g_\phi$ 为路由网络，$K$ 为专家数量，$\tau_r$ 为路由温度，$\pi_{b,t,k}$ 为第 $k$ 个专家的概率，则：

$$
\pi_{b,t}=\operatorname{softmax}(g_\phi([z_{b,t},f_{b,t}])/\tau_r) \qquad\text{(9)}
$$

其中，$\operatorname{softmax}$ 将路由输出归一化为 $K$ 维概率分布。训练前向阶段在启用随机硬路由时从 $\pi_{b,t}$ 中采样专家编号；编码阶段采用最大概率专家。令 $e_{b,t}$ 为专家编号，则编码阶段满足：

$$
e_{b,t}=\arg\max_{k\in\{0,\ldots,K-1\}}\pi_{b,t,k} \qquad\text{(10)}
$$

其中，$e_{b,t}$ 的取值范围为 $0$ 至 $K-1$。令 $Q_k$ 为第 $k$ 个残差 FSQ 专家，$a^{in}_k$、$b^{in}_k$ 为输入尺度和平移参数，$a^{out}_k$、$b^{out}_k$ 为输出尺度和平移参数，$\mathrm{code}_{b,t,k}$ 为第 $k$ 个专家的中间码字，$\mathrm{out}_{b,t,k}$ 为该专家映射回残差空间后的输出，则：

$$
\begin{aligned}
\mathrm{code}_{b,t,k} &= Q_k(r_{b,t}\cdot \exp(a^{in}_k)+b^{in}_k),\\
\mathrm{out}_{b,t,k} &= \mathrm{code}_{b,t,k}\cdot \exp(a^{out}_k)+b^{out}_k
\end{aligned}
\qquad\text{(11)}
$$

其中，$\exp(\cdot)$ 为指数函数。硬路由实现采用 one-hot 权重并保留直通梯度。令 $\operatorname{onehot}(e_{b,t})_k$ 为由专家编号确定的 one-hot 权重，$\operatorname{sg}(\cdot)$ 表示停止梯度，$w_{b,t,k}$ 为实际聚合权重，$\mathrm{residual\_q}_{b,t}$ 为残差量化结果，$zq_{b,t}$ 为最终量化潜变量，则：

$$
w_{b,t,k}=\operatorname{onehot}(e_{b,t})_k+\pi_{b,t,k}-\operatorname{sg}(\pi_{b,t,k}),\quad
\mathrm{residual\_q}_{b,t}=\sum_{k=0}^{K-1}w_{b,t,k}\mathrm{out}_{b,t,k},\quad
zq_{b,t}=\mathrm{base}_{b,t}+\mathrm{residual\_q}_{b,t} \qquad\text{(12)}
$$

其中，直通项使前向选择表现为硬专家选择，同时使路由概率获得梯度。编码阶段将专家编号、残差量化索引和基础量化索引组合为单一复合 token。令 $\mathrm{base\_idx}_{b,t}$ 为基础索引，$\mathrm{residual\_idx}_{b,t}$ 为残差索引，$V_{base}$ 为基础码本大小，$V_{residual}$ 为残差码本大小，$\mathrm{token}_{b,t}$ 为复合 token，则：

$$
\mathrm{token}_{b,t}=((e_{b,t}\cdot V_{residual})+\mathrm{residual\_idx}_{b,t})\cdot V_{base}+\mathrm{base\_idx}_{b,t} \qquad\text{(13)}
$$

其中，$\mathrm{base\_idx}_{b,t}\in[0,V_{base}-1]$，$\mathrm{residual\_idx}_{b,t}\in[0,V_{residual}-1]$。令 $l^{base}_i$ 和 $l^{residual}_i$ 分别为基础 FSQ 与残差 FSQ 在第 $i$ 个潜变量维度的离散 level 数，$V_{total}$ 为复合词表大小，则：

$$
V_{base}=\prod_{i=1}^{d}l^{base}_i,\quad V_{residual}=\prod_{i=1}^{d}l^{residual}_i,\quad V_{total}=K\cdot V_{residual}\cdot V_{base} \qquad\text{(14)}
$$

其中，$V_{total}$ 即下游 AR Transformer 的输出词表大小。解码时，复合 token 按照式（13）的逆过程解析。令 $\mathrm{tmp}_{b,t}$ 为中间整数变量，$\bmod$ 为取余，$\lfloor\cdot\rfloor$ 为向下取整，则：

$$
\begin{aligned}
\mathrm{base\_idx}_{b,t} &= \mathrm{token}_{b,t}\bmod V_{base},\\
\mathrm{tmp}_{b,t} &= \left\lfloor\frac{\mathrm{token}_{b,t}}{V_{base}}\right\rfloor,\\
\mathrm{residual\_idx}_{b,t} &= \mathrm{tmp}_{b,t}\bmod V_{residual},\\
e_{b,t} &= \left\lfloor\frac{\mathrm{tmp}_{b,t}}{V_{residual}}\right\rfloor
\end{aligned}
\qquad\text{(15)}
$$

其中，解析得到的 $e_{b,t}$、$\mathrm{residual\_idx}_{b,t}$ 和 $\mathrm{base\_idx}_{b,t}$ 与编码组合规则一一对应。令 $Q_0^{-1}$ 为基础索引反量化过程，$Q_{expert}^{-1}$ 为由专家编号和残差索引确定的残差反量化过程，则：

$$
zq_{b,t}=Q_0^{-1}(\mathrm{base\_idx}_{b,t})+Q_{expert}^{-1}(\mathrm{residual\_idx}_{b,t},e_{b,t}) \qquad\text{(16)}
$$

其中，$zq_{b,t}$ 为恢复的量化潜变量。令 $D_\theta$ 为解码器，$\hat{x}$ 为恢复后的 IQ 交织序列，则：

$$
\hat{x}=D_\theta(zq),\quad \hat{x}\in\mathbb{R}^{B\times 2L} \qquad\text{(17)}
$$

其中，$\hat{x}$ 与式（2）中的 $x$ 具有相同维度。codec/tokenizer 训练时，模型前向返回重构波形和辅助损失，训练脚本以重构均方误差加权辅助损失进行优化。令 $\mathcal{L}_{codec}$ 为训练损失，$\mathcal{L}_{aux}$ 为辅助损失，$w_q$ 为辅助损失权重，$F(\cdot)$ 为式（6）对应的循环特征提取过程，$U$ 为 $K$ 个专家上的均匀分布，$\operatorname{KL}$ 为库尔贝克-莱布勒散度（Kullback-Leibler Divergence，KL），$H$ 为熵函数，则：

$$
\begin{aligned}
\mathcal{L}_{codec} &= \operatorname{MSE}(\hat{x},x)+w_q\mathcal{L}_{aux},\\
\mathcal{L}_{aux} &= \lambda_{cycle}\|F(\hat{x})-F(x)\|_1+\lambda_{balance}\operatorname{KL}(\operatorname{mean}_{b,t}(\pi_{b,t})\|U)-\lambda_{entropy}\operatorname{mean}_{b,t}H(\pi_{b,t})
\end{aligned}
\qquad\text{(18)}
$$

其中，$\lambda_{cycle}$、$\lambda_{balance}$ 和 $\lambda_{entropy}$ 分别为循环特征保持、专家均衡和专家熵项的权重，$\|\cdot\|_1$ 为一范数。该式与当前训练实现一致；验证阶段仅报告重构损失，不把辅助损失作为验证损失。

#### 2.2.2 AR Transformer 下游信号分离技术方案

下游分离阶段冻结已训练的 CycleSwitch tokenizer。令 $\mathrm{SOI}_{b}$ 为干净目标信号，$\mathrm{interference}_{b}$ 为干扰信号，$\mathrm{mixture}_{b}$ 为混合信号，$\mathrm{target}_{b}$ 为监督目标，则训练样本满足：

$$
\mathrm{mixture}_{b}=\mathrm{SOI}_{b}+\mathrm{interference}_{b},\quad \mathrm{target}_{b}=\mathrm{SOI}_{b} \qquad\text{(19)}
$$

其中，$\mathrm{mixture}_{b}$ 是模型输入，$\mathrm{target}_{b}$ 是干净 SOI 波形。令 $\operatorname{Encode}_{CS}$ 为冻结的 CycleSwitch 编码和复合 token 生成过程，$y_b$ 为目标 token 序列，则：

$$
y_b=\operatorname{Encode}_{CS}(\mathrm{target}_{b}),\quad y_b=(y_{b,0},\ldots,y_{b,T-1}) \qquad\text{(20)}
$$

其中，$y_{b,t}$ 是第 $t$ 个复合 token。下游模型不对混合信号进行 token 化，而是按窗口和上下文生成条件特征。令 $\operatorname{WindowContext}(\cdot)$ 为混合信号窗口化与上下文拼接过程，$\mathrm{cond}_{b}$ 为条件特征，则：

$$
\mathrm{cond}_{b}=\operatorname{WindowContext}(\mathrm{mixture}_{b}) \qquad\text{(21)}
$$

其中，窗口大小和左右上下文长度由下游配置确定。训练时采用 teacher forcing。令 $y^{in}_{b}$ 为右移后的输入 token 序列，$\mathrm{start\_token}$ 为起始标记，$\operatorname{Transformer}$ 为编码器-解码器 Transformer，$\mathrm{logits}_{b}$ 为输出 logits，则：

$$
y^{in}_{b}=\operatorname{shift\_right}(y_b),\quad y^{in}_{b,0}=\mathrm{start\_token},\quad \mathrm{logits}_{b}=\operatorname{Transformer}(y^{in}_{b},\mathrm{cond}_{b}) \qquad\text{(22)}
$$

其中，$\mathrm{logits}_{b}$ 的最后一维大小为复合词表大小。下游训练损失为 token 交叉熵：

$$
\mathcal{L}_{AR}=\operatorname{CrossEntropy}(\mathrm{logits},y) \qquad\text{(23)}
$$

其中，$\mathrm{logits}$ 和 $y$ 分别表示批量内的预测分数和目标 token。验证时可对 logits 取最大概率 token 后直接解码，用于计算 shift MSE：

$$
\hat{x}^{shift}_{b}=\operatorname{Decode}_{CS}((\arg\max(\mathrm{logits}_{b,0}),\ldots,\arg\max(\mathrm{logits}_{b,T-1}))) \qquad\text{(24)}
$$

其中，$\operatorname{Decode}_{CS}$ 为冻结 CycleSwitch 解码器。测试推理时不使用真实历史 token，而是自回归生成完整 token 序列：

$$
\hat{y}_{b}=\operatorname{Transformer.generate}(\mathrm{cond}_{b}),\quad \hat{x}^{SOI}_{b}=\operatorname{Decode}_{CS}(\hat{y}_{b}) \qquad\text{(25)}
$$

其中，$\hat{x}^{SOI}_{b}$ 是最终恢复的目标 SOI 波形。测试指标包括均方误差（Mean Squared Error，MSE）、均方误差分贝值（MSE Decibel，MSEDB）和误码率（Bit Error Rate，BER）。令 $\hat{x}^{SOI}_{b,m}$ 为恢复信号在 IQ 交织位置 $m$ 的取值，$x^{SOI}_{b,m}$ 为目标 SOI 对应取值，则：

$$
\operatorname{MSE}=\frac{1}{B\cdot2L}\sum_{b=1}^{B}\sum_{m=0}^{2L-1}(\hat{x}^{SOI}_{b,m}-x^{SOI}_{b,m})^2 \qquad\text{(26)}
$$

其中，$m$ 为实数序列位置索引。MSEDB 定义为：

$$
\mathrm{MSEDB}=-10\log_{10}(\operatorname{MSE}) \qquad\text{(27)}
$$

其中，$\log_{10}$ 为以 10 为底的对数。BER 由 BPSK/QPSK 解调后的比特与目标比特比较得到，二者均只作为评估指标。

### 2.3 实施参数、实验设计与验证结果

本节按照数据集、模型、测试协议、评价指标和结果的顺序说明实验设置。该组织方式参照射频信号分离论文中常用的实验表述方式，但数值仅采用本项目本地脚本导出的结果。

#### 2.3.1 模型和参数选择

本实施例中，CycleSwitch codec/tokenizer 输入复基带信号长度为 2560，IQ 交织长度为 5120，token 数为 160，补丁通道数为 8，编码器通道为 128、256、256，潜变量维度为 3，基础 FSQ levels 为 6、4、3，残差 FSQ levels 为 3、3、3，专家数为 2，每符号采样点为 16。由式（14）可得 $V_{base}=72$、$V_{residual}=27$、$V_{total}=3888$。

下游 AR Transformer 使用冻结的 CycleSwitch tokenizer，encoder/decoder 层数为 14/14，embedding 维度为 768，attention heads 为 12，最大 token 长度为 160，输出词表大小为 3888。本发明模型采用验证损失最优的模型参数；WaveNet 基线采用末次模型参数，以固定口径进行比较。

#### 2.3.2 数据集和测试协议

训练目标信号为 BPSK 与 QPSK 混合 SOI，干扰源包括 cs2、cs3、cs5g1 和 emi。同源测试中，模型训练干扰源与测试干扰源相同；zero-shot 迁移测试中，模型在 cs2 干扰源上训练，直接迁移到 cs3、cs5g1 和 emi 测试集。测试集对 BPSK 和 QPSK 分别构造逐 SINR 子集，每个子集覆盖 -30 dB 至 0 dB 的 11 个 SINR 点，步长为 3 dB。zero-shot mixed 指标按同一模型、同一目标干扰源和同一 SINR 下 BPSK 与 QPSK 各 50% 的权重计算。

表1 实验设置

| 项目 | 内容 |
|---|---|
| SOI 数据 | BPSK 与 QPSK 混合目标信号 |
| 干扰源 | cs2、cs3、cs5g1、emi |
| 同源测试 | 训练干扰源与测试干扰源相同 |
| zero-shot 测试 | cs2 训练模型迁移到 cs3、cs5g1、emi |
| 测试调制 | BPSK、QPSK 分开测试，并计算 50/50 mixed 指标 |
| 测试 SINR | -30、-27、-24、-21、-18、-15、-12、-9、-6、-3、0 dB |
| 评价指标 | MSEDB、BER |

#### 2.3.3 评价指标和表格口径

MSEDB 按式（27）由 MSE 换算得到；BER 由恢复波形和目标波形解调后的比特序列计算得到。下列表格完整列出逐 SINR 结果，不使用图形化曲线，也不对未完成或未导出的实验进行推测。对于 mixed 表，MSE 和 BER 先在 BPSK/QPSK 两个子集上做 50/50 平均，MSEDB 再由平均 MSE 重新换算。
"""


REPLACEMENT_SUFFIX = """## 3、针对2中的技术方案，是否还有别的替代方案同样能完成发明目的

有。以下替代方案均作为可选实施方式，不表示当前实验实施例已经全部采用。

a）专家数量可根据目标调制类型数量和模型容量进行调整；当前实施例采用 2 个专家。

b）循环周期性特征可在当前 5 维特征基础上扩展为循环谱峰值、循环自相关矩阵或高阶累积量等特征，但应在实施时同步调整路由网络输入维度。

c）在保持复合 token 结构的前提下，基础量化器和残差量化器可替换为其他离散量化模块；当前实施例采用 FSQ。

d）下游序列模型可替换为其他能够预测离散 token 序列的条件生成模型；当前实施例采用 AR Transformer。

e）训练目标可在当前 MSE、循环特征保持、专家均衡和熵约束基础上增加其他可微分约束；新增约束应以实现代码和实验结果为依据。

## 4、本发明的技术关键点和欲保护点是什么

本发明预保护的技术关键点包括以下四个方面：

1）一种在无线通信信号 codec/tokenizer 中引入 token 级循环平稳统计特征的机制。该机制在局部 IQ 片段上提取平均功率、二阶相位结构、四阶相位结构、共轭延迟相关和非共轭延迟相关等特征，并将上述特征作为神经编解码过程中的结构化输入。

2）一种循环特征引导的专家路由、共享基础量化与多专家残差量化组合机制。该机制先通过共享基础量化器表示跨调制方式的共性波形结构，再根据潜变量和循环周期性特征选择残差量化专家。

3）一种包含专家编号、基础量化索引和残差量化索引的复合 token 构造与解析方法。该方法将三类索引编码为单一离散 token，并在解码时按逆过程解析恢复三类索引。

4）一种将冻结 CycleSwitch tokenizer 与 AR Transformer 结合的无线信号分离方法。该方法在下游阶段冻结已训练的 tokenizer，由 AR Transformer 根据含干扰混合信号预测干净 SOI 的复合 token 序列，再通过 CycleSwitch 解码器恢复目标信号。
"""


def rebuild_markdown():
    original = MD_PATH.read_text(encoding="utf-8")
    prefix = original[: original.index("### 2.2 本发明提供的完整技术方案")]
    same_source = build_same_source_tables()
    zero_shot = build_zero_shot_tables()
    final = prefix.rstrip() + "\n\n" + METHOD_AND_EXPERIMENT.strip() + "\n\n" + same_source.strip() + "\n\n" + zero_shot.strip() + "\n\n" + REPLACEMENT_SUFFIX.strip() + "\n"
    MD_PATH.write_text(final, encoding="utf-8")
    return final


def write_reports(text):
    nums = [int(x) for x in re.findall(r"\\text\{\((\d+)\)\}", text)]
    (ROOT / "09_code_consistency_final_review.md").write_text(
        "# 最终稿代码一致性核查\n\n"
        "- CycleSwitch token 级循环特征：正文式（5）和式（6）对应 `CycleFeatureExtractor` 的 log power、rho2、rho4、共轭延迟相关、非共轭延迟相关五维输出。\n"
        "- 专家路由：正文式（9）至式（12）对应路由网络 softmax、训练阶段随机硬路由/直通梯度、编码阶段 argmax 路由和残差专家聚合。\n"
        "- 复合 token：正文式（13）至式（16）对应专家编号、残差索引、基础索引的整数编码与解析。\n"
        "- 下游 AR Transformer：正文式（20）至式（25）对应冻结 CycleSwitch tokenizer、teacher forcing 交叉熵训练、argmax 验证解码和 generate 推理。\n"
        "- WaveNet 基线：正文仅作为波形监督学习基线描述，不写入 token 或循环路由机制。\n"
        "- 专利正文未写入源码路径或代码对应表；代码证据仅保留在本核查报告中。\n",
        encoding="utf-8",
    )
    (ROOT / "10_experiment_table_source_report.md").write_text(
        "# 实验表格来源报告\n\n"
        "- 同源 CycleSwitch+AR raw：`patent/output/03_result_tables/cycle_switchcodec_ar_best_four_interference_raw.csv`，88 行。\n"
        "- 同源 WaveNet raw：`patent/output/03_result_tables/wavenet_last_four_interference_raw.csv`，88 行。\n"
        "- 同源合并长表：`patent/output/03_result_tables/four_interference_same_source_full.csv`，176 行。\n"
        "- zero-shot raw：`patent/output/03_result_tables/zero_shot_cs2_to_cs3_cs5g1_emi_all_raw.csv`，132 行。\n"
        "- zero-shot mixed：`patent/output/03_result_tables/zero_shot_cs2_to_cs3_cs5g1_emi_mixed_by_sinr.csv`，66 行。\n"
        "- 正文没有生成或引用 plots；`patent/output/04_result_plots/` 应保持为空。\n",
        encoding="utf-8",
    )
    contiguous = nums == list(range(1, len(nums) + 1))
    (ROOT / "05_formula_conversion_report.md").write_text(
        "# Word 公式转换报告\n\n"
        "- 正文来源：`patent/output/最终润色版.md`。\n"
        "- Word 输出：`patent/output/最终润色版.docx`。\n"
        f"- 展示公式数量：{len(nums)}。\n"
        f"- 公式编号连续：{contiguous}。\n"
        "- 公式采用 pandoc 转换为 Word OMML；转换后的 DOCX 需继续执行 zip/XML 检查。\n",
        encoding="utf-8",
    )
    (ROOT / "07_final_polish_summary.md").write_text(
        "# 最终严谨重构摘要\n\n"
        "- 方法章节已按代码实现重构，删除未由代码支撑的机制性扩展表述。\n"
        "- 实验章节已按论文式结构重写，纳入同源测试和 cs2 到 cs3/cs5g1/emi 的 zero-shot 迁移测试。\n"
        "- 正文采用全量逐 SINR 表；所有数值来自 CSV。\n"
        "- 未生成 plots，未修改原始数据、checkpoint、训练代码或专利模板。\n",
        encoding="utf-8",
    )


def main():
    text = rebuild_markdown()
    write_reports(text)
    print(f"Wrote {MD_PATH}")


if __name__ == "__main__":
    main()
