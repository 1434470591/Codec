#!/usr/bin/env python
"""Python-only final patent document generator.

This script rebuilds the final patent Markdown, recomputes dB metrics, and
generates a DOCX with python-docx/lxml only. It intentionally does not call
pandoc, LibreOffice, or any PDF exporter.
"""

from __future__ import annotations

import csv
import importlib.util
import math
import re
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable
from xml.sax.saxutils import escape as xml_escape

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from lxml import etree


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
TABLE_DIR = ROOT / "03_result_tables"
PLOT_DIR = ROOT / "04_result_plots"
FIGURE_PATH = ROOT / "02_model_figures" / "model_architecture.png"
MD_PATH = ROOT / "最终润色版.md"
DOCX_PATH = ROOT / "最终润色版.docx"
PDF_PATH = ROOT / "最终润色版.pdf"
REBUILD_SCRIPT = ROOT / "rebuild_final_patent.py"

INTERFERENCES = ("cs2", "cs3", "cs5g1", "emi")
TRANSFER_TARGETS = ("cs3", "cs5g1", "emi")
MODULATIONS = ("bpsk", "qpsk")
SINRS = (-30, -27, -24, -21, -18, -15, -12, -9, -6, -3, 0)
MODEL_KINDS = ("cycle_switchcodec_ar", "wavenet")

FORBIDDEN_DOCX_TOKENS = (
    "$",
    "\\frac",
    "\\begin",
    "\\end",
    "\\tag",
    "\\text",
    "\\operatorname",
)


PREFIX = """# 技术交底书

案号：待填写

交底书名称：一种循环平稳感知的多专家无线通信信号编解码及分离方法

发明人：待填写

中国电子科技集团公司第七研究所

撰写人：待填写

撰写人电话：待填写

E-mail：待填写

## 1、相关技术背景（背景技术），与本发明最相近似的现有实现方案（现有技术）

### 1.1 背景技术

在射频（Radio Frequency，RF）通信、频谱感知、电子侦察、认知无线电和复杂电磁环境信号处理中，接收端常需要从含干扰的复基带同相/正交（In-phase/Quadrature，IQ）信号中恢复目标通信信号。目标感兴趣信号（Signal of Interest，SOI）可以采用二进制相移键控（Binary Phase Shift Keying，BPSK）、正交相移键控（Quadrature Phase Shift Keying，QPSK）等数字调制方式，干扰源可以来自不同通信系统、共信道信号、宽带噪声或非合作发射源。由于目标信号与干扰信号可能在时间和频率上重叠，单纯依靠固定滤波器或直接波形回归模型，往往难以同时兼顾重构误差、误码率和跨干扰源迁移能力。

数字通信信号通常具有由符号率、脉冲成形、载波、星座结构和过采样率引入的周期性统计特征。循环平稳理论表明，通信信号虽然在瞬时统计上可能呈非平稳形式，但在循环频率、谱相关、延迟相关以及高阶统计量上可能呈现周期性重复结构。不同调制方式的相位集合和星座对称性不同，例如 BPSK 与 QPSK 在二阶相位结构、四阶相位结构和延迟相关特征上存在差异，因此这些循环周期性统计量可作为区分调制结构和指导信号表征学习的依据。

近年来，神经编解码器/分词器（codec/tokenizer）被用于将连续 IQ 波形压缩为离散标记（token），并由 Transformer 等序列模型执行信号恢复或分离任务。该思路可以降低下游模型直接预测高维连续波形的难度，但如果 codec/tokenizer 使用固定共享码本处理所有调制方式，则不同调制信号会在同一离散空间中竞争量化容量，生成的 token 也缺少显式的周期性或调制自适应含义。另一方面，端到端波形监督学习模型可以直接从混合信号回归目标波形，但其内部表征通常不包含可解释的循环平稳路由机制，也难以形成可追踪的离散 token 结构。

因此，需要一种面向 RF 通信信号的神经编解码与分离方法，使统一 codec/tokenizer 能够利用循环周期性统计特征自适应分配量化专家，并为下游信号分离模型提供包含专家编号、基础量化索引和残差量化索引的复合 token 表征。

### 1.2 与本发明相关的现有技术一：依靠循环周期性的 FRESH Filter 技术

#### 1.2.1 现有技术一的技术方案

依靠循环周期性的频移滤波（Frequency Shift，FRESH Filter）技术通常利用通信信号的循环平稳性进行分离或增强。该类方法根据目标信号的循环频率、符号率、频移分量、周期相关函数或循环谱特征构造滤波器，通过利用目标信号与干扰信号在循环频率或谱相关结构上的差异，抑制非目标成分并增强目标信号。

在典型处理流程中，接收信号先被估计循环频率或符号周期等统计参数，再构造包含频移支路或循环相关约束的滤波结构。滤波器参数可通过最小均方误差准则、循环 Wiener 滤波准则或类似优化方法确定，输出为增强后的目标波形或被分离的信号成分。

#### 1.2.2 现有技术一的缺点

a）该类方法通常依赖循环频率、符号率或统计参数估计，当估计误差较大或干扰源类型变化时，滤波效果容易下降。

b）该类方法以线性或固定结构滤波为主，难以形成可训练的离散 token 表征，也难以直接服务于下游自回归序列模型。

c）该类方法不具备循环特征引导的多专家残差量化机制，无法将循环周期性统计转化为专家编号、基础索引和残差索引等可追踪的离散结构。

d）在多调制、多干扰迁移场景中，该类方法的自适应能力和端到端学习能力有限，难以同时适配 BPSK、QPSK 等不同调制方式及多个干扰源。

### 1.3 与本发明相关的现有技术二：WaveNet 类波形监督学习技术

#### 1.3.1 现有技术二的技术方案

WaveNet 类波形监督学习技术将含干扰 IQ 波形作为输入，将干净目标 SOI 波形作为监督标签，通过均方误差（Mean Squared Error，MSE）等连续波形损失进行端到端训练。该类模型通过卷积、扩张卷积或其他序列建模结构学习从混合波形到目标波形的非线性映射，测试时直接输出恢复后的连续 IQ 波形。

在该技术路线中，模型优化目标集中在波形层面的重构误差，评价通常包括 MSE、误码率（Bit Error Rate，BER）以及二者的分贝表达。该类模型实现简单，适合作为端到端波形恢复基线。

#### 1.3.2 现有技术二的缺点

a）该类方法直接回归连续波形，不生成可解释的离散 token，也难以与下游 token 级自回归预测框架自然结合。

b）该类方法未显式利用循环平稳统计作为专家路由或量化依据，模型内部难以体现符号周期、星座对称性和高阶相关等通信物理结构。

c）该类方法难以把 BPSK、QPSK 等调制结构差异编码为可追踪的专家编号、基础量化索引或残差量化索引。

d）在零样本迁移（zero-shot）跨干扰测试时，该类方法主要依靠神经网络泛化，缺少循环周期性约束下的结构化 token 表征，跨干扰源适配能力受训练数据分布影响较大。

## 2、本发明技术方案的详细阐述（发明内容）

### 2.1 本发明所要解决的技术问题

本发明提出一种循环平稳感知的多专家无线通信信号编解码及分离方法，核心目标是在统一 codec/tokenizer 中适配 BPSK、QPSK 等不同调制方式，并将调制相关的循环周期性信息编码进复合 token，用于后续信号分离。

本发明要解决的技术问题包括：

a）相对于 FRESH Filter 等传统循环滤波技术，本发明需要避免完全依赖外部循环频率或符号率估计，并使循环周期性统计进入可训练的神经 codec/tokenizer 表征过程；

b）相对于固定码本神经 codec，本发明需要在多调制混合训练条件下缓解不同调制方式共享有限量化容量所导致的表征混叠问题；

c）相对于 WaveNet 类连续波形监督学习技术，本发明需要生成可解释、可解析并可供下游序列模型预测的复合 token，而不仅是直接输出连续波形；

d）本发明需要在不为每种调制方式单独训练 tokenizer 的条件下，使一个统一模型对不同调制方式和不同干扰源产生自适应量化表征，并在下游分离阶段恢复干净 SOI。
"""


FORMULA_REGISTRY: dict[int, str] = {
    1: "s_(b,n)=I_(b,n)+jQ_(b,n), b=1,...,B, n=0,...,L-1",
    2: "x in R^(B x 2L), x_(b,2n)=I_(b,n), x_(b,2n+1)=Q_(b,n)",
    3: "T=(2L)/(P·2^(C-1)), S=L/T",
    4: "s_(b,t,q)=s_(b,tS+q), t=0,...,T-1, q=0,...,S-1",
    5: "P_(b,t)=mean_q |s_(b,t,q)|^2; M4_(b,t)=mean_q |s_(b,t,q)|^4; rho2_(b,t)=|mean_q s_(b,t,q)^2|/(P_(b,t)+epsilon); rho4_(b,t)=|mean_q s_(b,t,q)^4|/(M4_(b,t)+epsilon); C*_(b,t)(Delta)=|mean_q s_(b,t,q+Delta)s*_(b,t,q)|/(P_(b,t)+epsilon); C_(b,t)(Delta)=|mean_q s_(b,t,q+Delta)s_(b,t,q)|/(P_(b,t)+epsilon)",
    6: "f_(b,t)=[log(P_(b,t)+epsilon), rho2_(b,t), rho4_(b,t), C*_(b,t)(Delta), C_(b,t)(Delta)]",
    7: "z=E_theta(x), z in R^(B x T x d)",
    8: "base_(b,t)=Q_0(z_(b,t)), r_(b,t)=z_(b,t)-base_(b,t)",
    9: "pi_(b,t)=softmax(g_phi([z_(b,t), f_(b,t)])/tau_r)",
    10: "e_(b,t)=argmax_{k in {0,...,K-1}} pi_(b,t,k)",
    11: "code_(b,t,k)=Q_k(r_(b,t)·exp(a_in_k)+b_in_k); out_(b,t,k)=code_(b,t,k)·exp(a_out_k)+b_out_k",
    12: "w_(b,t,k)=onehot(e_(b,t))_k+pi_(b,t,k)-sg(pi_(b,t,k)); residual_q_(b,t)=sum_{k=0}^{K-1} w_(b,t,k)out_(b,t,k); zq_(b,t)=base_(b,t)+residual_q_(b,t)",
    13: "token_(b,t)=((e_(b,t)·V_residual)+residual_idx_(b,t))·V_base+base_idx_(b,t)",
    14: "V_base=product_{i=1}^{d} l_base_i, V_residual=product_{i=1}^{d} l_residual_i, V_total=K·V_residual·V_base",
    15: "base_idx_(b,t)=token_(b,t) mod V_base; tmp_(b,t)=floor(token_(b,t)/V_base); residual_idx_(b,t)=tmp_(b,t) mod V_residual; e_(b,t)=floor(tmp_(b,t)/V_residual)",
    16: "zq_(b,t)=Q_0^-1(base_idx_(b,t))+Q_expert^-1(residual_idx_(b,t), e_(b,t))",
    17: "x_hat=D_theta(zq), x_hat in R^(B x 2L)",
    18: "L_codec=MSE(x_hat,x)+w_q L_aux; L_aux=lambda_cycle||F(x_hat)-F(x)||_1+lambda_balance KL(mean_(b,t)(pi_(b,t))||U)-lambda_entropy mean_(b,t)H(pi_(b,t))",
    19: "mixture_b=SOI_b+interference_b, target_b=SOI_b",
    20: "y_b=Encode_CS(target_b), y_b=(y_(b,0),...,y_(b,T-1))",
    21: "cond_b=WindowContext(mixture_b)",
    22: "y_in_b=shift_right(y_b), y_in_(b,0)=start_token, logits_b=Transformer(y_in_b, cond_b)",
    23: "L_AR=CrossEntropy(logits,y)",
    24: "x_hat_shift_b=Decode_CS((argmax(logits_(b,0)),...,argmax(logits_(b,T-1))))",
    25: "y_hat_b=Transformer.generate(cond_b), x_hat_SOI_b=Decode_CS(y_hat_b)",
    26: "MSE=(1/(B·2L)) sum_{b=1}^{B} sum_{m=0}^{2L-1} (x_hat_SOI_(b,m)-x_SOI_(b,m))^2",
    27: "MSEDB=10log_10(MSE)",
    28: "BERDB=10log_10(max(BER,10^-5))",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def insert_after(fields: Iterable[str], new_field: str, after: str) -> list[str]:
    result = [field for field in fields if field != new_field]
    if after in result:
        result.insert(result.index(after) + 1, new_field)
    else:
        result.append(new_field)
    return result


def fmt_float(value: object, digits: int = 6) -> str:
    return f"{float(value):.{digits}f}"


def fmt_raw(value: float) -> str:
    return f"{value:.12g}"


def fmt_db(value: float) -> str:
    return f"{value:.6f}"


def key_sinr(value: object) -> str:
    return str(float(value))


def calc_msedb(mse: object) -> float:
    return 10.0 * math.log10(max(float(mse), 1e-300))


def calc_berdb(ber: object) -> float:
    return 10.0 * math.log10(max(float(ber), 1e-5))


def validate_keys(rows: list[dict[str, str]], expected: set[tuple[str, ...]], fields: tuple[str, ...], name: str) -> None:
    seen = {
        tuple(row[field] if field != "sinr_db" else key_sinr(row[field]) for field in fields)
        for row in rows
    }
    missing = expected - seen
    extra = seen - expected
    require(not missing and not extra, f"{name} key mismatch: missing={missing}, extra={extra}")


def normalize_metric_rows(path: Path, mse_field: str = "mse", ber_field: str = "ber") -> list[dict[str, str]]:
    rows = read_csv(path)
    require(rows, f"empty CSV: {path}")
    for row in rows:
        require(mse_field in row, f"{path.name} missing {mse_field}")
        require(ber_field in row, f"{path.name} missing {ber_field}")
        row["msedb"] = fmt_db(calc_msedb(row[mse_field]))
        row["berdb"] = fmt_db(calc_berdb(row[ber_field]))
    fields = list(rows[0].keys())
    fields = insert_after(fields, "msedb", mse_field)
    fields = insert_after(fields, "berdb", ber_field)
    write_csv(path, rows, fields)
    return rows


def normalize_raw_result_csvs() -> None:
    raw_files = [
        "cycle_switchcodec_ar_best_four_interference_raw.csv",
        "wavenet_last_four_interference_raw.csv",
        "zero_shot_cycle_switchcodec_ar_cs2_to_cs3_raw.csv",
        "zero_shot_cycle_switchcodec_ar_cs2_to_cs5g1_raw.csv",
        "zero_shot_cycle_switchcodec_ar_cs2_to_emi_raw.csv",
        "zero_shot_cycle_switchcodec_ar_cs2_to_all_raw.csv",
        "zero_shot_wavenet_cs2_to_cs3_cs5g1_emi_raw.csv",
        "zero_shot_cs2_to_cs3_cs5g1_emi_all_raw.csv",
    ]
    for name in raw_files:
        normalize_metric_rows(TABLE_DIR / name)


def build_same_source_tables() -> str:
    cycle_rows = read_csv(TABLE_DIR / "cycle_switchcodec_ar_best_four_interference_raw.csv")
    wave_rows = read_csv(TABLE_DIR / "wavenet_last_four_interference_raw.csv")
    require(len(cycle_rows) == 88, f"CycleSwitch same-source expected 88 rows, got {len(cycle_rows)}")
    require(len(wave_rows) == 88, f"WaveNet same-source expected 88 rows, got {len(wave_rows)}")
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

    long_rows: list[dict[str, object]] = []
    wide_rows: list[dict[str, object]] = []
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
                            "berdb": c["berdb"],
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
                            "berdb": w["berdb"],
                            "checkpoint": Path(w["checkpoint_path"]).name,
                        },
                    ]
                )
                wide_rows.append(
                    {
                        "interference": interference,
                        "modulation": modulation.upper(),
                        "sinr_db": sinr,
                        "cycle_mse": c["mse"],
                        "cycle_msedb": c["msedb"],
                        "cycle_ber": c["ber"],
                        "cycle_berdb": c["berdb"],
                        "wavenet_mse": w["mse"],
                        "wavenet_msedb": w["msedb"],
                        "wavenet_ber": w["ber"],
                        "wavenet_berdb": w["berdb"],
                    }
                )
    write_csv(
        TABLE_DIR / "four_interference_same_source_full.csv",
        long_rows,
        ["model", "interference", "modulation", "sinr_db", "mse", "msedb", "ber", "berdb", "checkpoint"],
    )
    write_csv(
        TABLE_DIR / "four_interference_same_source_full_wide.csv",
        wide_rows,
        [
            "interference",
            "modulation",
            "sinr_db",
            "cycle_mse",
            "cycle_msedb",
            "cycle_ber",
            "cycle_berdb",
            "wavenet_mse",
            "wavenet_msedb",
            "wavenet_ber",
            "wavenet_berdb",
        ],
    )

    md = [
        "#### 2.3.4 同源测试逐 SINR 结果",
        "",
        "下列表格列出同源测试的完整逐 SINR 结果。表中 CycleSwitch+AR 表示本发明实施例模型，WaveNet 表示波形监督学习基线；正文仅显示 MSEDB 和 BERDB。",
        "",
    ]
    for interference in INTERFERENCES:
        for modulation in MODULATIONS:
            rows = [r for r in wide_rows if r["interference"] == interference and r["modulation"] == modulation.upper()]
            md.extend(
                [
                    f"表 {interference}-{modulation.upper()} 同源测试结果",
                    "",
                    "| SINR(dB) | CycleSwitch+AR MSEDB | CycleSwitch+AR BERDB | WaveNet MSEDB | WaveNet BERDB |",
                    "|---:|---:|---:|---:|---:|",
                ]
            )
            for row in rows:
                md.append(
                    f"| {row['sinr_db']} | {fmt_float(row['cycle_msedb'])} | {fmt_float(row['cycle_berdb'])} | {fmt_float(row['wavenet_msedb'])} | {fmt_float(row['wavenet_berdb'])} |"
                )
            md.append("")
    text = "\n".join(md).rstrip() + "\n"
    (TABLE_DIR / "four_interference_same_source_full.md").write_text(text, encoding="utf-8")
    return text


def rebuild_zero_shot_mixed(raw_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in raw_rows:
        groups[(row["model_kind"], row["train_interference"], row["test_interference"], key_sinr(row["sinr_db"]))].append(row)

    mixed_rows: list[dict[str, object]] = []
    for model in MODEL_KINDS:
        for target in TRANSFER_TARGETS:
            for sinr in SINRS:
                key = (model, "cs2", target, key_sinr(sinr))
                rows = groups[key]
                require(len(rows) == 2, f"zero-shot mixed group expected BPSK/QPSK rows: {key}, got {len(rows)}")
                require({r["modulation"] for r in rows} == set(MODULATIONS), f"unexpected modulations for {key}")
                mixed_mse = sum(float(r["mse"]) for r in rows) / 2.0
                mixed_ber = sum(float(r["ber"]) for r in rows) / 2.0
                mixed_rows.append(
                    {
                        "model_kind": model,
                        "train_interference": "cs2",
                        "test_interference": target,
                        "sinr_db": f"{float(sinr):.1f}",
                        "mixed_mse": fmt_raw(mixed_mse),
                        "mixed_msedb": fmt_db(calc_msedb(mixed_mse)),
                        "mixed_ber": fmt_raw(mixed_ber),
                        "mixed_berdb": fmt_db(calc_berdb(mixed_ber)),
                        "mixed_definition": "mean_bpsk_qpsk_50_50",
                        "source_modulations": "bpsk,qpsk",
                    }
                )
    write_csv(
        TABLE_DIR / "zero_shot_cs2_to_cs3_cs5g1_emi_mixed_by_sinr.csv",
        mixed_rows,
        [
            "model_kind",
            "train_interference",
            "test_interference",
            "sinr_db",
            "mixed_mse",
            "mixed_msedb",
            "mixed_ber",
            "mixed_berdb",
            "mixed_definition",
            "source_modulations",
        ],
    )
    return mixed_rows


def build_zero_shot_tables() -> str:
    raw_rows = read_csv(TABLE_DIR / "zero_shot_cs2_to_cs3_cs5g1_emi_all_raw.csv")
    require(len(raw_rows) == 132, f"zero-shot all raw expected 132 rows, got {len(raw_rows)}")
    raw_expected = {
        (model, "cs2", target, modulation, key_sinr(sinr))
        for model in MODEL_KINDS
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
    require({r["is_zero_shot"] for r in raw_rows} == {"True"}, "zero-shot raw has non-True is_zero_shot values")

    mixed_rows = rebuild_zero_shot_mixed(raw_rows)
    require(len(mixed_rows) == 66, f"zero-shot mixed expected 66 rows, got {len(mixed_rows)}")
    mixed_expected = {
        (model, "cs2", target, key_sinr(sinr))
        for model in MODEL_KINDS
        for target in TRANSFER_TARGETS
        for sinr in SINRS
    }
    validate_keys(
        [{k: str(v) for k, v in row.items()} for row in mixed_rows],
        mixed_expected,
        ("model_kind", "train_interference", "test_interference", "sinr_db"),
        "zero-shot mixed",
    )

    raw = {
        (row["model_kind"], row["test_interference"], row["modulation"], key_sinr(row["sinr_db"])): row
        for row in raw_rows
    }
    mixed = {
        (str(row["model_kind"]), str(row["test_interference"]), key_sinr(row["sinr_db"])): row
        for row in mixed_rows
    }

    md = [
        "#### 2.3.5 zero-shot 迁移测试逐 SINR 结果",
        "",
        "zero-shot 迁移测试使用在 cs2 干扰源上训练得到的模型，直接测试 cs3、cs5g1 和 emi 三类未作为该模型训练干扰源的测试集。下列表格先给出 BPSK 与 QPSK 分调制结果，再给出两类调制按 50/50 合并的 mixed 结果。正文仅显示 MSEDB 和 BERDB。",
        "",
    ]
    for target in TRANSFER_TARGETS:
        for modulation in MODULATIONS:
            md.extend(
                [
                    f"表 cs2->{target}-{modulation.upper()} zero-shot 迁移测试结果",
                    "",
                    "| SINR(dB) | CycleSwitch+AR MSEDB | CycleSwitch+AR BERDB | WaveNet MSEDB | WaveNet BERDB |",
                    "|---:|---:|---:|---:|---:|",
                ]
            )
            for sinr in SINRS:
                c = raw[("cycle_switchcodec_ar", target, modulation, key_sinr(sinr))]
                w = raw[("wavenet", target, modulation, key_sinr(sinr))]
                md.append(
                    f"| {sinr} | {fmt_float(c['msedb'])} | {fmt_float(c['berdb'])} | {fmt_float(w['msedb'])} | {fmt_float(w['berdb'])} |"
                )
            md.append("")

    md.extend(
        [
            "#### 2.3.6 zero-shot mixed BPSK/QPSK 汇总结果",
            "",
            "mixed 指标按照相同模型、相同目标干扰源和相同信号干扰噪声比下 BPSK 与 QPSK 两个测试子集各占 50% 的方式计算。mixed MSE 与 mixed BER 为算术平均，mixed MSEDB 和 mixed BERDB 分别由平均 MSE 与平均 BER 重新换算，而不是直接对两个分贝数值求平均。",
            "",
        ]
    )
    for target in TRANSFER_TARGETS:
        md.extend(
            [
                f"表 cs2->{target} zero-shot mixed 迁移测试结果",
                "",
                "| SINR(dB) | CycleSwitch+AR mixed MSEDB | CycleSwitch+AR mixed BERDB | WaveNet mixed MSEDB | WaveNet mixed BERDB |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for sinr in SINRS:
            c = mixed[("cycle_switchcodec_ar", target, key_sinr(sinr))]
            w = mixed[("wavenet", target, key_sinr(sinr))]
            md.append(
                f"| {sinr} | {fmt_float(c['mixed_msedb'])} | {fmt_float(c['mixed_berdb'])} | {fmt_float(w['mixed_msedb'])} | {fmt_float(w['mixed_berdb'])} |"
            )
        md.append("")
    text = "\n".join(md).rstrip() + "\n"
    (TABLE_DIR / "zero_shot_full_tables.md").write_text(text, encoding="utf-8")
    return text


def load_rebuild_module():
    spec = importlib.util.spec_from_file_location("rebuild_final_patent_old", REBUILD_SCRIPT)
    require(spec is not None and spec.loader is not None, f"cannot load {REBUILD_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def patch_method_text(method: str) -> str:
    method = method.replace(
        "均方误差分贝值（MSE Decibel，MSEDB）和误码率（Bit Error Rate，BER）。",
        "均方误差分贝值（MSE Decibel，MSEDB）、误码率（Bit Error Rate，BER）和误码率分贝值（BER Decibel，BERDB）。",
    )
    method = method.replace(
        r"\mathrm{MSEDB}=-10\log_{10}(\operatorname{MSE}) \qquad\text{(27)}",
        r"\mathrm{MSEDB}=10\log_{10}(\operatorname{MSE}) \qquad\text{(27)}",
    )
    method = method.replace(
        "其中，$\\log_{10}$ 为以 10 为底的对数。BER 由 BPSK/QPSK 解调后的比特与目标比特比较得到，二者均只作为评估指标。",
        "其中，$\\log_{10}$ 为以 10 为底的对数。BER 由 BPSK/QPSK 解调后的比特与目标比特比较得到。为避免 BER 为 0 时对数无定义，本实施例采用 $10^{-5}$ 作为下限截断，BERDB 定义为：\n\n"
        "$$\n"
        "\\mathrm{BERDB}=10\\log_{10}(\\max(\\operatorname{BER},10^{-5})) \\qquad\\text{(28)}\n"
        "$$\n\n"
        "其中，$\\max(\\cdot)$ 表示取最大值。按式（27）和式（28）的定义，MSEDB 和 BERDB 越接近 0 表示误差或误码率越高，数值越低表示误差或误码率越低；当 BER 为 0 时，BERDB 记为 -50 dB。",
    )
    method = method.replace(
        "zero-shot 迁移测试中，模型在 cs2 干扰源上训练",
        "零样本迁移（zero-shot）测试中，模型在 cs2 干扰源上训练",
    )
    method = method.replace(
        "每个子集覆盖 -30 dB 至 0 dB 的 11 个 SINR 点",
        "每个子集覆盖 -30 dB 至 0 dB 的 11 个信号干扰噪声比（Signal-to-Interference-plus-Noise Ratio，SINR）点",
    )
    method = method.replace("| 评价指标 | MSEDB、BER |", "| 评价指标 | MSEDB、BERDB |")
    method = method.replace(
        "MSEDB 按式（27）由 MSE 换算得到；BER 由恢复波形和目标波形解调后的比特序列计算得到。下列表格完整列出逐 SINR 结果，不使用图形化曲线，也不对未完成或未导出的实验进行推测。对于 mixed 表，MSE 和 BER 先在 BPSK/QPSK 两个子集上做 50/50 平均，MSEDB 再由平均 MSE 重新换算。",
        "MSEDB 按式（27）由 MSE 换算得到，BERDB 按式（28）由 BER 换算得到；BER 为 0 时按下限 1e-5 截断并记为 -50 dB。下列表格完整列出逐 SINR 结果，不使用图形化曲线，也不对未完成或未导出的实验进行推测。正文结果表只显示 MSEDB 和 BERDB，不显示线性 BER。对于 mixed 表，MSE 和 BER 先在 BPSK/QPSK 两个子集上做 50/50 平均，MSEDB 与 BERDB 再由平均 MSE 与平均 BER 重新换算。",
    )
    require("-10\\log" not in method and "-10log" not in method, "method still contains negative dB formula")
    return method


def separate_formula_numbers(text: str) -> tuple[str, list[int]]:
    numbers: list[int] = []

    def replace_block(match: re.Match[str]) -> str:
        block = match.group(1)
        number_matches = list(re.finditer(r"\\qquad\\text\{\((\d+)\)\}", block))
        require(len(number_matches) == 1, f"formula block must contain exactly one number marker: {block[:80]}")
        number_match = number_matches[0]
        number = int(number_match.group(1))
        numbers.append(number)
        formula_body = (block[: number_match.start()] + block[number_match.end() :]).strip()
        formula_body = re.sub(r"[ \t]+$", "", formula_body, flags=re.MULTILINE)
        return f"$$\n{formula_body}\n$$\n\n（{number}）"

    updated = re.sub(r"\$\$\n(.*?)\n\$\$", replace_block, text, flags=re.DOTALL)
    return updated, numbers


def rebuild_markdown() -> str:
    normalize_raw_result_csvs()
    same_source = build_same_source_tables()
    zero_shot = build_zero_shot_tables()
    module = load_rebuild_module()
    method = patch_method_text(module.METHOD_AND_EXPERIMENT.strip())
    suffix = module.REPLACEMENT_SUFFIX.strip()
    text = "\n\n".join([PREFIX.strip(), method, same_source.strip(), zero_shot.strip(), suffix]) + "\n"
    text, nums = separate_formula_numbers(text)
    require(nums == list(range(1, 29)), f"formula numbers are not contiguous 1..28: {nums}")
    require(r"\qquad\text{(" not in text, "final Markdown still contains equation-number text inside formula blocks")
    require("-10\\log" not in text and "-10log" not in text and "-10 log" not in text, "final Markdown contains old dB expression")
    for token in ("[TODO", "ASK USER", "需代理人确认", "/workspace/rf_iclr/models", "/workspace/rf_iclr/quant", "代码对应表"):
        require(token not in text, f"final Markdown contains forbidden marker/path: {token}")
    MD_PATH.write_text(text, encoding="utf-8")
    return text


def clean_tex_fragment(fragment: str) -> str:
    replacements = {
        r"\theta": "θ",
        r"\phi": "φ",
        r"\tau": "τ",
        r"\Delta": "Δ",
        r"\epsilon": "ε",
        r"\lambda": "λ",
        r"\pi": "π",
        r"\rho": "ρ",
        r"\times": "×",
        r"\cdot": "·",
        r"\ldots": "…",
        r"\ldots": "…",
        r"\in": "∈",
        r"\le": "≤",
        r"\ge": "≥",
        r"\arg\max": "argmax",
        r"\max": "max",
        r"\min": "min",
        r"\log": "log",
        r"\exp": "exp",
        r"\sum": "sum",
        r"\prod": "product",
        r"\bmod": "mod",
        r"\lfloor": "floor(",
        r"\rfloor": ")",
        r"\hat": "hat",
        r"\bar": "bar",
        r"\|": "||",
    }
    text = fragment
    text = re.sub(r"\\operatorname\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\mathrm\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\mathbb\{R\}", "R", text)
    text = re.sub(r"\\mathcal\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\text\{([^{}]+)\}", r"\1", text)
    for source, target in replacements.items():
        text = text.replace(source, target)
    text = text.replace("\\_", "_")
    text = text.replace("\\", "")
    text = text.replace("{", "").replace("}", "")
    text = text.replace("^*", "*")
    return text


def clean_markdown_text(text: str) -> str:
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    text = re.sub(r"\$([^$]+)\$", lambda m: clean_tex_fragment(m.group(1)), text)
    text = text.replace("$", "")
    text = clean_tex_fragment(text)
    return text.strip()


def set_run_font(run, east_asia: str = "宋体", ascii_font: str = "Times New Roman", size: int = 12, bold: bool = False) -> None:
    run.font.name = ascii_font
    run.font.size = Pt(size)
    run.font.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia)
    run._element.rPr.rFonts.set(qn("w:ascii"), ascii_font)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), ascii_font)


def set_paragraph_runs(paragraph, east_asia: str = "宋体", ascii_font: str = "Times New Roman", size: int = 12, bold: bool = False) -> None:
    for run in paragraph.runs:
        set_run_font(run, east_asia=east_asia, ascii_font=ascii_font, size=size, bold=bold)


def configure_doc_styles(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    for section in doc.sections:
        section.top_margin = Inches(0.9)
        section.bottom_margin = Inches(0.9)
        section.left_margin = Inches(0.85)
        section.right_margin = Inches(0.85)


def add_heading(doc: Document, text: str, level: int) -> None:
    paragraph = doc.add_heading(clean_markdown_text(text), level=min(level, 4))
    set_paragraph_runs(paragraph, east_asia="黑体", size=14 if level <= 2 else 12, bold=True)


def add_body_paragraph(doc: Document, text: str) -> None:
    cleaned = clean_markdown_text(text)
    if not cleaned:
        return
    paragraph = doc.add_paragraph(cleaned)
    paragraph.paragraph_format.first_line_indent = Pt(24)
    paragraph.paragraph_format.line_spacing = 1.25
    set_paragraph_runs(paragraph, east_asia="宋体", size=12)


def add_caption(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph(clean_markdown_text(text))
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_paragraph_runs(paragraph, east_asia="黑体", size=12, bold=True)


def set_cell_width(cell, width) -> None:
    cell.width = width
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width.twips))
    tc_w.set(qn("w:type"), "dxa")


def remove_table_borders(table) -> None:
    borders = parse_xml(
        '<w:tblBorders xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:top w:val="nil"/><w:left w:val="nil"/><w:bottom w:val="nil"/><w:right w:val="nil"/>'
        '<w:insideH w:val="nil"/><w:insideV w:val="nil"/>'
        "</w:tblBorders>"
    )
    table._tbl.tblPr.append(borders)


def add_omml_to_paragraph(paragraph, formula_text: str) -> None:
    require(not any(token in formula_text for token in FORBIDDEN_DOCX_TOKENS), "formula has forbidden token")
    omml = (
        '<m:oMath xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
        'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<m:r><m:rPr><m:sty m:val="p"/></m:rPr>'
        f"<m:t>{xml_escape(formula_text)}</m:t></m:r></m:oMath>"
    )
    paragraph._p.append(parse_xml(omml))


def add_formula(doc: Document, number: int) -> None:
    require(number in FORMULA_REGISTRY, f"formula {number} is not registered")
    formula_text = FORMULA_REGISTRY[number]
    for marker in (f"({number})", f"（{number}）"):
        require(marker not in formula_text, f"formula {number} still contains its number")

    table = doc.add_table(rows=1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    remove_table_borders(table)

    formula_cell, number_cell = table.rows[0].cells
    set_cell_width(formula_cell, Inches(6.05))
    set_cell_width(number_cell, Inches(0.55))
    formula_cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    number_cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

    formula_paragraph = formula_cell.paragraphs[0]
    formula_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_omml_to_paragraph(formula_paragraph, formula_text)

    number_paragraph = number_cell.paragraphs[0]
    number_paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = number_paragraph.add_run(f"（{number}）")
    set_run_font(run, east_asia="宋体", ascii_font="Times New Roman", size=12)


def add_markdown_table(doc: Document, table_lines: list[str]) -> None:
    header = [clean_markdown_text(cell.strip()) for cell in table_lines[0].strip("|").split("|")]
    rows = []
    for line in table_lines[2:]:
        rows.append([clean_markdown_text(cell.strip()) for cell in line.strip("|").split("|")])
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    for idx, text in enumerate(header):
        cell = table.rows[0].cells[idx]
        cell.text = text
        for paragraph in cell.paragraphs:
            set_paragraph_runs(paragraph, east_asia="黑体", size=9, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for idx, text in enumerate(row):
            cells[idx].text = text
            for paragraph in cells[idx].paragraphs:
                set_paragraph_runs(paragraph, east_asia="宋体", size=8)


def flush_paragraph_buffer(doc: Document, buffer: list[str]) -> None:
    if buffer:
        add_body_paragraph(doc, " ".join(part.strip() for part in buffer if part.strip()))
        buffer.clear()


def write_docx(markdown_text: str) -> None:
    if DOCX_PATH.exists():
        DOCX_PATH.unlink()
    doc = Document()
    configure_doc_styles(doc)

    lines = markdown_text.splitlines()
    paragraph_buffer: list[str] = []
    formula_numbers_seen: list[int] = []
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()
        if not stripped:
            flush_paragraph_buffer(doc, paragraph_buffer)
            idx += 1
            continue
        if stripped == "$$":
            flush_paragraph_buffer(doc, paragraph_buffer)
            formula_lines: list[str] = []
            idx += 1
            while idx < len(lines) and lines[idx].strip() != "$$":
                formula_lines.append(lines[idx])
                idx += 1
            require(idx < len(lines), "unterminated formula block")
            block = "\n".join(formula_lines)
            marker_idx = idx + 1
            while marker_idx < len(lines) and not lines[marker_idx].strip():
                marker_idx += 1
            match = re.match(r"^（(\d+)）$", lines[marker_idx].strip() if marker_idx < len(lines) else "")
            require(match is not None, f"formula block missing separate number marker: {block[:80]}")
            number = int(match.group(1))
            formula_numbers_seen.append(number)
            add_formula(doc, number)
            idx = marker_idx + 1
            continue
        if stripped.startswith("|") and idx + 1 < len(lines) and re.match(r"^\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?$", lines[idx + 1].strip()):
            flush_paragraph_buffer(doc, paragraph_buffer)
            table_lines = [lines[idx], lines[idx + 1]]
            idx += 2
            while idx < len(lines) and lines[idx].strip().startswith("|"):
                table_lines.append(lines[idx])
                idx += 1
            add_markdown_table(doc, table_lines)
            continue
        image_match = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if image_match:
            flush_paragraph_buffer(doc, paragraph_buffer)
            alt, rel_path = image_match.groups()
            image_path = (ROOT / rel_path).resolve()
            if image_path.exists():
                paragraph = doc.add_paragraph()
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = paragraph.add_run()
                run.add_picture(str(image_path), width=Inches(6.5))
            if alt:
                add_caption(doc, alt)
            idx += 1
            continue
        if stripped.startswith("#"):
            flush_paragraph_buffer(doc, paragraph_buffer)
            match = re.match(r"^(#+)\s+(.+)$", stripped)
            if match:
                add_heading(doc, match.group(2), len(match.group(1)))
            idx += 1
            continue
        if re.match(r"^表\s", stripped) or re.match(r"^图\d", stripped):
            flush_paragraph_buffer(doc, paragraph_buffer)
            add_caption(doc, stripped)
            idx += 1
            continue
        paragraph_buffer.append(stripped)
        idx += 1
    flush_paragraph_buffer(doc, paragraph_buffer)
    require(formula_numbers_seen == list(range(1, 29)), f"DOCX formula order mismatch: {formula_numbers_seen}")
    doc.save(DOCX_PATH)


def ensure_no_pdf_or_plots() -> None:
    if PDF_PATH.exists():
        PDF_PATH.unlink()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    for path in PLOT_DIR.iterdir():
        if path.is_file() or path.is_symlink():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)


def validate_metric_values() -> dict[str, int]:
    zero_ber_rows = 0
    checked_rows = 0
    for path in TABLE_DIR.glob("*.csv"):
        rows = read_csv(path)
        if not rows:
            continue
        for row in rows:
            if "mse" in row and "msedb" in row:
                require(abs(float(row["msedb"]) - calc_msedb(row["mse"])) < 5e-7, f"bad msedb in {path.name}: {row}")
                checked_rows += 1
            if "ber" in row and "berdb" in row:
                expected = calc_berdb(row["ber"])
                require(abs(float(row["berdb"]) - expected) < 5e-7, f"bad berdb in {path.name}: {row}")
                if float(row["ber"]) == 0.0:
                    zero_ber_rows += 1
                    require(float(row["berdb"]) == -50.0, f"zero BER not clipped to -50 in {path.name}: {row}")
            if "mixed_mse" in row and "mixed_msedb" in row:
                require(abs(float(row["mixed_msedb"]) - calc_msedb(row["mixed_mse"])) < 5e-7, f"bad mixed_msedb in {path.name}: {row}")
            if "mixed_ber" in row and "mixed_berdb" in row:
                expected = calc_berdb(row["mixed_ber"])
                require(abs(float(row["mixed_berdb"]) - expected) < 5e-7, f"bad mixed_berdb in {path.name}: {row}")
                if float(row["mixed_ber"]) == 0.0:
                    zero_ber_rows += 1
                    require(float(row["mixed_berdb"]) == -50.0, f"zero mixed BER not clipped to -50 in {path.name}: {row}")
    require(len(read_csv(TABLE_DIR / "four_interference_same_source_full.csv")) == 176, "same-source long row count mismatch")
    require(len(read_csv(TABLE_DIR / "zero_shot_cs2_to_cs3_cs5g1_emi_mixed_by_sinr.csv")) == 66, "zero-shot mixed row count mismatch")
    return {"checked_rows": checked_rows, "zero_ber_rows": zero_ber_rows}


def validate_docx(markdown_text: str) -> dict[str, object]:
    require(DOCX_PATH.exists(), f"missing DOCX: {DOCX_PATH}")
    require(zipfile.is_zipfile(DOCX_PATH), "DOCX is not a valid zip")
    with zipfile.ZipFile(DOCX_PATH) as zf:
        document_xml = zf.read("word/document.xml")
    etree.fromstring(document_xml)
    xml_text = document_xml.decode("utf-8")
    for token in FORBIDDEN_DOCX_TOKENS:
        require(token not in xml_text, f"DOCX contains forbidden LaTeX token: {token}")
    root = etree.fromstring(document_xml)
    ns = {"m": "http://schemas.openxmlformats.org/officeDocument/2006/math"}
    ns.update({"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"})
    omath_count = len(root.xpath(".//m:oMath", namespaces=ns))
    require(omath_count == 28, f"expected 28 OMML formulas, got {omath_count}")
    for omath in root.xpath(".//m:oMath", namespaces=ns):
        formula_text = "".join(omath.xpath(".//m:t/text()", namespaces=ns))
        for number in range(1, 29):
            require(f"({number})" not in formula_text, f"OMML formula contains ASCII number ({number})")
            require(f"（{number}）" not in formula_text, f"OMML formula contains Chinese number （{number}）")
    independent_numbers = []
    for number in range(1, 29):
        marker = f"（{number}）"
        paragraphs = root.xpath(f".//w:p[.//w:t[text()='{marker}']]", namespaces=ns)
        require(len(paragraphs) == 1, f"expected one independent equation number {marker}, got {len(paragraphs)}")
        require(
            paragraphs[0].xpath("./w:pPr/w:jc[@w:val='right']", namespaces=ns),
            f"equation number {marker} is not right-aligned",
        )
        independent_numbers.append(marker)
    require(not PDF_PATH.exists(), "PDF output exists but should not")
    require(not any(PLOT_DIR.iterdir()), "plot directory is not empty")
    require("-10\\log" not in markdown_text and "-10log" not in markdown_text, "Markdown has old dB formula")
    for token in ("TODO", "ASK USER", "需代理人确认", "代码对应表"):
        require(token not in markdown_text, f"Markdown has forbidden marker: {token}")
    return {
        "omml_formula_count": omath_count,
        "independent_number_count": len(independent_numbers),
        "docx_size": DOCX_PATH.stat().st_size,
    }


def write_reports(markdown_text: str, metric_report: dict[str, int], docx_report: dict[str, object]) -> None:
    formula_nums = [int(x) for x in re.findall(r"^（(\d+)）$", markdown_text, flags=re.MULTILINE)]
    (ROOT / "05_formula_conversion_report.md").write_text(
        "# Word 公式转换报告\n\n"
        "- 生成方式：Python-only，使用 `python-docx` 写入 DOCX，并使用 `lxml` 插入 Word OMML 公式节点。\n"
        "- 未调用 pandoc、LibreOffice 或 PDF 导出流程。\n"
        f"- Markdown 展示公式数量：{len(formula_nums)}，编号：式（1）至式（28），连续性：{formula_nums == list(range(1, 29))}。\n"
        f"- DOCX OMML 公式数量：{docx_report['omml_formula_count']}。\n"
        f"- DOCX 独立右对齐编号数量：{docx_report['independent_number_count']}。\n"
        "- 公式编号不写入 OMML 公式对象；编号作为普通 Word 文本位于无边框两列表格右侧单元格。\n"
        "- DOCX XML 检查：未发现 `$`、`\\frac`、`\\begin`、`\\end`、`\\tag`、`\\text`、`\\operatorname` 残留。\n"
        "- 式（27）：MSEDB = 10log10(MSE)，无负号。\n"
        "- 式（28）：BERDB = 10log10(max(BER, 1e-5))；BER 为 0 时写为 -50 dB。\n",
        encoding="utf-8",
    )
    (ROOT / "08_docx_style_report.md").write_text(
        "# DOCX 样式与有效性报告\n\n"
        f"- 输出文件：`{DOCX_PATH}`。\n"
        f"- DOCX 大小：{docx_report['docx_size']} bytes。\n"
        "- 有效性：DOCX 是有效 zip，`word/document.xml` 可由 lxml 解析。\n"
        "- 正文：生成脚本将中文正文设置为宋体 12 磅，英文和数字设置为 Times New Roman 12 磅。\n"
        "- 标题/图题/表题：生成脚本设置为黑体。\n"
        "- 表格：正文表格使用宋体，字号压缩以避免宽表溢出。\n"
        "- 公式：公式本体为 OMML 节点，不是图片，也不是原始 LaTeX 字符串。\n"
        "- 公式编号：编号不属于 OMML 公式对象，而是放入无边框两列表格的右侧单元格并设置右对齐。\n"
        "- PDF：未生成，且 `patent/output/最终润色版.pdf` 不存在。\n",
        encoding="utf-8",
    )
    (ROOT / "10_experiment_table_source_report.md").write_text(
        "# 实验表格来源报告\n\n"
        "- 同源 CycleSwitch+AR raw：`patent/output/03_result_tables/cycle_switchcodec_ar_best_four_interference_raw.csv`，88 行。\n"
        "- 同源 WaveNet raw：`patent/output/03_result_tables/wavenet_last_four_interference_raw.csv`，88 行。\n"
        "- 同源合并长表：`patent/output/03_result_tables/four_interference_same_source_full.csv`，176 行。\n"
        "- zero-shot raw：`patent/output/03_result_tables/zero_shot_cs2_to_cs3_cs5g1_emi_all_raw.csv`，132 行。\n"
        "- zero-shot mixed：`patent/output/03_result_tables/zero_shot_cs2_to_cs3_cs5g1_emi_mixed_by_sinr.csv`，66 行。\n"
        "- dB 口径：所有 CSV 的 MSEDB 均按 `10log10(MSE)` 重算；BERDB 均按 `10log10(max(BER, 1e-5))` 重算。\n"
        f"- 指标校验：已检查 {metric_report['checked_rows']} 行 MSE/MSEDB；BER 为 0 且截断为 -50 dB 的行数为 {metric_report['zero_ber_rows']}。\n"
        "- 正文表格只显示 MSEDB 和 BERDB，线性 BER 仅保留在 CSV 中用于追溯。\n"
        "- 未生成 plots；`patent/output/04_result_plots/` 保持为空。\n",
        encoding="utf-8",
    )
    (ROOT / "07_final_polish_summary.md").write_text(
        "# 最终润色摘要\n\n"
        "- 已按 Python-only 流程重建 `最终润色版.md` 和 `最终润色版.docx`，未输出 PDF。\n"
        "- 已修正 dB 指标定义：MSEDB 为 `10log10(MSE)`；BERDB 为 `10log10(max(BER, 1e-5))`。\n"
        "- 实验正文表格已改为仅显示 MSEDB 和 BERDB，不显示线性 BER。\n"
        "- 公式已重排为式（1）至式（28），DOCX 中公式本体为 OMML 节点，编号为独立右对齐文本，验证未发现 LaTeX 残留。\n"
        "- 专利正文未写入源码路径、代码对应表、TODO、ASK USER 或需代理人确认标记。\n",
        encoding="utf-8",
    )


def update_handoff() -> None:
    Path(REPO / "CODEX_HANDOFF.md").write_text(
        "# Codex Handoff\n\n"
        "## Current Progress\n\n"
        "- Project root: `/workspace/rf_iclr`.\n"
        "- Follow `AGENTS.md`: use `rf_iclr` conda env for project Python/eval; do not modify raw datasets, checkpoints, runs, or protected experiment artifacts.\n"
        "- Current patent work used `patent-write`.\n"
        "- Latest request completed with Python-only DOCX generation; pandoc, LibreOffice, and PDF export were not used.\n\n"
        "## Generated Files\n\n"
        "- `patent/output/generate_final_docx_python.py`\n"
        "- `patent/output/最终润色版.md`\n"
        "- `patent/output/最终润色版.docx`\n"
        "- `patent/output/05_formula_conversion_report.md`\n"
        "- `patent/output/07_final_polish_summary.md`\n"
        "- `patent/output/08_docx_style_report.md`\n"
        "- `patent/output/10_experiment_table_source_report.md`\n\n"
        "## Metric Policy\n\n"
        "- `MSEDB = 10log10(MSE)`, no negative sign.\n"
        "- `BERDB = 10log10(max(BER, 1e-5))`; zero BER is clipped to `-50 dB`.\n"
        "- Patent正文表格 only shows MSEDB and BERDB. CSV files retain linear `mse` and `ber` for traceability.\n"
        "- `patent/output/04_result_plots/` is empty; no plots were generated.\n"
        "- `patent/output/最终润色版.pdf` does not exist.\n\n"
        "## Validation\n\n"
        "- DOCX is a valid zip and `word/document.xml` parses with lxml.\n"
        "- DOCX contains 28 OMML formulas and no raw `$`, `\\frac`, `\\begin`, `\\end`, `\\tag`, `\\text`, or `\\operatorname` LaTeX remnants.\n"
        "- Equation numbers are not part of OMML formula objects; each number is ordinary text in a separate right-aligned table cell.\n"
        "- Formula numbers in Markdown are contiguous from 式（1） to 式（28）.\n"
        "- Same-source long table row count is 176; zero-shot mixed table row count is 66.\n\n"
        "## Current Risks\n\n"
        "- Formula blocks are emitted as OMML linear math text to avoid乱码 and LaTeX residue; equation numbers are right-aligned outside OMML.\n"
        "- Exact Word-side math typography can still be spot-checked before filing.\n"
        "- Protected artifacts under datasets, ckpts, runs, logs, and results remain untouched.\n",
        encoding="utf-8",
    )


def main() -> None:
    require(len(FORMULA_REGISTRY) == 28, "formula registry must contain 28 entries")
    ensure_no_pdf_or_plots()
    markdown_text = rebuild_markdown()
    write_docx(markdown_text)
    metric_report = validate_metric_values()
    docx_report = validate_docx(markdown_text)
    write_reports(markdown_text, metric_report, docx_report)
    update_handoff()
    print(f"Wrote {MD_PATH}")
    print(f"Wrote {DOCX_PATH}")
    print(f"OMML formulas: {docx_report['omml_formula_count']}")


if __name__ == "__main__":
    main()
