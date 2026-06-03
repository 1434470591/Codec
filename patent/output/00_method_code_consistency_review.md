# 方法-代码一致性核查报告

初稿来源：`patent/技术交底书_CycloSwitch循环平稳感知RF编解码及分离方法.md/.docx`。本报告由当前仓库源码、配置和结果 CSV 反查生成，不补写代码中不存在的模块。

| 文档描述 | 所在章节 | 是否有代码支持 | 支持代码路径 | 类/函数/配置项/脚本 | 不一致说明 | 修改建议 |
| --- | --- | --- | --- | --- | --- | --- |
| IQ 交织输入与复数恢复 | 2.2.1.1 | 是 | quant/models/cycle_switchcodec.py | CycleFeatureExtractor.forward；CycleSwitchAutoencoder.get_input_length | 输入长度为 signal_length*2，按 I/Q 两列恢复复数。 | 保留；将公式转为 Word 原生公式。 |
| token 数与 token_samples 计算 | 2.2.1.1 | 是 | quant/models/cycle_switchcodec.py | CycleSwitchAutoencoder.get_token_count；CycleFeatureExtractor.forward | 公式与代码一致：5120/(8*4)=160，token_samples=2560/160=16。 | 保留并在实施例参数中明确。 |
| 循环周期性特征 power/rho2/rho4/延迟相关 | 2.2.1.2 | 是 | quant/models/cycle_switchcodec.py | CycleFeatureExtractor.forward | 实现了 log_power、rho2、rho4、cyclic_corr、conjugate_corr；lag=min(samples_per_symbol//2, token_samples-1)。 | 保留；将“循环平稳”表述限定为 token 级统计特征。 |
| FRESH-like 频移分支 | 候选核查项 | 否 | - | - | 当前代码未实现显式频移分支或 FRESH branch；仅有循环/共轭延迟相关特征。 | 不要写成已实现模块；如需保护，标为可选实施例或 [TODO: 缺少代码证据]。 |
| 神经编码器/解码器 | 2.2.1.3/2.2.1.6 | 是 | quant/models/cycle_switchcodec.py；quant/models/cnn.py | CycleSwitchAutoencoder.down_sampler/up_sampler | 由 DownSampler/UpSampler 实现 codec 编解码。 | 保留。 |
| 共享基础 FSQ | 2.2.1.3 | 是 | quant/models/cycle_switchcodec.py；quant/fsq.py | CycleSwitchQuantizer.shared_fsq；FSQ | base=self.shared_fsq(z)，base_idx=codes_to_indices(base)。 | 保留。 |
| 循环特征引导路由 | 2.2.1.4 | 是 | quant/models/cycle_switchcodec.py | CycleRouter.forward；CycleSwitchQuantizer.forward/encode | 路由输入 concat(z, features)，softmax(logits/temperature)。训练可随机硬路由，编码 argmax。 | 保留；强调无调制标签监督。 |
| 残差专家量化 | 2.2.1.5 | 是 | quant/models/cycle_switchcodec.py | ResidualFSQExpertBank | 每个专家有独立 FSQ 与输入/输出 scale/bias。 | 保留。 |
| 复合 token 生成与解析 | 2.2.1.6 | 是 | quant/models/cycle_switchcodec.py | CycleSwitchQuantizer.encode/decode | token=((expert_id*V_residual)+residual_idx)*V_base+base_idx；decode 用 mod/div 解析。 | 保留。 |
| codec 辅助损失：循环特征、均衡、熵 | 2.2.1.7 | 是 | quant/models/cycle_switchcodec.py | CycleSwitchAutoencoder._aux_loss | cycle_loss=L1(recon_features,target_features)，balance=KL(mean_probs\|\|uniform)，entropy_loss=-entropy。 | 保留；说明 MSE 主损失来自训练配置。 |
| BER 近似损失/调制一致性损失 | 3 替代方案 | 否 | - | - | 当前训练损失未实现 BER surrogate 或调制一致性损失。 | 只能保留为替代方案，不写入当前实施例。 |
| 冻结 CycleSwitch tokenizer | 2.2.2.1 | 是 | models/transformer_quant.py | QuantOutputTransformer.__init__ | tokenizer_type=cycle_switchcodec 分支加载 checkpoint、requires_grad_(False)、eval()。 | 保留。 |
| 下游 mixture/target token 监督 | 2.2.2.2 | 是 | train_transformer_decoder_torchrun.py；models/transformer_quant.py | get_loss_quantized_llm；QuantOutputTransformer.encode | target 转 interleaving 后 tokenizer encode 得到 target_tokens。 | 保留。 |
| teacher forcing 自回归预测 | 2.2.2.3 | 是 | models/transformer_quant.py | QuantOutputTransformer.forward | llm_style 下 target 右移，首 token 设置 start_token。 | 保留。 |
| Transformer cross-attention | 2.2.2.3 | 是 | models/transformer.py | DecoderBlock.attn_2；Transformer.forward | cond 先经 encoder，decoder(input, cond_feature) 中第二注意力层对条件特征做 cross attention。 | 可补充代码证据路径。 |
| 下游优化目标 token 交叉熵 | 2.2.2.4 | 是 | train_transformer_decoder_torchrun.py | get_loss_quantized_llm；token_cross_entropy | 训练 loss 是 token CE；shift_mse/recon_mse 是监控指标。 | 保留并避免把 BER 写成训练 loss。 |
| 推理 generate 后 tokenizer decode | 2.2.2.4 | 是 | models/transformer_quant.py；models/transformer.py | QuantOutputTransformer.generate；Transformer.generate_quantized | 根据 cond 自回归生成 token，再 tokenizer_decode。 | 保留。 |
| BPSK/QPSK 分开 BER 评估 | 2.2.2.5/2.2.3 | 是 | rfcutils2/ber.py；eval.py；train_transformer_decoder_torchrun.py | BER 评估路径 | 代码支持按调制类型评估；BER 不是训练损失。 | 保留为评估指标。 |
| cs2/cs5g1 WaveNet vs CycleSwitch 对比结果 | 2.2.3.2 | 是 | results_compare_wavenet_vs_cycle_switchcodec_ar_cs2_cs5g1.csv | CSV 结果文件 | 44 行，覆盖 cs2/cs5g1、BPSK/QPSK、11 个 SINR。 | 生成表格和图；标注数据源。 |
| cs3/emi CycleSwitch vs WaveNet 对比结果 | 2.2.3.2 | 部分 | results_wavenet.csv；缺少 CycleSwitch 成对 CSV | WaveNet 四干扰源结果；CycleSwitch 对比缺失 | WaveNet 有 88 行四干扰源结果；CycleSwitch 目前只有 cs2/cs5g1 对比 CSV。 | cs3/emi CycleSwitch 对比标为 [ASK USER: 需要提供实验结果]。 |
