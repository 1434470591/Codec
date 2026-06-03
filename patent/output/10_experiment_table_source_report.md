# 实验表格来源报告

- 同源 CycleSwitch+AR raw：`patent/output/03_result_tables/cycle_switchcodec_ar_best_four_interference_raw.csv`，88 行。
- 同源 WaveNet raw：`patent/output/03_result_tables/wavenet_last_four_interference_raw.csv`，88 行。
- 同源合并长表：`patent/output/03_result_tables/four_interference_same_source_full.csv`，176 行。
- zero-shot raw：`patent/output/03_result_tables/zero_shot_cs2_to_cs3_cs5g1_emi_all_raw.csv`，132 行。
- zero-shot mixed：`patent/output/03_result_tables/zero_shot_cs2_to_cs3_cs5g1_emi_mixed_by_sinr.csv`，66 行。
- dB 口径：所有 CSV 的 MSEDB 均按 `10log10(MSE)` 重算；BERDB 均按 `10log10(max(BER, 1e-5))` 重算。
- 指标校验：已检查 682 行 MSE/MSEDB；BER 为 0 且截断为 -50 dB 的行数为 50。
- 正文表格只显示 MSEDB 和 BERDB，线性 BER 仅保留在 CSV 中用于追溯。
- 未生成 plots；`patent/output/04_result_plots/` 保持为空。
