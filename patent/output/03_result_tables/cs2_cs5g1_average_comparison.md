# cs2/cs5g1 阶段性平均 MSE/BER 对比

| 干扰源 | 调制 | SINR点数 | WaveNet平均MSE | CycleSwitch平均MSE | WaveNet平均BER | CycleSwitch平均BER | CycleSwitch BER胜出次数 | CycleSwitch MSE胜出次数 | 数据来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cs2 | BPSK | 11 | 0.047967 | 0.058099 | 0.031984 | 0.028268 | 7 | 6 | results_compare_wavenet_vs_cycle_switchcodec_ar_cs2_cs5g1.csv |
| cs2 | QPSK | 11 | 0.082226 | 0.104931 | 0.056238 | 0.052333 | 8 | 7 | results_compare_wavenet_vs_cycle_switchcodec_ar_cs2_cs5g1.csv |
| cs5g1 | BPSK | 11 | 0.169958 | 0.204446 | 0.125523 | 0.099154 | 11 | 6 | results_compare_wavenet_vs_cycle_switchcodec_ar_cs2_cs5g1.csv |
| cs5g1 | QPSK | 11 | 0.271255 | 0.404636 | 0.205683 | 0.199314 | 8 | 1 | results_compare_wavenet_vs_cycle_switchcodec_ar_cs2_cs5g1.csv |

说明：仅统计当前已有真实 CSV；不包含缺失的 cs3/emi CycleSwitch 对比。
