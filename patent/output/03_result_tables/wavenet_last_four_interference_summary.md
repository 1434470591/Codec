# WaveNet last 四干扰源同源测试平均指标

MSEDB = -10log10(MSE)。

| 干扰源 | 调制 | SINR点数 | 平均MSE | 平均MSEDB | 平均BER | checkpoint |
|---|---:|---:|---:|---:|---:|---|
| cs2 | BPSK | 11 | 0.047967 | 22.141046 | 0.031984 | model_last.pt |
| cs2 | QPSK | 11 | 0.082226 | 18.591466 | 0.056238 | model_last.pt |
| cs3 | BPSK | 11 | 0.293549 | 8.571758 | 0.238468 | model_last.pt |
| cs3 | QPSK | 11 | 0.334611 | 6.248409 | 0.277176 | model_last.pt |
| cs5g1 | BPSK | 11 | 0.169958 | 10.310235 | 0.125523 | model_last.pt |
| cs5g1 | QPSK | 11 | 0.271255 | 6.174012 | 0.205683 | model_last.pt |
| emi | BPSK | 11 | 0.024206 | 20.685567 | 0.013825 | model_last.pt |
| emi | QPSK | 11 | 0.061831 | 13.878635 | 0.040194 | model_last.pt |
