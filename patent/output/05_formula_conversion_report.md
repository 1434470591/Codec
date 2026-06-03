# Word 公式转换报告

- 生成方式：Python-only，使用 `python-docx` 写入 DOCX，并使用 `lxml` 插入 Word OMML 公式节点。
- 未调用 pandoc、LibreOffice 或 PDF 导出流程。
- Markdown 展示公式数量：28，编号：式（1）至式（28），连续性：True。
- DOCX OMML 公式数量：28。
- DOCX 独立右对齐编号数量：28。
- 公式编号不写入 OMML 公式对象；编号作为普通 Word 文本位于无边框两列表格右侧单元格。
- DOCX XML 检查：未发现 `$`、`\frac`、`\begin`、`\end`、`\tag`、`\text`、`\operatorname` 残留。
- 式（27）：MSEDB = 10log10(MSE)，无负号。
- 式（28）：BERDB = 10log10(max(BER, 1e-5))；BER 为 0 时写为 -50 dB。
