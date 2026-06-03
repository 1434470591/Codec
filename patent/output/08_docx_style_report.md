# DOCX 样式与有效性报告

- 输出文件：`/workspace/rf_iclr/patent/output/最终润色版.docx`。
- DOCX 大小：162355 bytes。
- 有效性：DOCX 是有效 zip，`word/document.xml` 可由 lxml 解析。
- 正文：生成脚本将中文正文设置为宋体 12 磅，英文和数字设置为 Times New Roman 12 磅。
- 标题/图题/表题：生成脚本设置为黑体。
- 表格：正文表格使用宋体，字号压缩以避免宽表溢出。
- 公式：公式本体为 OMML 节点，不是图片，也不是原始 LaTeX 字符串。
- 公式编号：编号不属于 OMML 公式对象，而是放入无边框两列表格的右侧单元格并设置右对齐。
- PDF：未生成，且 `patent/output/最终润色版.pdf` 不存在。
