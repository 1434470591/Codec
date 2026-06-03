# OMML 公式修复报告

- 输入文件：`/workspace/rf_iclr/patent/output/最终润色版.docx`
- 输出文件：`/workspace/rf_iclr/patent/output/最终润色版_OMML公式修复版.docx`
- 备份文件：`/workspace/rf_iclr/patent/output/backup_最终润色版_before_omml_formula_fix.docx`
- 检测到的公式数量：28
- 成功转换为 OMML 的公式数量：28
- 仍然需要人工确认的公式：无
- 是否检测到 `<m:oMath>` 或 `<m:oMathPara>`：是
- 是否仍残留 LaTeX 命令：否
- 公式编号是否已靠右对齐：是
- 使用的转换工具：Pandoc 公式片段转 DOCX 后提取 OMML；lxml 替换 `word/document.xml` 中的公式表格。
- 新增公式截图或图片：否；输入/输出图片关系和媒体文件计数一致，计数为 (2, 1)
- 未解决问题：无
