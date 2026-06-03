# Codex Handoff

## Current Progress

- Project root: `/workspace/rf_iclr`.
- Follow `AGENTS.md`: use `rf_iclr` conda env for project Python/eval; do not modify raw datasets, checkpoints, runs, or protected experiment artifacts.
- Current patent work used `patent-write`.
- Latest request completed: initialized git for public upload, created a public-safe `.gitignore`, staged/committed the allowed project scope, and configured GitHub remote `https://github.com/1434470591/codec.git`.
- Push is blocked by missing GitHub HTTPS credentials in the current environment: `GIT_TERMINAL_PROMPT=0 git push -u origin main` failed with `could not read Username for 'https://github.com'`.
- Current README task completed: `README.md` was rewritten into a public-facing project README covering layout, environment, datasets/checkpoints, evaluation, training, patent-oriented experiments, and public-repository safety notes.

## Generated Files

- `patent/output/generate_final_docx_python.py`
- `patent/output/fix_docx_omml_formulas.py`
- `patent/output/最终润色版.md`
- `patent/output/最终润色版.docx`
- `patent/output/backup_最终润色版_before_omml_formula_fix.docx`
- `patent/output/最终润色版_OMML公式修复版.docx`
- `patent/output/equations_manifest.md`
- `patent/output/OMML公式修复报告.md`
- `patent/output/generate_latex_tex_only.py`
- `patent/output/最终润色版_latex.tex`
- `patent/output/macbook_latex_compile_context.md`
- `patent/output/05_formula_conversion_report.md`
- `patent/output/07_final_polish_summary.md`
- `patent/output/08_docx_style_report.md`
- `patent/output/10_experiment_table_source_report.md`

## Metric Policy

- `MSEDB = 10log10(MSE)`, no negative sign.
- `BERDB = 10log10(max(BER, 1e-5))`; zero BER is clipped to `-50 dB`.
- Patent正文表格 only shows MSEDB and BERDB. CSV files retain linear `mse` and `ber` for traceability.
- `patent/output/04_result_plots/` is empty; no plots were generated.
- `patent/output/最终润色版.pdf` does not exist.
- Latest LaTeX request only generated `.tex`; no `.pdf`, `.bib`, or `.cls` files were generated.

## Validation

- Repaired DOCX is a valid zip and `word/document.xml` parses with lxml.
- Repaired DOCX contains 28 Pandoc-generated OMML formulas, including structured fraction/summation/subscript/superscript nodes.
- Repaired DOCX has no raw `\frac`, `\sum`, `\hat`, `\epsilon`, `\alpha`, `\beta`, `\delta`, `$$`, `\[`, `\]`, `\(`, or `\)` remnants in `word/document.xml`.
- Equation numbers `(1)` through `(28)` are not part of OMML formula objects; each is ordinary text in a separate right-aligned cell of a borderless 3-column table.
- Formula numbers in Markdown are contiguous from 式（1） to 式（28）.
- Same-source long table row count is 176; zero-shot mixed table row count is 66.
- LaTeX source static check passed: `最终润色版_latex.tex` contains `\documentclass`, `\begin{document}`, `\end{document}`, 28 contiguous `\tag{1}` to `\tag{28}`, and no `$$`, Markdown image syntax, or Markdown table separators.
- MacBook LaTeX compile context generated; it lists required files, directory layout, XeLaTeX/MacTeX commands, patent context, formula count, metric definitions, and common compile errors.

## Current Risks

- Git initial commit exists locally: `08d4fe1 Initial public project upload` on branch `main`.
- The `codec` remote appears reachable and empty via read-only `git ls-remote --heads origin`, but the initial commit has not been pushed.
- Public upload scope excludes datasets, checkpoints, runs, logs, results, outputs, `flash-attention/`, `paper/*.pdf`, and `CODEX_HANDOFF*.md`; `patent/` is intentionally included.
- `README.md` has local uncommitted changes after the initial upload commit.
- The repaired DOCX is the preferred handoff file for formula quality: `patent/output/最终润色版_OMML公式修复版.docx`.
- Exact Word-side visual layout can still be spot-checked before filing.
- Protected artifacts under datasets, ckpts, runs, logs, and results remain untouched.
