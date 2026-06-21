# Codex Handoff

## Current Progress

- Project root: `/workspace/rf_iclr`.
- Follow `AGENTS.md`: use `rf_iclr` conda env for project Python/eval; do not modify raw datasets, checkpoints, runs, or protected experiment artifacts.
- Current patent work used `patent-write`.
- Latest request completed: initialized git for public upload, created a public-safe `.gitignore`, staged/committed the allowed project scope, and configured GitHub remote `https://github.com/1434470591/codec.git`.
- Push is blocked by missing GitHub HTTPS credentials in the current environment: `GIT_TERMINAL_PROMPT=0 git push -u origin main` failed with `could not read Username for 'https://github.com'`.
- Current README task completed: `README.md` was rewritten into a public-facing project README covering layout, environment, datasets/checkpoints, evaluation, training, patent-oriented experiments, and public-repository safety notes.
- Current LaTeX patent task completed: `最终润色版_latex.tex` now has template-style front matter, WaveNet as prior art 1, FRESH Filter as prior art 2, compressed prior-art defects, bare `IQ` normalized to `I/Q`, and a CycleSwitch codec section rewritten in code-accurate encode/decode order. The codec section now uses compact necessary formulas, includes reconstruction/auxiliary/total codec losses, merges codec encode/decode/loss into one patent-style algorithm, and keeps AR Transformer as the second algorithm. The MoE residual expert formula is formatted as a SwitchCodec-style four-line input-transform/quantize/output-transform/index block under a single formula number. The decode section now explicitly follows token unpacking, base inverse quantization, residual expert inverse quantization, latent addition, rearrange, and upsampling decode. The full LaTeX source has 15 contiguous numbered formulas, 2 algorithm blocks with 输入/输出/初始化/算法过程, no `longtable`, and two-row grouped experiment table headers.
- Root `patent.tex` CycleSwitch Codec algorithm now follows the reference-patent training-loop style in a compact form: 12 `State` entries, only epoch and training mini-batch loops, formula-range-linked tensor flow, backward/Adam/optional EMA updates, and a separate post-training deterministic token encode/decode stage. Explicit residual-expert loops, EMA condition blocks, validation flow, scheduler updates, and best-checkpoint selection are omitted from the algorithm. Formulas remain numbered 1 through 21 and the AR Transformer algorithm was not changed.
- Root `patent.tex` experiment section now omits all zero-shot experiment design/results. The main text contains one four-row same-source summary table, averaging displayed MSE(db)/BER(log10) equally across BPSK, QPSK, and all 11 SINR points for each interference source. The complete emi-QPSK 11-point result remains in Appendix A together with the other seven same-source per-SINR tables. No architecture, training-loss, or result plots were added; the missing active Figure 1 remains a later documentation task.
- Root `patent.tex` section “本发明的技术关键点和欲保护点是什么” is now a single summary paragraph rather than four numbered items, while preserving the four-part protection chain: token-level cyclostationary features, routed shared/base plus residual-expert quantization, reversible composite tokens, and frozen Codec plus AR Transformer separation.
- Appendix A in root `patent.tex` now uses native `\caption{...}` entries inside all eight result-table environments instead of standalone `\paragraph*{表 ...}` headings.
- Current Draw.io task completed: generated `patent/output/02_model_figures/three_stage_cycle_switch_transformer_flow.drawio`, a three-stage data-flow diagram covering CycleSwitch codec/tokenizer, Transformer cross-entropy training, and test-time inference.
- Patent visualization scripts completed. Both scripts now default to the verified `cs5g1-QPSK`, nominal SIR/SINR-field value `0 dB`, sample `000000` scene, use `Noto Serif CJK JP` as the available Songti/宋体-style substitute and `Liberation Serif` as the Times New Roman-style substitute, and embed both fonts in PDF output. The spectrum figure retains a shared-scale 2x2 mixture/SOI/interference/recovered-signal layout and center-band display range `[-2,2]`, with the global top title and metric line removed while preserving the four subplot titles; the recovered output subplot is labeled `恢复信号`. The Codec figure now uses a clean three-column VQ-VAE/FSQ-style discrete bottleneck view without a top-level title: `(a)` supervised QPSK SOI on the left, `(b)` unified-color `z -> token -> zq` 3D quantization space in the middle without quantization-MSE text, `(c)` reconstructed SOI on the right without a legend, plus the runtime-verified `1x5120 -> 1x160x3 -> 1x160 -> 1x160x3 -> 1x5120` path. The displayed waveform window is selected from the true interference signal `mixture - SOI`; the top dimension-flow label boxes are now set to `17 pt` with `round,pad=0.62`, and the lower three subplots remain tightened. The downstream AR interface label, expert-color distinction, bottom token strip, and token-frequency panels were removed. The cs5g1 AR Transformer validation cross-entropy plot retains a log scale with decimal tick labels and no top title.
- ARIS Codex skills installed project-locally from `/root/.cache/aris/Auto-claude-code-research-in-sleep` using the official `tools/install_aris_codex.sh` base `skills-codex` package with `--no-doc`. The managed manifest is `.aris/installed-skills-codex.txt`; 80 symlinked entries are under `.agents/skills/`, including `mermaid-diagram` and `figure-spec`. `AGENTS.md` was intentionally not modified. Reconcile command: `bash /root/.cache/aris/Auto-claude-code-research-in-sleep/tools/install_aris_codex.sh /workspace/rf_iclr --aris-repo /root/.cache/aris/Auto-claude-code-research-in-sleep --reconcile --no-doc`.
- Skill display-name provenance update completed. The previous `local-*` slash-menu names under `/root/.codex/skills/` were replaced with verified open-source provenance names: 13 skills from `xstongxue/best-skills` now use `best-skills-*`, and `handsomestWei/patent-disclosure-skill` now displays as `patent-disclosure-skill`. Physical skill directories were not renamed; `.agents/skills/` ARIS symlinks, `.aris/installed-skills-codex.txt`, `AGENTS.md`, System skills, and GitHub plugin skills were intentionally left unchanged. The new policy and manifest are in `docs/skill_namespace_plan.md` and `docs/skill_display_name_manifest.md`; restart Codex before expecting the `/` menu to refresh.
- Current Mermaid diagram task completed with `aris-mermaid-diagram`: generated a `./quant/` CycleSwitchCodec architecture/data-flow diagram under `figures/`, covering input batching, `CycleSwitchAutoencoder`, cycle feature and neural encoder branches, `CycleRouter`, shared `FSQ`, `ResidualFSQExpertBank`, quantized latent reconstruction, deterministic `encode/decode` token interface, `quant/train.py`, and `quant/inference.py`.
- Current tokenizer figure task completed: `figures/` now has tokenizer-only deterministic diagrams and one AI-enhanced raster illustration. The Mermaid and FigureSpec sources show only the `./quant/` tokenizer path from I/Q input through cycle features, neural latent, router, FSQ/residual experts, and composite token output; detokenizer/decoder/reconstruction paths are intentionally absent. The AI PNG is a visual enhancement for presentation use, not the code-accurate source of truth.
- Current Excalidraw tokenizer figure task completed with `best-skills-excalidraw-diagram`: generated `figures/quant-cycle-switch-tokenizer.excalidraw` and `figures/quant-cycle-switch-tokenizer.md`. The Excalidraw graph shows only `CycleSwitchAutoencoder.encode(x)`: I/Q input splits into `CycleFeatureExtractor` and `DownSampler/Rearrange`, then enters `CycleRouter`, shared `FSQ`, `ResidualFSQExpertBank`, all-expert residual indices, gather by `expert_id`, composite token packing, and final `Composite tokens`. It intentionally excludes `decode(tokens)`, `UpSampler`, reconstruction, detokenizer, and training reconstruction paths.
- Current Draw.io tokenizer figure task completed with `best-skills-drawio-diagram`: generated `figures/quant-cycle-switch-tokenizer-sac-style.drawio` and `figures/quant-cycle-switch-tokenizer-sac-style.md`. The diagram is now a left-to-right tokenizer-only data-flow view that emphasizes only updateable network components with thick borders: `E_\theta` DownSampler, `g_\phi` Router, and `R_\psi` Residual expert bank. Deterministic/fixed operations such as `Φ_c`, `Q_0`, `argmax`, `gather`, and `pack` remain as light operator blocks. Variables are not drawn as standalone boxes; edge labels use bold letters for vector/sequence quantities and italic letters for scalar indices. The content remains strictly tokenizer-only for `CycleSwitchAutoencoder.encode(x)` and excludes `decode(tokens)`, `UpSampler`, reconstruction, detokenizer, `codes_from_indices`, AR Transformer, and training reconstruction paths.
- Current AAAI-style Draw.io architecture figure completed with `best-skills-drawio-diagram`: generated `figures/cycleswitch-autoencoder-aaai-style.drawio` and `figures/cycleswitch-autoencoder-aaai-style.md`. The figure uses the SAC Figure 2-inspired left-to-right dual-branch style, but content is code-grounded in `quant/models/cycle_switchcodec.py` and `quant/fsq.py`: `I/Q input -> CycleFeatureExtractor / DownSampler -> CycleRouter + Shared FSQ + ResidualFSQExpertBank -> UpSampler reconstruction`, with a deterministic composite-token export branch. Trainable modules are highlighted as `E_\theta`, `g_\phi`, `R_\psi`, and `D_\theta`; fixed operations are light gray. Variables appear only as Draw.io LaTeX edge labels wrapped in `\[` and `\]`, with `\mathbf{}`/`\boldsymbol{}` for tensors and ordinary math italics for scalar indices.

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
- `patent/output/02_model_figures/three_stage_cycle_switch_transformer_flow.drawio`
- `scripts/plot_single_sample_separation_spectrum.py`
- `scripts/generate_patent_visualizations.py`
- `figures/quant-cycle-switch-tokenizer.excalidraw`
- `figures/quant-cycle-switch-tokenizer.md`
- `figures/quant-cycle-switch-tokenizer-sac-style.drawio`
- `figures/quant-cycle-switch-tokenizer-sac-style.md`
- `patent/output/04_result_plots/cs5g1_qpsk_sinr_plus0_sample000000_four_spectra.pdf`
- `patent/output/04_result_plots/cycle_switchcodec_soi_token_reconstruction_cs5g1_qpsk_sinr_plus0_sample000000.pdf`
- `patent/output/04_result_plots/cs5g1_ar_transformer_validation_cross_entropy_loss.pdf`
- `patent/output/04_result_plots/result_figures_experiment_analysis.md`
- `.aris/installed-skills-codex.txt`
- `.agents/skills/` project-local ARIS Codex skill symlinks
- `docs/skill_namespace_plan.md`
- `figures/quant-cycle-switchcodec-architecture.mmd`
- `figures/quant-cycle-switchcodec-architecture.md`
- `figures/quant-cycle-switchcodec-architecture.png`
- `figures/specs/quant-cycle-switchcodec-architecture-formal.json`
- `figures/quant-cycle-switchcodec-architecture-formal.svg`
- `figures/quant-cycle-switchcodec-architecture-formal.pdf`
- `figures/quant-cycle-switchcodec-tokenizer-ai.png`

## Metric Policy

- `MSEDB = 10log10(MSE)`, no negative sign.
- `BERDB = 10log10(max(BER, 1e-5))`; zero BER is clipped to `-50 dB`.
- Patent正文表格 only shows MSEDB and BERDB. CSV files retain linear `mse` and `ber` for traceability.
- `patent/output/04_result_plots/` contains PDF-only spectrum, Codec-reconstruction, and AR-loss visualizations; all PNG outputs were deleted.
- `patent/output/最终润色版.pdf` does not exist.
- The visualization PDFs are independent of the patent LaTeX source; no patent-body PDF, `.bib`, `.cls`, or DOCX was generated by this visualization task.
- `generate_latex_tex_only.py` now regenerates the fixed-front-matter compact-formula/algorithm version and validates 15 formula tags, 2 algorithm environments, required algorithm labels, no `\Require`/`\Ensure`, no bare `IQ`, no `longtable`, no source-code API names in the patent body, prior-art section order, compressed defect lists, and grouped CycleSwitch+AR/WaveNet table headers.

## Validation

- Repaired DOCX is a valid zip and `word/document.xml` parses with lxml.
- Repaired DOCX contains 28 Pandoc-generated OMML formulas, including structured fraction/summation/subscript/superscript nodes.
- Repaired DOCX has no raw `\frac`, `\sum`, `\hat`, `\epsilon`, `\alpha`, `\beta`, `\delta`, `$$`, `\[`, `\]`, `\(`, or `\)` remnants in `word/document.xml`.
- Equation numbers `(1)` through `(28)` are not part of OMML formula objects; each is ordinary text in a separate right-aligned cell of a borderless 3-column table.
- Formula numbers in Markdown are contiguous from 式（1） to 式（28）.
- Same-source long table row count is 176; zero-shot mixed table row count is 66.
- LaTeX source static check passed: `最终润色版_latex.tex` contains `\documentclass`, `\begin{document}`, `\end{document}`, template-style `案\hspace{3em}号`, centered inventor line, WaveNet/FRESH prior-art order, 15 contiguous `\tag{1}` to `\tag{15}`, exactly 2 `algorithm` environments with 输入/输出/初始化/算法过程 labels, no missing formula references, no bare `IQ`, no `longtable`, grouped model headers using `\multicolumn{2}{c}{CycleSwitch+AR}` and `\multicolumn{2}{c}{WaveNet}`, code-aligned CycleSwitch encode/decode/loss flow including explicit decode `Q_0^{-1}`/`Q_{expert}^{-1}`/`zq`/`Rearrange`/`D_\theta`, and no `$$`, Markdown image syntax, Markdown table separators, TODO/ASK markers, source-code API names, or linear BER table headers.
- MacBook LaTeX compile context generated; it lists required files, directory layout, XeLaTeX/MacTeX commands, patent context, formula count, metric definitions, and common compile errors.
- Draw.io XML validation passed for `three_stage_cycle_switch_transformer_flow.drawio`: XML parses successfully, contains 67 `mxCell` elements and 32 edges, all edge endpoints exist, and no unescaped ampersands were detected.
- cs5g1-QPSK visualization validation passed: nominal 0 dB maps to `sinr10`; the sample path is `datasets/patent/bpsk_qpsk_50_50/separation_cs5g1_2560/test_qpsk_2560/sinr10/qpsk_sig_000000.npy`; actual sample SINR is `-1.449767 dB`; mixture/SOI/interference and separated output lengths are 2560; `SOI + interference == mixture` exactly; spectrum MSEDB is `-17.280236 dB` and BERDB is `-20.253059 dB`.
- Codec QPSK visualization validation passed: Codec input remains the supervised SOI, while the displayed waveform window is selected from the true interference signal `mixture - SOI` by maximizing `min(std(I), std(Q))`; for this sample it selects complex-sample indices `1888:2144`, with interference `std(I)=1.009666085` and `std(Q)=0.9513063431`. Codec reconstruction MSE is `2.110183959e-05`; quantization MSE is `0.4432220757`; the explicit Codec path is `input_iq=(1,5120) -> encoded_latent=(1,160,3) -> tokens=(1,160) -> quantized_latent=(1,160,3) -> reconstruction_iq=(1,5120)`, matches public encode/decode behavior, and parsed token indices repack exactly.
- Visualization PDF validation passed: `patent/output/04_result_plots/` contains exactly three PDF files, one Markdown analysis file, and no PNG, `*bpsk*`, `*minus3*`, `cs2*`, or `cs3*` PDFs. Extracted text contains Chinese labels and axes; the spectrum PDF no longer contains the removed global title `CS5G1 / QPSK / 标称 SIR=0 dB / 样本 000000` or the global metric line, while still preserving the four subplot titles and using `恢复信号` for the recovered output subplot; `pdffonts` reports embedded `NotoSerifCJKjp-Regular` and `LiberationSerif` in all three PDFs; the spectrum display remains `[-2,2]`; the cleaned QPSK Codec PDF keeps the data-flow labels at `17 pt` with `round,pad=0.62`, uses `(a)/(b)/(c)` subplot labels, keeps the right reconstructed-SOI subplot without a legend, and no longer contains the removed top title, `量化 MSE`, `专家0`, `专家1`, `下游接口`, `AR Transformer 的 SOI token`, `离散 token 条带`, `本样本 token 频次`, or normalized token heatmap wording; the cs5g1 AR loss contains 284 raw validation points with best loss `0.4526689053` at step `41869` and no top title.
- Result-figure analysis Markdown generated at `patent/output/04_result_plots/result_figures_experiment_analysis.md`. It analyzes only the current three cs5g1-QPSK/0 dB PDF figures, keeps relative PDF links, records the verified spectrum metrics, Codec path/reconstruction metrics, token interpretation, and AR loss best value, and does not introduce zero-shot claims, expert-distribution discussion, or fixed modulation-to-expert binding.
- ARIS Codex install validation passed: dry-run reported `CREATE: 80` and `CONFLICT: 0`; installed manifest exists; `.agents/skills` contains 80 symlinks; `mermaid-diagram` and `figure-spec` are symlinked; `git status --short -- .agents .aris AGENTS.md CODEX_HANDOFF.md` shows `.agents/`, `.aris/`, and `CODEX_HANDOFF.md` changes only, with no `AGENTS.md` change.
- Skill namespace plan validation passed: `docs/skill_namespace_plan.md` exists, is non-empty, and contains required examples including `ARIS/mermaid-diagram`, `ARIS/figure-spec`, `Diagram/drawio-diagram`, `Patent/patent-write`, and `Paper/paper-write`; `.agents/skills/mermaid-diagram` and `.agents/skills/figure-spec` remain symlinks; `.aris/installed-skills-codex.txt` remains the ARIS-managed manifest; `AGENTS.md` remains unmodified.
- Quant Mermaid diagram validation passed: `.mmd` contains raw Mermaid only, `.md` wraps identical Mermaid code, required blocks include `CycleSwitchAutoencoder`, `CycleFeatureExtractor`, `CycleRouter`, `shared FSQ`, `ResidualFSQExpertBank`, `encode(x)`, `decode(tokens)`, `quant/train.py`, and `quant/inference.py`; PNG renders successfully at `1384x3401`. Local `mmdc` was unavailable and `npx @mermaid-js/mermaid-cli` could not complete Puppeteer setup in this container, so the PNG was rendered via Mermaid's online renderer with the same Mermaid source and then visually reviewed.
- Tokenizer figure validation passed: Mermaid `.mmd`/`.md`, FigureSpec JSON, and formal SVG contain `CycleSwitch Tokenizer`, `CycleFeature`, `CycleRouter`, `FSQ`, `ResidualFSQ`, and `Composite tokens`, with no `decode(tokens)`, `UpSampler`, `Reconstruction`, or `detokenizer` text. FigureSpec validate passed, SVG/PDF were regenerated, and `figures/quant-cycle-switchcodec-architecture.png` was refreshed from the tokenizer-only formal SVG. AI bitmap `figures/quant-cycle-switchcodec-tokenizer-ai.png` was generated with built-in imagegen and copied into the workspace as a presentation-oriented tokenizer illustration; PNG header validation reports 1881x836 RGB.

## Current Risks

- Git initial commit exists locally: `08d4fe1 Initial public project upload` on branch `main`.
- The `codec` remote appears reachable and empty via read-only `git ls-remote --heads origin`, but the initial commit has not been pushed.
- Public upload scope excludes datasets, checkpoints, runs, logs, results, outputs, `flash-attention/`, `paper/*.pdf`, and `CODEX_HANDOFF*.md`; `patent/` is intentionally included.
- `README.md` has local uncommitted changes after the initial upload commit.
- Current tracked LaTeX changes pending commit: `patent/output/generate_latex_tex_only.py` and `patent/output/最终润色版_latex.tex`.
- Many older `patent/output/` tracked report/docx files are currently deleted in the worktree; this task intentionally restored only `generate_latex_tex_only.py` and `最终润色版_latex.tex`.
- The repaired DOCX is the preferred handoff file for formula quality: `patent/output/最终润色版_OMML公式修复版.docx`.
- Exact Word-side visual layout can still be spot-checked before filing.
- Protected artifacts under datasets, ckpts, runs, logs, and results remain untouched.
