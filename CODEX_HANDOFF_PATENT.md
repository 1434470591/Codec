# Codex Handoff - Patent

## Current Progress

- Project root: `/workspace/rf_iclr`.
- Patent thread focus: apply SwitchCodec-style adaptive residual-expert sparse quantization plus cyclic / periodic RF priors to the RF Transformer codec / tokenizer stage.
- Key references:
  - `paper/Gardner - 1993 - Cyclic Wiener filtering theory and method.pdf`
  - `paper/Wang 等 - 2026 - SwitchCodec adaptive residual-expert sparse quantization for high-fidelity neural audio coding.pdf`
  - `paper/Lifar 等 - 2026 - The radio-frequency transformer for signal separation.pdf`
- Baseline RF Transformer codec checkpoint: `runs/codec_quant/model_best_ch256_512_512_tfb1.ckpt`.

### Codec Work

- Added single-carrier BPSK support in `rfcutils2/bpsk_helper_fn.py` and exported it from `rfcutils2/__init__.py`.
- Added `quant/models/cycle_switchcodec.py` with `CycleSwitchAutoencoder`:
  - shared FSQ base quantizer;
  - cycle-feature router;
  - residual FSQ expert bank;
  - default `num_experts=2`, intended for BPSK/QPSK first-stage codec work.
- Generated reduced 1/5 patent codec dataset at `datasets/patent/bpsk_qpsk_50_50`:
  - train: `19000` files = `9500` BPSK + `9500` QPSK;
  - val: `1000` files = `500` BPSK + `500` QPSK;
  - each file is `(40960,) complex64`; codec training crops `signal_length=2560`.
- Best completed Cycle-SwitchCodec run:
  - config: `quant/exp/cycle_switchcodec_bpsk_qpsk_patent_bs256_cosine_lr1e-4_to1e-6.yaml`;
  - checkpoint: `runs/cycle_switchcodec_bpsk_qpsk_patent_bs256_cosine_lr1e-4_to1e-6/best_val.ckpt`;
  - best `val/loss = 2.1736745111411437e-05` at epoch `994`;
  - final `val/loss = 2.2354737666319124e-05` at epoch `999`.

### Downstream Separation Work

- Downstream training now uses patent SOI data:
  - SOI: `datasets/patent/bpsk_qpsk_50_50/train` with 50% BPSK and 50% QPSK;
  - frozen tokenizer: Cycle-SwitchCodec checkpoint above;
  - model path supports `tokenizer_type="cycle_switchcodec"` in `models/transformer_quant.py`.
- Mixed BPSK/QPSK evaluation support is implemented:
  - deterministic mixture files may carry `soi_type_id`;
  - BPSK and QPSK BER can be computed separately through `rfcutils2/ber.py`, `rfcutils2/utils.py`, `eval.py`, and `train_transformer_decoder_torchrun.py`;
  - `utils/rf_dataset.py` expands `$DATASETS` paths and returns optional `soi_type_id`.
- Formal CS5G1 separation data:
  - root: `datasets/patent/bpsk_qpsk_50_50/separation_cs5g1_2560`;
  - interference: `datasets/cs5g1/interference`;
  - val: `mix_val_2560`, `5000` files = `2500` BPSK + `2500` QPSK;
  - test: `test_bpsk_2560` and `test_qpsk_2560`, each with `11` SINR folders and `50` files per SINR.
- Formal CS2 separation data:
  - root: `datasets/patent/bpsk_qpsk_50_50/separation_cs2_2560`;
  - interference: `datasets/cs2/interference`;
  - same val/test structure as CS5G1.
- Formal CS3 separation data:
  - root: `datasets/patent/bpsk_qpsk_50_50/separation_cs3_2560`;
  - interference: `datasets/cs3/interference`;
  - config: `configs/patent_cs3_qllm_2560_cycle_switchcodec_bs128_2gpu.py`;
  - same val/test structure as CS5G1.
- Formal EMI separation data:
  - root: `datasets/patent/bpsk_qpsk_50_50/separation_emi_2560`;
  - interference: `datasets/emi/interference`;
  - config: `configs/patent_emi_qllm_2560_cycle_switchcodec_bs128_2gpu.py`;
  - same val/test structure as CS5G1.
- CS3/EMI downstream smoke status:
  - CS3 GPU0/1 smoke passed with `--testmode` and `max_steps=2`;
  - EMI GPU2/3 smoke passed with `--testmode` and `max_steps=2`;
  - smoke checkpoint/log artifacts were removed, and formal CS3/EMI checkpoint directories remain absent.
- Available downstream checkpoints:
  - CS5G1:
    - config: `configs/patent_cs5g1_qllm_2560_cycle_switchcodec_bs128_2gpu.py`;
    - log: `logs/patent_cs5g1_downstream_gpu01_20260527_212444.log`;
    - ckpt dir: `ckpts/patent_cs5g1_qllm_2560_cycle_switchcodec_bs128_2gpu_fp16`.
  - CS2:
    - config: `configs/patent_cs2_qllm_2560_cycle_switchcodec_bs128_2gpu.py`;
    - log: `logs/patent_cs2_downstream_gpu23_20260527_212444.log`;
    - ckpt dir: `ckpts/patent_cs2_qllm_2560_cycle_switchcodec_bs128_2gpu_fp16`.
- Downstream training has been paused:
  - stopped tmux sessions `patent_cs3_downstream_gpu01`, `patent_emi_downstream_gpu23`, and `patent_downstream_results_export_waiter`;
  - no downstream `torchrun/main_torchrun.py` process remains active.
- Formal Cycle-SwitchCodec + AR Transformer checkpoints to keep:
  - CS2 best: step `30694`, `val/loss=0.3040`;
  - CS3 best: original step `74947`, `val/loss=0.4516`;
  - CS5G1 best: step `41869`, `val/loss=0.4527`;
  - EMI best: step `327204`, `val/loss=0.1535`.
- CS3 recovery cleanup:
  - deleted degraded recovered `model_last.pt`;
  - deleted recovery wandb run `offline-run-20260529_204301-ocen7mg8`;
  - retained original CS3 wandb run `offline-run-20260528_182119-7vb7d60w` and `model_best_val_loss.pt`.
- WaveNet baseline status:
  - tmux `patent_wavenet_4gpu_bs64` is no longer running;
  - script: `scripts/run_patent_wavenet_4gpu_bs64_parallel.sh`;
  - configs:
    - shared formal base: `configs/patent_wavenet_2560_bpsk_qpsk_bs64_base.py`;
    - `configs/patent_cs2_wavenet_2560_bpsk_qpsk_bs64.py` on GPU0;
    - `configs/patent_cs3_wavenet_2560_bpsk_qpsk_bs64.py` on GPU1;
    - `configs/patent_cs5g1_wavenet_2560_bpsk_qpsk_bs64.py` on GPU2;
    - `configs/patent_emi_wavenet_2560_bpsk_qpsk_bs64.py` on GPU3.
  - WaveNet uses `batch_size=64`, single-GPU non-DDP, `fp16=True`, and `save_every=1000000000`.
  - All four bs64 jobs saved `model_last.pt` / `model_best_val_loss.pt` at or before step `2970`, then failed during epoch-10 test because non-DDP WaveNet evaluation called `dist.all_gather` without an initialized process group.
  - `train_transformer_decoder_torchrun.py` now skips distributed reduction when `distributed=False` or `world_size<=1`.
  - Best validation losses at failure: CS2 `0.0770495757`, CS3 `0.3083103597`, CS5G1 `0.2171835601`, EMI `0.0471166223`.
  - Stage-2970 WaveNet best checkpoints were evaluated successfully, and `results_wavenet.csv` now contains `88` rows = `4` interferences * `2` modulations * `11` SINR values.
  - Test/eval batch size is now treated as `1` for comparisons. CS2/CS5G1 WaveNet batch-1 results are in `results_wavenet_cs2_cs5g1_bs1.csv`.
  - Deleted intermediate WaveNet `bs8` and `bs32` checkpoint directories, trial configs, and trial run scripts; retained the formal `bs64` configs, run script, and four `bs64` checkpoint directories.
- WaveNet vs Cycle-SwitchCodec + AR Transformer comparison:
  - Cycle CS2/CS5G1 batch-1 results: `results_cycle_switchcodec_ar_cs2_cs5g1.csv`;
  - comparison CSV: `results_compare_wavenet_vs_cycle_switchcodec_ar_cs2_cs5g1.csv`;
  - comparison covers `cs2` and `cs5g1`, BPSK/QPSK, all `11` SINR values.
- Zero-shot downstream evaluation scripts are prepared:
  - shared exporter: `scripts/export_patent_zero_shot_results_csv.py`;
  - Cycle entrypoint: `scripts/run_patent_zero_shot_cycle_switchcodec_ar.sh`;
  - WaveNet entrypoint: `scripts/run_patent_zero_shot_wavenet.sh`;
  - default evaluates only cross-interference pairs, e.g. `cs2 -> cs3`, and skips same-source pairs;
  - eval batch size starts from checkpoint `cfg.trainer_config.batch_size` and halves on CUDA OOM down to `1`;
  - `cs2 -> cs3` smoke passed for both Cycle and WaveNet with `eval_batch_size=64`; smoke CSV artifacts were removed.
- Patent draft:
  - initial technical disclosure draft: `PATENT_DRAFT_CYCLE_SWITCHCODEC_AR_TRANSFORMER.md`;
  - covers Cycle-SwitchCodec flow, cyclic feature integration, composite token formula, AR Transformer downstream separation, draft claims, abstract, and proposed figures.
- Patent template materials:
  - template: `patent/【模板】技术交底书_wbt.docx`;
  - example: `patent/【范例】技术交底书_一种信道鲁棒的在线调制识别方法及系统.pdf`;
  - required disclosure structure from the template: case/title/inventors/contact, related technical background, closest prior-art implementations, prior-art defects, technical problem, complete technical solution, alternative embodiments, and key technical/protection points;
  - the example uses a staged structure with background, existing methods and shortcomings, problem statement, complete method flow, equations, figures, and module-level description; future patent drafts should map Cycle-SwitchCodec content into this structure instead of only using paper-style sections.
- Template-aligned technical disclosure generated:
  - Markdown: `patent/技术交底书_CycloSwitch循环平稳感知RF编解码及分离方法.md`;
  - DOCX: `patent/技术交底书_CycloSwitch循环平稳感知RF编解码及分离方法.docx`;
  - source template was copied and only the generated DOCX body was replaced; current template SHA1 is `63cca3c7e1f64168ad9eee62bed21af62c8b1f8d`;
  - personal fields are still placeholders: case number, inventors, writer, phone, email.
- Code-consistency revision generated under `patent/output/`:
  - `初稿_代码一致性核查版.md` and `初稿_代码一致性核查版.docx`;
  - method-code review: `00_method_code_consistency_review.md`;
  - unsupported/missing feature list: `01_missing_or_unsupported_features.md`;
  - Draw.io model figures and preview: `02_model_figures/model_architecture.drawio`, `.png`, `.svg`, and caption md;
  - real-result tables/plots from existing CSVs: `03_result_tables/`, `04_result_plots/`;
  - formula conversion report: `05_formula_conversion_report.md`;
  - revision summary: `06_revision_summary.md`;
  - original draft backups: `patent/output/original_backup/`.
- Final patent polish generated under `patent/output/`:
  - `最终润色版.md` and `最终润色版.docx`;
  - `07_final_polish_summary.md`;
  - WaveNet last four-interference same-source results:
    `03_result_tables/wavenet_last_four_interference_raw.csv` and
    `03_result_tables/wavenet_last_four_interference_summary.csv/.md`.
- Final polish changed closest prior art to:
  - FRESH Filter based on cyclostationary periodicity;
  - WaveNet waveform-supervised learning.
  RF Transformer fixed codec and SwitchCodec are no longer used as the main prior-art categories in the patent body.
- Final patent body now removes source-code correspondence, code paths, function names, TODO/ASK/agent confirmation markers, and code-consistency wording. Code evidence remains only in validation reports.
- CycleSwitch+AR best four-interference export was attempted after adding `msedb`/checkpoint-name support, but failed with CUDA OOM on GPU3 during model load. WaveNet last four-interference export completed.
- Environment for revision:
  - `python-docx` installed in `rf_iclr`;
  - `pandoc` and `libreoffice` are available via system apt fallback;
  - final generated docx was verified as a valid zip with `115` OMML formula tags and no raw `$...$` / `$$...$$` math markers in `word/document.xml`.
  - `model_architecture.drawio` parses as XML; LibreOffice can open/export the generated docx to PDF in a temp directory.
- Patent disclosure section `2.2 本发明提供的完整技术方案` has been restructured into code-evidence-based sections:
  - `2.2.1 CycleSwitch codec/tokenizer 技术方案`;
  - `2.2.2 AR Transformer 下游信号分离技术方案`;
  - `2.2.3 实施例参数与实验验证` as supporting evidence only, not a third technical category.
- Formulas in `2.2` are restricted to operations with source-code counterparts:
  - codec formulas map to `quant/models/cycle_switchcodec.py`;
  - AR Transformer formulas map to `models/transformer_quant.py` and `train_transformer_decoder_torchrun.py`;
  - the draft explicitly states that expert routing has no BPSK/QPSK label supervision and that BER is an evaluation metric, not a training loss.
- Added a `技术方案与源代码对应关系` table inside the disclosure draft to make each implemented module/formula traceable to code.

## Innovation Direction

- Codec-side novelty candidate:
  - SwitchCodec-style adaptive residual expert quantization for RF codec/tokenizer;
  - cycle/cyclostationary features as explicit routing or regularization priors;
  - RF-specific motivation: BPSK and QPSK differ in modulation structure and cyclic statistics, making expert routing interpretable.
- RF Transformer baseline codec/tokenizer is the carrier architecture, not the novelty by itself.
- Downstream separation innovation is still pending; do not invent separation-side patent claims until a concrete mechanism is identified.

## Current Risks

- Keep implementation, patent concept, and eventual legal claims separate.
- Avoid presenting existing RF Transformer paper contributions as new patent novelty.
- Current codec/downstream work uses `signal_length=2560`; the RF Transformer paper reports `40960` in relevant contexts, so note this mismatch explicitly in reports.
- `runs/`, `ckpts/`, `datasets/`, `logs/`, `results/`, and `paper/` are protected experiment artifacts.
- Do not delete `datasets/qpsk`; it is still present and should remain untouched unless explicitly requested.
- Downstream training is currently paused; do not resume CS3/EMI unless explicitly requested.

## Next Actions

- Use retained `model_best_val_loss.pt` files for formal downstream reporting.
- If needed, regenerate four-interference Cycle-SwitchCodec + AR Transformer `results.csv` from retained best checkpoints with test batch size `1`.
- Decide whether to resume or restart the four bs64 WaveNet jobs after the single-process test fix.
- If WaveNet is resumed/restarted and completes more training, regenerate and verify `results_wavenet.csv`.
- Report four-interference results:
  - `cs2`, `cs3`, `cs5g1`, `emi`;
  - BPSK and QPSK MSE/BER by SINR.
- Run full zero-shot evaluation when needed:
  - `CUDA_VISIBLE_DEVICES=0 bash scripts/run_patent_zero_shot_cycle_switchcodec_ar.sh`;
  - `CUDA_VISIBLE_DEVICES=0 bash scripts/run_patent_zero_shot_wavenet.sh`;
  - expected output per model is `264` rows = `4` train interferences * `3` unseen test interferences * `2` modulations * `11` SINR values.
- Evaluate Cycle-SwitchCodec interpretability:
  - compare BPSK/QPSK reconstruction quality;
  - inspect expert usage by modulation type;
  - compare cycle-feature preservation against fixed-FSQ baseline.
- Draft patent concept around codec-side cycle-conditioned residual expert quantization.
- Refine `PATENT_DRAFT_CYCLE_SWITCHCODEC_AR_TRANSFORMER.md` after adding experimental evidence:
  - BPSK/QPSK expert usage;
  - fixed codec vs Cycle-SwitchCodec reconstruction;
  - same-source and zero-shot BER/MSE comparisons;
  - `lambda_cycle` and expert-count ablations.
- Review and fill `patent/技术交底书_CycloSwitch循环平稳感知RF编解码及分离方法.md` / `.docx`:
  - replace placeholder case/inventor/writer/contact fields;
  - decide whether to keep title as `一种循环平稳感知的多专家无线通信信号编解码及分离方法`;
  - review generated diagrams in `patent/output/02_model_figures/` and decide which to include in the official filing draft;
  - add full four-interference CycleSwitch comparison and zero-shot result tables when ready.
- If the patent draft is revised again, keep `2.2` split into codec and AR Transformer categories and do not add formulas unless they are directly traceable to source code.
