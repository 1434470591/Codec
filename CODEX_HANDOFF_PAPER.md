# Codex Handoff - Paper

## Current Progress

- Project root: `/workspace/rf_iclr`.
- This handoff tracks the RF Transformer paper reproduction / experiment thread, separate from the patent-development thread.
- Root directory is not a git repository.
- Current RF Transformer paper file:
  - `paper/Lifar 等 - 2026 - The radio-frequency transformer for signal separation.pdf`
- Baseline native codec checkpoint is available at `runs/codec_quant/model_best_ch256_512_512_tfb1.ckpt`.
- Added alternate codec training templates for the narrower/deeper variant at `quant/exp/40k_non_causal_ch128_256_256_tfb4.yaml` and `quant/40k_non_causal_ch128_256_256_tfb4.yaml`.
- Codec source templates under `quant/` and `quant/exp/` now default to `signal_length=2560` to match the active downstream separation task.
- `quant/train.py` now supports explicit `+training.run_dir=...`; when provided, training writes directly to `runs/<run_dir>/` instead of always creating `runs/switchcodec_quantXXXX/`.
- Probe result directories and logs for `codec_probe_ch128_256_256_tfb4_bs*` were intentionally deleted after selecting the launch setting; only the final selected launch batch size is retained here.
- A fresh formal codec training run is active for `quant/40k_non_causal_ch128_256_256_tfb4.yaml` with:
  - `signal_length=2560`
  - `training.batch_size=256`
  - `dataset.root_dir=/workspace/rf_iclr/datasets/qpsk/train`
  - `run_dir=runs/codec_quant_ch128_256_256_tfb4`
  - tmux session: `codec_quant_ch128_256_256_tfb4`
  - log file: `logs/codec_train_ch128_256_256_tfb4_20260526_091304.log`
- Formal codec run `runs/codec_quant_ch128_256_256_tfb4/config` is only partially consistent with the RF Transformer paper:
  - matches the paper's tokenizer direction on `channels=[128,256,256]`, `patch_channels=8`, `resnet_count=3`, `fsq_bits=6`, `num_transformer_blocks=4`, and non-causal operation;
  - does not match the paper's reported `40960`-length tokenizer setting, because the current source-template and active formal run use `signal_length=2560`;
  - the active formal run uses `batch_size=256` on GPU0.
- Historical `runs/codec_quant*/config*` files may still show `signal_length=40960`; those are preserved experiment records and no longer reflect the current source-template default.
- Temporary codec probe runs (`runs/switchcodec_quant0000` to `0003`) and their probe/short-test logs were intentionally deleted after validation.
- Downstream separation uses `run_train.py` / `main_torchrun.py` with `train_transformer_decoder_torchrun.py`.
- Active downstream family uses `configs/cs5g1_qllm_2560_codec_quant_ch256_512_512_tfb1*.py`, which loads the frozen codec from `runs/codec_quant/model_best_ch256_512_512_tfb1.ckpt`.
- Earlier 4-GPU downstream run stopped after step `7430` during periodic test because `datasets/cs5g1/mix_test1` contains corrupt `.npy` files:
  - `datasets/cs5g1/mix_test1/sinr1/sig_19.npy`
  - `datasets/cs5g1/mix_test1/sinr1/sig_2.npy`
- `datasets/cs5g1/mix_test_val` was scanned clean and is the safe periodic-test dataset.
- Patched `train_transformer_decoder_torchrun.py`:
  - supports explicit `trainer_config.resume_from`, preferred over `model_last.pt`;
  - writes checkpoints through a temporary file and `os.replace(...)` to avoid truncated checkpoint targets.
- Historical recovery run used a now-deleted temporary config derived from the 4-GPU formal config to resume from `model_best_val_loss.pt` and restrict periodic test to `mix_test_val`.
- Recovery run log file:
  `logs/downstream_codec_quant_bs128_4gpu_resume_clean_20260524_001825.log`
- The recovery run is no longer active. It failed on `2026-05-24 09:59:06 UTC`:
  - rank 1 raised `RuntimeError: Detected NaN loss at step 116335`;
  - torchrun then terminated the remaining ranks;
  - no active `torchrun` / `main_torchrun.py` worker from this run exists now.
- The latest log shows that periodic test on `mix_test_val` had started successfully before the eventual NaN failure:
  - printed test `MSE` and `BER` arrays by SINR;
  - then resumed training from `Training (111450 / 1000000)`.
- Latest known validation / checkpoint state from offline W&B and checkpoints:
  - parsed 156 validation records from offline W&B;
  - best `val/recon_mse = 0.3298673630` at step `101048`;
  - best `val/shift_mse = 0.1772489846` at step `109964`;
  - best `val/ber = 0.1602641509` at step `101048`;
  - after step `114422`, validation metrics sharply worsened and remained much worse through step `115908`.
- Current GPU state from the prior handoff:
  - the active codec training run is using GPU0;
  - GPU1-3 are effectively idle for this container.

## Current Risks

- `runs/`, `ckpts/`, datasets, logs, and results are protected experiment artifacts.
- Do not modify raw dataset files.
- Avoid `datasets/cs5g1/mix_test1` until corrupt files are replaced or filtered.
- The downstream training is currently stopped; no active training process exists to monitor.
- The most recent downstream blocking issue is numerical instability: `NaN loss` on rank 1 at step `116335`.
- Validation metrics had already degraded substantially after step `114422`, which suggests instability began before the explicit NaN stop.
- Disk remains tight; each full downstream checkpoint is about `2.7 GB`.
- GPU1-3 may not be cleanly free from the container's perspective because other non-visible processes or stale contexts may exist.
- The current source-template default is `signal_length=2560`, while some historical `runs/` codec records still reflect older `40960` experiments.
- The current formal codec run is active in tmux on GPU0 and should not be interrupted while collecting fresh training metrics.

## Next Actions

- Monitor the active codec training run:
  - output dir: `runs/codec_quant_ch128_256_256_tfb4`
  - log file: `logs/codec_train_ch128_256_256_tfb4_20260526_091304.log`
  - tmux session: `codec_quant_ch128_256_256_tfb4`
  - confirm that `model_best.ckpt` and TensorBoard events are written as training proceeds.
- Attempt recovery of the interrupted AR downstream separation model:
  - diagnose the instability window around steps `114422` to `116335`;
  - inspect learning-rate behavior, mixed-precision state, and whether any abnormal batch/data pattern occurred before NaN;
  - compare `model_last.pt` / `model_best_val_loss.pt` saved before the degradation window;
  - before relaunching, add stronger NaN diagnostics or guardrails in `train_transformer_decoder_torchrun.py` if needed;
  - if resuming again, keep `mix_test_val` as the only periodic test dataset unless corrupt files in `mix_test1` are repaired or explicitly filtered.
