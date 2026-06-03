# Codec and Transformer Training Workflow

This project trains the communication-signal codec and the downstream transformer in separate stages.

## 1. Training Stages

### Stage 1: Train the Codec / Tokenizer

Trusted files:

- `quant/train.py`: codec training entry point.
- `quant/exp/40k_non_causal.yaml`: default codec training config.
- `quant/models/cnn.py`: codec model; `Autoencoder` contains encoder, quantizer, and decoder.
- `quant/fsq.py`: finite scalar quantization implementation.
- `quant/datasets.py`: codec dataset loading.

Output:

- Current baseline codec retained by user: `runs/codec_quant/model_best_ch256_512_512_tfb1.ckpt`
- Future codec training runs: `runs/switchcodec_quant*/model_best.ckpt`
- Future codec training runs: `runs/switchcodec_quant*/model_final.ckpt`

### Stage 2: Train the Downstream Transformer

Trusted files:

- `run_train.py`: top-level transformer training launcher.
- `main_torchrun.py`: torchrun/Hydra-style trainer dispatcher.
- `train_transformer_decoder_torchrun.py`: downstream signal-separation trainer.
- `configs/cs5g1_qllm_2560_new.py`: quantized transformer experiment config.
- `models/transformer_quant.py`: loads the trained codec as a frozen tokenizer.

The downstream transformer expects a trained codec checkpoint through `tokenizer_path`, for example:

```python
tokenizer_path = "$CKPTS/token025.ckpt"
```

The `tokenizer_config` in the transformer config must match the codec architecture used to create the checkpoint.

## 2. Current Codec Training Logic

`quant/train.py` reads a Hydra config from `quant/exp/`. The default config is `40k_non_causal.yaml`.

The default codec path is:

1. `quant.datasets.SequenceDataset` reads `.npy` files from `dataset.root_dir`.
2. Each `.npy` file should contain a complex IQ/baseband signal.
3. The dataset converts the complex signal into real/imag interleaving with shape `(2 * signal_length,)`.
4. `quant.models.cnn.Autoencoder` encodes the waveform, quantizes the latent representation, and decodes it back to waveform space.
5. The default loss is `torch.nn.MSELoss`.
6. If VQ/RVQ is enabled, the training loop also adds the quantization loss.
7. Best and final checkpoints are written under `runs/switchcodec_quant*/`.

Default codec config highlights:

```yaml
dataset:
  _target_: quant.datasets.SequenceDataset
  root_dir: "path_to_qpsk_train"
  signal_length: 40960

model:
  _target_: quant.models.cnn.Autoencoder
  patch_channels: 8
  channels: [256, 512, 512]
  resnet_count: 3
  use_fsq: True
  fsq_bits: 6

criterion:
  _target_: torch.nn.MSELoss
```

## 3. Environment Checks

Before running any training, check:

```bash
which python
python --version
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
nvidia-smi
```

Use the project conda environment when available:

```bash
conda run -n rf_iclr python --version
conda run -n rf_iclr python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Do not globally install packages, use `sudo`, or change the conda environment unless explicitly requested.

## 4. Prepare Codec Data

Set the dataset root to a directory containing codec training `.npy` files:

```bash
export DATASETS=/path/to/datasets
```

Expected codec training directory example:

```bash
$DATASETS/qpsk/train
```

Each `.npy` file in that directory should be a complex array, not a dictionary with `sample_soi` / `sample_mix` fields. The local `datasets/test/*/sinr*/sig_*.npy` files are deterministic evaluation samples and are not directly compatible with `SequenceDataset`.

## 5. Run Codec Smoke Test

Run a minimal CPU smoke test first if CUDA is unavailable:

```bash
conda run -n rf_iclr python -m quant.train --config-name 40k_non_causal \
  dataset.root_dir=$DATASETS/qpsk/train \
  training.test_run=True \
  training.device=cpu
```

Run a minimal GPU smoke test only after `nvidia-smi` succeeds:

```bash
conda run -n rf_iclr python -m quant.train --config-name 40k_non_causal \
  dataset.root_dir=$DATASETS/qpsk/train \
  training.test_run=True \
  training.device=cuda
```

Expected smoke-test signs:

- `TEST RUN!`
- `Logging directory runs/switchcodec_quantXXXX`
- TensorBoard reconstruction plot.
- `runs/switchcodec_quantXXXX/config`
- `runs/switchcodec_quantXXXX/summary`
- `runs/switchcodec_quantXXXX/model_best.ckpt`
- `runs/switchcodec_quantXXXX/model_final.ckpt`

## 6. Run Full Codec Training

Only run full training after the smoke test succeeds and GPU availability is confirmed.

Default full codec training:

```bash
conda run -n rf_iclr python -m quant.train --config-name 40k_non_causal \
  dataset.root_dir=$DATASETS/qpsk/train \
  training.device=cuda
```

Safer shortened run:

```bash
conda run -n rf_iclr python -m quant.train --config-name 40k_non_causal \
  dataset.root_dir=$DATASETS/qpsk/train \
  training.device=cuda \
  training.n_epochs=50 \
  training.batch_size=8
```

The default config uses `training.n_epochs: 1000`, so treat it as a long-running job.

## 7. Use the Codec in Transformer Training

Copy or reference the trained codec checkpoint in `$CKPTS`, then update the transformer config if needed:

```python
tokenizer_path = "$CKPTS/token025.ckpt"
```

The downstream transformer config must use the same codec architecture parameters, especially:

- `channels`
- `fsq_bits` or explicit FSQ levels
- `patch_channels`
- `resnet_count`
- `use_fsq` / `use_vq` / `use_rvq`
- `signal_length`

Run transformer smoke test:

```bash
conda run -n rf_iclr python run_train.py --gpu 0 --config cs5g1_qllm_2560_new --testmode
```

Run transformer training only after smoke test and GPU checks:

```bash
conda run -n rf_iclr python run_train.py --gpu 0 --config cs5g1_qllm_2560_new
```

## 8. Important Constraints

- Codec training is waveform reconstruction, not signal separation.
- Transformer training is downstream separation from mixture to target/token target.
- Preserve IQ format and real/imag ordering.
- Current codec input uses real/imag interleaving with shape `(B, 2 * signal_length)`.
- Do not silently change normalization, SNR/SINR settings, sampling rate, modulation labels, or channel assumptions.
- Do not run full training without explicit permission.
- For multi-modulation codec training, add a multi-root dataset or extend `SequenceDataset` to sample from QPSK/BPSK/etc. while preserving the same codec interface.
