# RF Codec and Transformer

This repository contains PyTorch code for communication-signal representation learning, neural codec / tokenizer training, and downstream RF signal separation. The codebase includes the original RF Transformer evaluation flow, codec reconstruction training, WaveNet baselines, and patent-oriented CycleSwitch codec/tokenizer experiments.

The project works with complex IQ/baseband waveforms. Dataset and checkpoint artifacts are intentionally not stored in git; configure them through `DATASETS` and `CKPTS`.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `configs/` | Experiment configs for RF Transformer, CycleSwitch+AR, and WaveNet runs. |
| `models/` | Downstream separation models, including `QuantOutputTransformer` and `WaveNet`. |
| `quant/` | Codec/tokenizer training, validation, inference, FSQ quantization, and CycleSwitch codec modules. |
| `scripts/` | Dataset generation, evaluation export, probing, and experiment helper scripts. |
| `rfcutils1/`, `rfcutils2/` | Digital communication signal utilities and BER helpers. |
| `compat/` | Checkpoint compatibility helpers, including tokenizer-path rewriting. |
| `patent/` | Patent disclosure drafts, figures, formula reports, and generated document artifacts. |
| `CODEC_TRAINING.md` | Detailed codec and downstream transformer training workflow. |

Ignored local artifacts include `datasets/`, `ckpts/`, `runs/`, `logs/`, `results/`, `outputs/`, and model-weight/data file patterns such as `*.pt`, `*.ckpt`, `*.npy`, and `*.zip`.

## Environment

The default conda environment is `rf_iclr`.

```bash
conda env create -f environment.yml
conda activate rf_iclr
```

Before running training or evaluation, verify Python, PyTorch, and GPU availability:

```bash
python --version
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
nvidia-smi
```

If using non-interactive commands, prefer:

```bash
conda run -n rf_iclr python --version
conda run -n rf_iclr python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Datasets and Checkpoints

Create separate directories for datasets and checkpoints, then export their paths:

```bash
export DATASETS=/path/to/datasets
export CKPTS=/path/to/ckpts
```

The original RF Transformer README expected dataset and checkpoint archives to be downloaded outside the repository and extracted into those directories. Keep the extracted artifacts outside git.

Example expected locations:

```text
$DATASETS/test/cs2
$DATASETS/test/cs3
$DATASETS/test/cs5g1
$DATASETS/test/emi
$CKPTS/cs2.ckpt
$CKPTS/cs3.ckpt
$CKPTS/cs5g1.ckpt
$CKPTS/emi.ckpt
```

Patent-oriented mixed BPSK/QPSK experiments use paths such as:

```text
$DATASETS/patent/bpsk_qpsk_50_50/separation_cs2_2560/test_bpsk_2560
$DATASETS/patent/bpsk_qpsk_50_50/separation_cs2_2560/test_qpsk_2560
$CKPTS/patent_cs2_qllm_2560_cycle_switchcodec_bs128_2gpu_fp16/model_best_val_loss.pt
$CKPTS/patent_cs2_wavenet_2560_bpsk_qpsk_bs64_fp16/model_last.pt
```

## Evaluation

The checkpoint config is embedded in each checkpoint. Some configs include a tokenizer path that may differ across machines. If needed, rewrite the tokenizer path before evaluation:

```bash
python -m compat.fix_ckpt_path path_to_src.ckpt path_to_dst.ckpt path_to_tokenizer.ckpt
```

Run the original four-interference evaluation:

```bash
python eval.py "$CKPTS/cs3.ckpt" "$DATASETS/test/cs3" --expansion multidiff --multidiff_step 640
python eval.py "$CKPTS/cs5g1.ckpt" "$DATASETS/test/cs5g1" --expansion multidiff --multidiff_step 640
python eval.py "$CKPTS/emi.ckpt" "$DATASETS/test/emi" --expansion multidiff --multidiff_step 640
python eval.py "$CKPTS/cs2.ckpt" "$DATASETS/test/cs2"
```

`eval.py` reports MSE and BER over the SINR points declared in each dataset's `meta.json`, then writes the evaluation record into the dataset directory.

## Training

### Downstream Transformer

Run a smoke test before a full training job:

```bash
python run_train.py --gpu 0 --config cs5g1_qllm_2560_new --testmode
```

Run a full downstream training job:

```bash
python run_train.py --gpu 0,1 --config cs5g1_qllm_2560_new
```

`run_train.py` sets `CUDA_VISIBLE_DEVICES` and launches:

```text
torchrun --standalone --nproc_per_node=<num_gpus> main_torchrun.py --trainer=transformer_decoder_torchrun --config=configs/<config>.py
```

The downstream transformer can use a trained codec checkpoint as a frozen tokenizer through the config's `tokenizer_path` and `tokenizer_config`.

### Codec / Tokenizer

Codec training uses Hydra configs under `quant/exp/`.

Minimal smoke test:

```bash
conda run -n rf_iclr python -m quant.train --config-name 40k_non_causal \
  dataset.root_dir="$DATASETS/qpsk/train" \
  training.test_run=True \
  training.device=cpu
```

GPU smoke test:

```bash
conda run -n rf_iclr python -m quant.train --config-name 40k_non_causal \
  dataset.root_dir="$DATASETS/qpsk/train" \
  training.test_run=True \
  training.device=cuda
```

Full codec training:

```bash
conda run -n rf_iclr python -m quant.train --config-name 40k_non_causal \
  dataset.root_dir="$DATASETS/qpsk/train" \
  training.device=cuda
```

Codec training is waveform reconstruction. Downstream transformer training is signal separation from a mixture to a target waveform or token target. See `CODEC_TRAINING.md` for implementation details and constraints.

## Patent-Oriented Experiments

The patent-oriented branch of the project includes:

- `quant/models/cycle_switchcodec.py`: CycleSwitch codec/tokenizer, cycle feature extraction, router, and residual FSQ expert bank.
- `models/transformer_quant.py`: `QuantOutputTransformer`, which uses the codec/tokenizer for downstream token prediction.
- `models/wavenet.py`: WaveNet baseline for waveform-supervised separation.
- `scripts/export_patent_downstream_results_csv.py`: same-source CycleSwitch+AR result export.
- `scripts/export_patent_wavenet_results_csv.py`: same-source WaveNet result export.
- `scripts/export_patent_zero_shot_results_csv.py`: cross-interference zero-shot result export.

Example zero-shot export from a `cs2` checkpoint to other interference datasets:

```bash
CUDA_VISIBLE_DEVICES=0 DATASETS="$DATASETS" CKPTS="$CKPTS" \
conda run -n rf_iclr python scripts/export_patent_zero_shot_results_csv.py \
  --model-kind cycle_switchcodec_ar \
  --train-interference cs2 \
  --test-interference cs3 cs5g1 emi \
  --checkpoint-name model_best_val_loss.pt \
  --batch-size 16 \
  --min-batch-size 1 \
  --device cuda \
  --output patent/output/03_result_tables/zero_shot_cycle_switchcodec_ar_cs2_to_all_raw.csv
```

Generated patent documents, diagrams, formula reports, and LaTeX source are under `patent/output/`. The preferred formula-quality DOCX is:

```text
patent/output/最终润色版_OMML公式修复版.docx
```

The standalone LaTeX source is:

```text
patent/output/最终润色版_latex.tex
```

## Public Repository Notes

This repository is prepared for a public GitHub upload with `.gitignore` rules that exclude large or local-only artifacts. Before pushing new changes, check that protected directories and binaries are not staged:

```bash
git status --short --ignored
git diff --cached --name-only | rg '^(datasets|data|ckpts|checkpoints|runs|logs|results|outputs|flash-attention)/|^paper/.*\.pdf$|^CODEX_HANDOFF' || true
```

Do not commit raw datasets, checkpoints, generated training logs, or private handoff notes.

## License

See `LICENSE`.
