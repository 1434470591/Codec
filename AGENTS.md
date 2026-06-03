# AGENTS.md

This file defines the operating rules for AI/code agents working in this repository.

## Project Overview

This is a PyTorch-based research project for digital communication signal codec, signal reconstruction, representation learning, and downstream signal separation.

The project focuses on:

- neural codec / quantization for digital communication signals;
- reconstruction from compressed, latent, or discrete representations;
- complex-valued IQ/baseband signal modeling;
- downstream signal separation using learned codec representations.

`paper/Lifar 等 - 2026 - The radio-frequency transformer for signal separation.pdf` is the current project's paper.

## Environment

- The default conda environment for this project is `rf_iclr`.
- Prefer activating `rf_iclr` before running Python, training, evaluation, or verification commands.

## Project Structure

Use the current repository root as the project root.

Common directories:

- `configs/`: experiment configurations.
- `models/`: neural network architectures.
- `quant/`: codec, quantization, training, validation, and inference code.
- `datasets/` or `data/`: dataset code or local data area. Do not modify raw data.
- `scripts/`: helper scripts for data preparation and experiments.
- `utils/`: shared utilities.
- `rfcutils2/`: communication-signal utilities.
- `ckpts/`, `checkpoints/`, `logs/`, `runs/`, `results/`: protected experiment artifacts.
- `paper/` or submitted paper files: protected manuscript artifacts.
- `flash-attention/`: nested dependency. Do not modify unless explicitly requested.

Important entry points may include:

- `run_train.py`
- `main_torchrun.py`
- `train_transformer_decoder_torchrun.py`
- `eval.py`
- `quant/train.py`

Infer the actual structure from the repository before editing.

## Response Style

After project work, report:

- inspected files;
- changes made;
- tests run;
- results;
- remaining risks.

Keep responses concise and concrete. Use project-specific file paths and commands.

## Long-Context Workflow

To avoid context-window degradation:

- `AGENTS.md` stores only long-term project rules.
- `CODEX_HANDOFF.md` stores only current progress and next-step context.
- Do not duplicate handoff content inside `AGENTS.md`.

After each completed section edit or major decision:

1. update `CODEX_HANDOFF.md`;
2. keep only current progress, risks, and next actions;
3. remove outdated details;
4. keep the handoff concise.

When starting a new thread:

1. read `AGENTS.md` once;
2. read `CODEX_HANDOFF.md` once;
3. inspect only the current target section/files;
4. do not rescan the whole repository unless necessary.

Prefer multiple short task-oriented threads over one extremely long thread.
Archive old threads instead of continuing them indefinitely.
