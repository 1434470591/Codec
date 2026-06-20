# Skill Namespace Plan

## Purpose

This document defines a display and reference naming scheme for skills available to this project. It is a documentation-layer convention only. It does not rename physical skill directories, does not create `.agents/skills/ARIS/`, and does not edit `.aris/installed-skills-codex.txt`.

The goal is to avoid ambiguity when multiple skill collections expose similar names, such as `paper-write`, `paper-writing`, `mermaid-diagram`, `figure-spec`, and patent-related workflows.

## Naming Rules

- Keep physical installs unchanged.
- Use `Namespace/skill-name` when writing task plans, handoffs, or prompts.
- Use the namespace to show ownership or intended use, not to imply an actual filesystem path.
- For ARIS skills, `.agents/skills/<name>` is displayed as `ARIS/<name>`.
- For local Codex skills, `~/.codex/skills/<name>` is displayed under a functional namespace such as `Diagram/`, `Patent/`, `Paper/`, `Doc/`, or `Report/`.
- For system skills, use `System/<name>`.
- For plugin skills, keep the plugin namespace, for example `GitHub/gh-fix-ci`.

## ARIS Skills

ARIS project-local skills are installed as symlinks under `.agents/skills/` and managed by `.aris/installed-skills-codex.txt`. Do not rename these symlinks manually; use ARIS reconcile or uninstall commands instead.

Display rule:

```text
.agents/skills/mermaid-diagram -> ARIS/mermaid-diagram
.agents/skills/figure-spec     -> ARIS/figure-spec
.agents/skills/paper-writing   -> ARIS/paper-writing
```

Recommended ARIS references for this project:

| Display name | Physical path | Recommended use |
|---|---|---|
| `ARIS/mermaid-diagram` | `.agents/skills/mermaid-diagram` | Generate Mermaid architecture or flow diagrams. |
| `ARIS/figure-spec` | `.agents/skills/figure-spec` | Draft figure requirements and figure captions. |
| `ARIS/figure-description` | `.agents/skills/figure-description` | Explain or describe expected figure content. |
| `ARIS/paper-writing` | `.agents/skills/paper-writing` | ARIS research-paper writing pipeline. |
| `ARIS/paper-figure` | `.agents/skills/paper-figure` | Paper-oriented figure workflow. |
| `ARIS/patent-pipeline` | `.agents/skills/patent-pipeline` | ARIS patent workflow pipeline. |
| `ARIS/patent-review` | `.agents/skills/patent-review` | ARIS patent review workflow. |
| `ARIS/research-lit` | `.agents/skills/research-lit` | Literature research workflow. |
| `ARIS/experiment-plan` | `.agents/skills/experiment-plan` | Experiment plan drafting. |
| `ARIS/training-check` | `.agents/skills/training-check` | Training run and result checks. |
| `ARIS/analyze-results` | `.agents/skills/analyze-results` | Analyze experiment outputs. |
| `ARIS/result-to-claim` | `.agents/skills/result-to-claim` | Convert results into claims cautiously. |

For a full list, use:

```bash
find .agents/skills -maxdepth 1 -mindepth 1 -printf '%f\n' | sort
```

## Local Codex Skills

Local Codex skills are installed under `~/.codex/skills/`. The following display namespaces are recommended for this project.

### Diagram

| Display name | Physical skill | Recommended use |
|---|---|---|
| `Diagram/drawio-diagram` | `~/.codex/skills/drawio-diagram` | Generate editable Draw.io XML diagrams. |
| `Diagram/codegen-diagram` | `~/.codex/skills/codegen-diagram` | Generate code-grounded architecture/data diagrams. |
| `Diagram/excalidraw-diagram` | `~/.codex/skills/excalidraw-diagram` | Generate Excalidraw sketch-style diagrams. |
| `Diagram/pptgen-drawio` | `~/.codex/skills/pptgen-drawio` | Generate Draw.io-based PPT material. |

### Patent

| Display name | Physical skill | Recommended use |
|---|---|---|
| `Patent/patent-write` | `~/.codex/skills/patent-write` | Chinese patent disclosure drafting and polishing. |
| `Patent/patent-disclosure-skill` | `~/.codex/skills/patent-disclosure-skill` | Patent mining and disclosure generation workflow. |

### Paper

| Display name | Physical skill | Recommended use |
|---|---|---|
| `Paper/paper-write` | `~/.codex/skills/paper-write` | Local thesis/paper writing and polishing support. |

### Documentation And Reports

| Display name | Physical skill | Recommended use |
|---|---|---|
| `Doc/codegen-doc` | `~/.codex/skills/codegen-doc` | Code-based project documentation. |
| `Report/md-report-summary` | `~/.codex/skills/md-report-summary` | Markdown report and summary writing. |
| `Workflow/dev-workflow` | `~/.codex/skills/dev-workflow` | Development process planning and review. |
| `Frontend/frontend-design` | `~/.codex/skills/frontend-design` | Frontend UI implementation and polish. |
| `Media/wechat-article-writer` | `~/.codex/skills/wechat-article-writer` | Public article and media writing. |

## System And Plugin Skills

System skills are preinstalled and should be referenced as `System/<name>` when needed:

| Display name | Recommended use |
|---|---|
| `System/skill-installer` | Install skills from curated sources or GitHub repos. |
| `System/openai-docs` | Query official OpenAI/Codex documentation. |
| `System/skill-creator` | Create or update Codex skills. |
| `System/plugin-creator` | Create Codex plugins. |

GitHub plugin skills keep the plugin namespace:

| Display name | Recommended use |
|---|---|
| `GitHub/github` | General GitHub repository, PR, and issue orientation. |
| `GitHub/gh-fix-ci` | Debug failing GitHub Actions checks. |
| `GitHub/gh-address-comments` | Address PR review comments. |
| `GitHub/yeet` | Commit, push, and open draft PR workflows. |

## Ambiguous Or Conflicting Names

Use the following preferred references to avoid confusion:

| Task | Preferred reference | Avoid confusing with |
|---|---|---|
| Generate Mermaid code for `./quant/` | `ARIS/mermaid-diagram` | `Diagram/drawio-diagram` |
| Generate editable Draw.io file | `Diagram/drawio-diagram` | `ARIS/mermaid-diagram` |
| Specify a paper figure before drawing | `ARIS/figure-spec` | `Diagram/codegen-diagram` |
| Polish patent正文 | `Patent/patent-write` | `ARIS/patent-pipeline` |
| Run ARIS patent workflow | `ARIS/patent-pipeline` | `Patent/patent-write` |
| Local thesis/paper writing | `Paper/paper-write` | `ARIS/paper-writing` |
| ARIS research paper pipeline | `ARIS/paper-writing` | `Paper/paper-write` |
| Code-grounded docs | `Doc/codegen-doc` | `ARIS/paper-writing` |

## Example For `./quant/` Structure Diagram

For a Mermaid draft:

```text
Use ARIS/mermaid-diagram. Read ./quant/ only. Generate a module structure diagram for quant/models, quant/train.py, and quant/inference.py. Emphasize CycleSwitchAutoencoder, CycleSwitchQuantizer, CycleFeatureExtractor, CycleRouter, FSQ, ResidualFSQExpertBank, encode/decode, training, and inference flows.
```

For a Draw.io artifact:

```text
Use Diagram/drawio-diagram. Convert the ./quant/ module structure into an editable Draw.io architecture diagram. Output a .drawio file under patent/output/02_model_figures/.
```

## Maintenance

- Do not manually rename `.agents/skills/*`.
- Reconcile ARIS updates with:

```bash
bash /root/.cache/aris/Auto-claude-code-research-in-sleep/tools/install_aris_codex.sh \
  /workspace/rf_iclr \
  --aris-repo /root/.cache/aris/Auto-claude-code-research-in-sleep \
  --reconcile \
  --no-doc
```

- New Codex sessions may need a restart before project-local ARIS skills are recognized.
