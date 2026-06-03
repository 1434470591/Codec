#!/usr/bin/env python
"""Generate a single LaTeX source file from the final patent Markdown.

No PDF compilation is attempted. No .bib or .cls files are generated.
"""

from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MD_PATH = ROOT / "最终润色版.md"
TEX_PATH = ROOT / "最终润色版_latex.tex"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def escape_text(text: str) -> str:
    placeholders: dict[str, str] = {}

    def protect_inline_math(match: re.Match[str]) -> str:
        key = f"@@MATH{len(placeholders)}@@"
        placeholders[key] = match.group(0)
        return key

    text = re.sub(r"\$[^$\n]+\$", protect_inline_math, text)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    escaped = "".join(replacements.get(ch, ch) for ch in text)
    for key, value in placeholders.items():
        escaped = escaped.replace(key, value)
    return escaped


def convert_heading(line: str) -> str:
    level = len(line) - len(line.lstrip("#"))
    title = escape_text(line[level:].strip())
    if level == 1:
        return rf"\section*{{{title}}}"
    if level == 2:
        return rf"\section{{{title}}}"
    if level == 3:
        return rf"\subsection{{{title}}}"
    return rf"\subsubsection{{{title}}}"


def parse_table(lines: list[str]) -> str:
    header = [cell.strip() for cell in lines[0].strip().strip("|").split("|")]
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines[2:]]
    col_count = len(header)
    col_spec = "p{0.18\\textwidth}" + " ".join(["p{0.18\\textwidth}" for _ in range(col_count - 1)])
    out = [
        r"\begin{center}",
        r"\small",
        rf"\begin{{longtable}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(escape_text(cell) for cell in header) + r" \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        " & ".join(escape_text(cell) for cell in header) + r" \\",
        r"\midrule",
        r"\endhead",
    ]
    for row in rows:
        padded = row + [""] * (col_count - len(row))
        out.append(" & ".join(escape_text(cell) for cell in padded[:col_count]) + r" \\")
    out.extend([r"\bottomrule", r"\end{longtable}", r"\normalsize", r"\end{center}"])
    return "\n".join(out)


def convert_markdown(md_text: str) -> tuple[str, list[int]]:
    lines = md_text.splitlines()
    out: list[str] = []
    formula_numbers: list[int] = []
    paragraph: list[str] = []
    idx = 0

    def flush_paragraph() -> None:
        if paragraph:
            out.append(escape_text(" ".join(part.strip() for part in paragraph if part.strip())))
            out.append("")
            paragraph.clear()

    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            idx += 1
            continue

        if stripped.startswith("#"):
            flush_paragraph()
            out.append(convert_heading(stripped))
            out.append("")
            idx += 1
            continue

        image_match = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if image_match:
            flush_paragraph()
            caption, image_path = image_match.groups()
            out.extend(
                [
                    r"\begin{figure}[htbp]",
                    r"\centering",
                    rf"\includegraphics[width=0.95\textwidth]{{\detokenize{{{image_path}}}}}",
                    rf"\caption*{{{escape_text(caption)}}}",
                    r"\end{figure}",
                    "",
                ]
            )
            idx += 1
            continue

        if stripped == "$$":
            flush_paragraph()
            formula_lines: list[str] = []
            idx += 1
            while idx < len(lines) and lines[idx].strip() != "$$":
                formula_lines.append(lines[idx])
                idx += 1
            require(idx < len(lines), "unterminated display formula")
            marker_idx = idx + 1
            while marker_idx < len(lines) and not lines[marker_idx].strip():
                marker_idx += 1
            require(marker_idx < len(lines), "formula missing number marker")
            marker = re.match(r"^（(\d+)）$", lines[marker_idx].strip())
            require(marker is not None, f"formula missing Chinese number marker near: {formula_lines[:1]}")
            number = int(marker.group(1))
            formula_numbers.append(number)
            body = "\n".join(formula_lines).strip()
            out.append(r"\begin{equation}")
            out.append(body)
            out.append(rf"\tag{{{number}}}")
            out.append(r"\end{equation}")
            out.append("")
            idx = marker_idx + 1
            continue

        if stripped.startswith("|") and idx + 1 < len(lines) and re.match(r"^\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?$", lines[idx + 1].strip()):
            flush_paragraph()
            table_lines = [lines[idx], lines[idx + 1]]
            idx += 2
            while idx < len(lines) and lines[idx].strip().startswith("|"):
                table_lines.append(lines[idx])
                idx += 1
            out.append(parse_table(table_lines))
            out.append("")
            continue

        if re.match(r"^表\s", stripped) or re.match(r"^图\d", stripped):
            flush_paragraph()
            out.append(rf"\paragraph*{{{escape_text(stripped)}}}")
            out.append("")
            idx += 1
            continue

        paragraph.append(stripped)
        idx += 1

    flush_paragraph()
    return "\n".join(out).strip() + "\n", formula_numbers


def build_tex(body: str) -> str:
    return rf"""\documentclass[12pt]{{ctexart}}
\usepackage[a4paper,margin=2.5cm]{{geometry}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{longtable,booktabs,array}}
\usepackage{{caption}}
\usepackage{{float}}
\usepackage{{hyperref}}
\hypersetup{{colorlinks=false,pdfborder={{0 0 0}}}}
\setlength{{\parindent}}{{2em}}
\setlength{{\parskip}}{{0.35em}}
\renewcommand{{\arraystretch}}{{1.15}}

\begin{{document}}

{body}
\end{{document}}
"""


def main() -> None:
    require(MD_PATH.exists(), f"missing Markdown source: {MD_PATH}")
    md_text = MD_PATH.read_text(encoding="utf-8")
    body, formula_numbers = convert_markdown(md_text)
    require(formula_numbers == list(range(1, 29)), f"formula tags are not contiguous 1..28: {formula_numbers}")
    tex = build_tex(body)
    require("$$" not in tex, "generated tex still contains Markdown display math markers")
    require("![ " not in tex and "![" not in tex, "generated tex still contains Markdown image syntax")
    require("|---" not in tex, "generated tex still contains Markdown table separators")
    TEX_PATH.write_text(tex, encoding="utf-8")
    print(f"Wrote {TEX_PATH}")
    print(f"Formula tags: {len(formula_numbers)}")


if __name__ == "__main__":
    main()
