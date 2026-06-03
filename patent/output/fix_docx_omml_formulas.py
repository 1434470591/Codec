#!/usr/bin/env python
"""Repair final patent DOCX formulas with Pandoc-generated OMML.

Input DOCX is preserved. The fixed DOCX uses a borderless 3-column equation
layout: empty left cell, centered OMML formula, right-aligned equation number.
"""

from __future__ import annotations

import copy
import re
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

from lxml import etree


ROOT = Path(__file__).resolve().parent
INPUT_DOCX = ROOT / "最终润色版.docx"
SOURCE_MD = ROOT / "最终润色版.md"
BACKUP_DOCX = ROOT / "backup_最终润色版_before_omml_formula_fix.docx"
OUTPUT_DOCX = ROOT / "最终润色版_OMML公式修复版.docx"
MANIFEST = ROOT / "equations_manifest.md"
REPORT = ROOT / "OMML公式修复报告.md"
PANDOC = Path("/usr/bin/pandoc")

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS = {"w": W_NS, "m": M_NS, "r": R_NS}

BANNED_LATEX_TOKENS = (
    "\\frac",
    "\\sum",
    "\\hat",
    "\\epsilon",
    "\\alpha",
    "\\beta",
    "\\delta",
    "$$",
    "\\[",
    "\\]",
    "\\(",
    "\\)",
)


@dataclass
class EquationRecord:
    number: int
    section: str
    original_word_text: str
    latex_source: str
    expected_word_text: str
    converted: bool
    needs_confirmation: bool


def w(name: str) -> str:
    return f"{{{W_NS}}}{name}"


def m(name: str) -> str:
    return f"{{{M_NS}}}{name}"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def read_doc_xml(docx_path: Path) -> tuple[bytes, etree._Element]:
    require(docx_path.exists(), f"missing input DOCX: {docx_path}")
    with zipfile.ZipFile(docx_path) as zf:
        xml = zf.read("word/document.xml")
    return xml, etree.fromstring(xml)


def extract_markdown_formulas() -> list[tuple[int, str, str]]:
    require(SOURCE_MD.exists(), f"missing Markdown source: {SOURCE_MD}")
    lines = SOURCE_MD.read_text(encoding="utf-8").splitlines()
    formulas: list[tuple[int, str, str]] = []
    section = ""
    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        if stripped.startswith("#"):
            section = stripped.lstrip("#").strip()
        if stripped == "$$":
            block: list[str] = []
            idx += 1
            while idx < len(lines) and lines[idx].strip() != "$$":
                block.append(lines[idx])
                idx += 1
            require(idx < len(lines), "unterminated formula block in Markdown")
            marker_idx = idx + 1
            while marker_idx < len(lines) and not lines[marker_idx].strip():
                marker_idx += 1
            require(marker_idx < len(lines), "formula block missing number marker")
            marker = re.match(r"^（(\d+)）$", lines[marker_idx].strip())
            require(marker is not None, f"formula block missing expected marker after section {section}")
            formulas.append((int(marker.group(1)), section, "\n".join(block).strip()))
            idx = marker_idx
        idx += 1
    formulas.sort(key=lambda item: item[0])
    require([num for num, _, _ in formulas] == list(range(1, 29)), f"Markdown formulas are not 1..28: {[num for num, _, _ in formulas]}")
    return formulas


def find_formula_tables(root: etree._Element) -> list[etree._Element]:
    tables: list[etree._Element] = []
    for tbl in root.xpath(".//w:tbl", namespaces=NS):
        if tbl.xpath(".//m:oMath|.//m:oMathPara", namespaces=NS):
            tables.append(tbl)
    require(len(tables) == 28, f"expected 28 formula tables in input DOCX, got {len(tables)}")
    return tables


def table_text(tbl: etree._Element) -> str:
    return "".join(tbl.xpath(".//w:t/text()|.//m:t/text()", namespaces=NS)).strip()


def pandoc_formula_to_omath(latex: str, number: int) -> tuple[etree._Element, str]:
    require(PANDOC.exists(), f"Pandoc not found at {PANDOC}")
    with tempfile.TemporaryDirectory(prefix=f"omml_formula_{number}_") as tmp:
        tmpdir = Path(tmp)
        fragment = tmpdir / "formula.md"
        out_docx = tmpdir / "formula.docx"
        fragment.write_text(f"$$\n{latex}\n$$\n", encoding="utf-8")
        subprocess.run([str(PANDOC), str(fragment), "-o", str(out_docx)], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        with zipfile.ZipFile(out_docx) as zf:
            xml = zf.read("word/document.xml")
        root = etree.fromstring(xml)
        omaths = root.xpath(".//m:oMath", namespaces=NS)
        require(omaths, f"Pandoc did not produce OMML for formula {number}")
        omath = copy.deepcopy(omaths[0])
        expected = "".join(omath.xpath(".//m:t/text()", namespaces=NS)).strip()
        for token in BANNED_LATEX_TOKENS:
            require(token not in etree.tostring(omath, encoding="unicode"), f"raw LaTeX token {token} remains in formula {number} OMML")
        return omath, expected


def add_jc(paragraph: etree._Element, value: str) -> None:
    p_pr = etree.SubElement(paragraph, w("pPr"))
    jc = etree.SubElement(p_pr, w("jc"))
    jc.set(w("val"), value)


def make_text_paragraph(text: str, align: str = "left") -> etree._Element:
    p = etree.Element(w("p"))
    add_jc(p, align)
    r = etree.SubElement(p, w("r"))
    r_pr = etree.SubElement(r, w("rPr"))
    r_fonts = etree.SubElement(r_pr, w("rFonts"))
    r_fonts.set(w("ascii"), "Times New Roman")
    r_fonts.set(w("hAnsi"), "Times New Roman")
    r_fonts.set(w("eastAsia"), "宋体")
    sz = etree.SubElement(r_pr, w("sz"))
    sz.set(w("val"), "24")
    t = etree.SubElement(r, w("t"))
    t.text = text
    return p


def make_formula_paragraph(omath: etree._Element) -> etree._Element:
    p = etree.Element(w("p"))
    add_jc(p, "center")
    p.append(copy.deepcopy(omath))
    return p


def make_cell(width_twips: int, paragraph: etree._Element) -> etree._Element:
    tc = etree.Element(w("tc"))
    tc_pr = etree.SubElement(tc, w("tcPr"))
    tc_w = etree.SubElement(tc_pr, w("tcW"))
    tc_w.set(w("w"), str(width_twips))
    tc_w.set(w("type"), "dxa")
    v_align = etree.SubElement(tc_pr, w("vAlign"))
    v_align.set(w("val"), "center")
    tc.append(paragraph)
    return tc


def make_formula_table(omath: etree._Element, number: int) -> etree._Element:
    total = 9360
    left = int(total * 0.15)
    middle = int(total * 0.70)
    right = total - left - middle

    tbl = etree.Element(w("tbl"), nsmap={"w": W_NS, "m": M_NS})
    tbl_pr = etree.SubElement(tbl, w("tblPr"))
    tbl_w = etree.SubElement(tbl_pr, w("tblW"))
    tbl_w.set(w("w"), "5000")
    tbl_w.set(w("type"), "pct")
    tbl_layout = etree.SubElement(tbl_pr, w("tblLayout"))
    tbl_layout.set(w("type"), "fixed")
    borders = etree.SubElement(tbl_pr, w("tblBorders"))
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        border = etree.SubElement(borders, w(side))
        border.set(w("val"), "nil")

    grid = etree.SubElement(tbl, w("tblGrid"))
    for width in (left, middle, right):
        col = etree.SubElement(grid, w("gridCol"))
        col.set(w("w"), str(width))

    tr = etree.SubElement(tbl, w("tr"))
    tr.append(make_cell(left, make_text_paragraph("", "left")))
    tr.append(make_cell(middle, make_formula_paragraph(omath)))
    tr.append(make_cell(right, make_text_paragraph(f"({number})", "right")))
    return tbl


def replace_formula_tables(root: etree._Element, tables: list[etree._Element], omaths: dict[int, etree._Element]) -> None:
    for number, old_tbl in enumerate(tables, start=1):
        new_tbl = make_formula_table(omaths[number], number)
        parent = old_tbl.getparent()
        require(parent is not None, f"formula table {number} has no parent")
        parent.replace(old_tbl, new_tbl)


def write_docx_with_replaced_xml(input_docx: Path, output_docx: Path, document_xml: bytes) -> None:
    if output_docx.exists():
        output_docx.unlink()
    with zipfile.ZipFile(input_docx, "r") as zin, zipfile.ZipFile(output_docx, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/document.xml":
                data = document_xml
            zout.writestr(item, data)


def image_relationship_count(docx_path: Path) -> tuple[int, int]:
    with zipfile.ZipFile(docx_path) as zf:
        rels = zf.read("word/_rels/document.xml.rels").decode("utf-8") if "word/_rels/document.xml.rels" in zf.namelist() else ""
        image_rels = rels.count("image")
        media_files = len([name for name in zf.namelist() if name.startswith("word/media/")])
    return image_rels, media_files


def validate_output(records: list[EquationRecord]) -> dict[str, object]:
    require(zipfile.is_zipfile(OUTPUT_DOCX), f"output is not a valid DOCX zip: {OUTPUT_DOCX}")
    before_images = image_relationship_count(INPUT_DOCX)
    after_images = image_relationship_count(OUTPUT_DOCX)
    require(before_images == after_images, f"image relationship/media count changed: before={before_images}, after={after_images}")
    with zipfile.ZipFile(OUTPUT_DOCX) as zf:
        xml = zf.read("word/document.xml")
    xml_text = xml.decode("utf-8")
    root = etree.fromstring(xml)
    omaths = root.xpath(".//m:oMath", namespaces=NS)
    require(len(omaths) == 28, f"expected 28 OMML formulas, got {len(omaths)}")
    for token in BANNED_LATEX_TOKENS:
        require(token not in xml_text, f"raw LaTeX token remains in output XML: {token}")
    for number, omath in enumerate(omaths, start=1):
        formula_text = "".join(omath.xpath(".//m:t/text()", namespaces=NS))
        require(f"({number})" not in formula_text, f"equation number ({number}) is inside OMML")
        require(f"（{number}）" not in formula_text, f"equation number （{number}） is inside OMML")
    for number in range(1, 29):
        paragraphs = root.xpath(f".//w:p[.//w:t[text()='({number})']]", namespaces=NS)
        require(len(paragraphs) == 1, f"expected one right-side equation number ({number}), got {len(paragraphs)}")
        require(paragraphs[0].xpath("./w:pPr/w:jc[@w:val='right']", namespaces=NS), f"equation number ({number}) is not right-aligned")
    require(all(record.converted and not record.needs_confirmation for record in records), "manifest contains unresolved formulas")
    return {
        "omml_count": len(omaths),
        "has_omml": bool(omaths),
        "raw_latex_remains": any(token in xml_text for token in BANNED_LATEX_TOKENS),
        "right_aligned_numbers": 28,
        "image_counts": after_images,
    }


def markdown_table_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")


def write_manifest(records: list[EquationRecord]) -> None:
    lines = [
        "# 公式清单",
        "",
        "| 公式编号 | 所在章节 | 当前 Word 中的原始内容 | 恢复后的 LaTeX 源 | 预期 Word 公式内容 | 是否已转换为 OMML | 是否需要人工确认 |",
        "|---:|---|---|---|---|---|---|",
    ]
    for record in records:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(record.number),
                    markdown_table_escape(record.section),
                    markdown_table_escape(record.original_word_text),
                    markdown_table_escape(record.latex_source),
                    markdown_table_escape(record.expected_word_text),
                    "是" if record.converted else "否",
                    "是" if record.needs_confirmation else "否",
                ]
            )
            + " |"
        )
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(records: list[EquationRecord], validation: dict[str, object], unresolved: list[int] | None = None) -> None:
    unresolved = unresolved or []
    lines = [
        "# OMML 公式修复报告",
        "",
        f"- 输入文件：`{INPUT_DOCX}`",
        f"- 输出文件：`{OUTPUT_DOCX}`",
        f"- 备份文件：`{BACKUP_DOCX}`",
        f"- 检测到的公式数量：{len(records)}",
        f"- 成功转换为 OMML 的公式数量：{sum(1 for record in records if record.converted)}",
        f"- 仍然需要人工确认的公式：{', '.join(f'式（n）' for n in unresolved) if unresolved else '无'}",
        f"- 是否检测到 `<m:oMath>` 或 `<m:oMathPara>`：{'是' if validation.get('has_omml') else '否'}",
        f"- 是否仍残留 LaTeX 命令：{'是' if validation.get('raw_latex_remains') else '否'}",
        f"- 公式编号是否已靠右对齐：{'是' if validation.get('right_aligned_numbers') == 28 else '否'}",
        "- 使用的转换工具：Pandoc 公式片段转 DOCX 后提取 OMML；lxml 替换 `word/document.xml` 中的公式表格。",
        f"- 新增公式截图或图片：否；输入/输出图片关系和媒体文件计数一致，计数为 {validation.get('image_counts')}",
        "- 未解决问题：无",
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    require(INPUT_DOCX.exists(), f"missing input DOCX: {INPUT_DOCX}")
    require(SOURCE_MD.exists(), f"missing formula source Markdown: {SOURCE_MD}")
    if not BACKUP_DOCX.exists():
        shutil.copy2(INPUT_DOCX, BACKUP_DOCX)

    _, input_root = read_doc_xml(INPUT_DOCX)
    formula_tables = find_formula_tables(input_root)
    markdown_formulas = extract_markdown_formulas()
    require(len(markdown_formulas) == len(formula_tables), "Markdown formula count does not match input DOCX formula table count")

    omaths: dict[int, etree._Element] = {}
    records: list[EquationRecord] = []
    unresolved: list[int] = []
    for (number, section, latex_source), old_tbl in zip(markdown_formulas, formula_tables):
        original = table_text(old_tbl)
        try:
            omath, expected = pandoc_formula_to_omath(latex_source, number)
            omaths[number] = omath
            records.append(EquationRecord(number, section, original, latex_source, expected, True, False))
        except Exception:
            unresolved.append(number)
            records.append(
                EquationRecord(
                    number,
                    section,
                    original,
                    latex_source,
                    f"[ASK USER: 请确认式（{number}）的原始公式]",
                    False,
                    True,
                )
            )

    write_manifest(records)
    if unresolved:
        write_report(records, {"has_omml": False, "raw_latex_remains": True, "right_aligned_numbers": 0, "image_counts": image_relationship_count(INPUT_DOCX)}, unresolved)
        raise RuntimeError(f"formula conversion failed for: {unresolved}")

    replace_formula_tables(input_root, formula_tables, omaths)
    output_xml = etree.tostring(input_root, xml_declaration=True, encoding="UTF-8", standalone="yes")
    write_docx_with_replaced_xml(INPUT_DOCX, OUTPUT_DOCX, output_xml)
    validation = validate_output(records)
    write_report(records, validation)
    print(f"Wrote {OUTPUT_DOCX}")
    print(f"Wrote {MANIFEST}")
    print(f"Wrote {REPORT}")
    print(f"OMML formulas: {validation['omml_count']}")


if __name__ == "__main__":
    main()
