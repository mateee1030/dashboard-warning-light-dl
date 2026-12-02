"""Beadásra kész, ábrákkal és táblázatokkal formázott Word (.docx) dokumentáció generáló.

A `docs/projekt_dokumentacio.md` alapján elkészíti a `docs/projekt_dokumentacio.docx`
fájlt címlappal, stílusozott címsorokkal, táblázatokkal és beágyazott grafikonokkal.
"""

import re
from pathlib import Path
from typing import List

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from src.config import PROJECT_ROOT

NAVY = RGBColor(0x1B, 0x36, 0x5D)
SLATE = RGBColor(0x47, 0x55, 0x69)
DARK = RGBColor(0x1E, 0x29, 0x3B)


def _set_cell_shading(cell, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tc_pr.append(shd)


def _add_formatted_runs(p, text: str) -> None:
    """Egyszerű inline Markdown (**félkövér**, *dőlt*, `kód`) formázás bekezdésen belül."""
    tokens = re.split(r"(\*\*.*?\*\*|`[^`]+`|\*[^*]+\*)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            r.bold = True
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(9.5)
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1])
            r.italic = True
        else:
            p.add_run(tok)


def _add_table(doc: Document, rows_md: List[str]) -> None:
    parsed = []
    for r in rows_md:
        cells = [c.strip() for c in r.strip().strip("|").split("|")]
        # Elválasztó sor (---) átugrása
        if all(re.fullmatch(r":?-+:?", c) for c in cells):
            continue
        parsed.append(cells)

    if not parsed:
        return

    n_cols = len(parsed[0])
    table = doc.add_table(rows=len(parsed), cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    for r_idx, row_vals in enumerate(parsed):
        row = table.rows[r_idx]
        for c_idx in range(n_cols):
            val = row_vals[c_idx] if c_idx < len(row_vals) else ""
            cell = row.cells[c_idx]
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            _add_formatted_runs(p, val)
            for run in p.runs:
                run.font.size = Pt(8.5)
                if r_idx == 0:
                    run.bold = True
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            if r_idx == 0:
                _set_cell_shading(cell, "1B365D")
            elif r_idx % 2 == 0:
                _set_cell_shading(cell, "F1F5F9")

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def build_docx_from_markdown() -> Path:
    md_path = PROJECT_ROOT / "docs" / "projekt_dokumentacio.md"
    out_path = PROJECT_ROOT / "docs" / "projekt_dokumentacio.docx"

    doc = Document()

    # Alapértelmezett stílusok
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = DARK

    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.85)
        section.right_margin = Inches(0.85)

    # --- Címlap ---
    for _ in range(3):
        doc.add_paragraph()

    p_kicker = doc.add_paragraph()
    p_kicker.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rk = p_kicker.add_run("MÉLYTANULÁS – FÉLÉVES PROJEKTDOKUMENTÁCIÓ")
    rk.bold = True
    rk.font.size = Pt(12)
    rk.font.color.rgb = SLATE

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(12)
    p_title.paragraph_format.space_after = Pt(12)
    rt = p_title.add_run("Műszerfalon felvillanó jelzések azonosítása\nmélytanulási módszerekkel")
    rt.bold = True
    rt.font.size = Pt(24)
    rt.font.color.rgb = NAVY

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rs = p_sub.add_run(
        "14 szabványos (ISO 2575) visszajelző jelzés többdomaines képosztályozása,\n"
        "Transfer Learning, Grad-CAM magyarázhatóság és PyCharm asztali GUI"
    )
    rs.font.size = Pt(12)
    rs.font.color.rgb = SLATE

    doc.add_paragraph()
    cover_img = PROJECT_ROOT / "reports" / "figures" / "08_model_comparison_test.png"
    if cover_img.exists():
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.add_run().add_picture(str(cover_img), width=Inches(6.0))

    doc.add_paragraph()
    meta_tbl = doc.add_table(rows=5, cols=2)
    meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    meta_tbl.style = "Table Grid"
    meta_rows = [
        ("Téma", "Műszerfalon felvillanó jelzések azonosítása (ISO 2575, 14 osztály)"),
        ("Adathalmaz", "5 098 nyers -> 4 789 tiszta kép (8 vizuális domain, 8 OEM stílus, 35 session)"),
        ("Legjobb modell", "ResNet18 Fine-Tuned (Test Acc: 100,00%, Macro-F1: 100,00%, 0,46 ms/kép)"),
        ("Mobil jelölt", "MobileNetV3-Small Fine-Tuned (Test Acc: 99,91%, méret: 5,96 MB)"),
        ("Hardver & Keretrendszer", "Python 3.11, PyTorch 2.4 + DirectML (AMD Radeon RX 7800 XT 16 GB)"),
    ]
    for idx, (k, v) in enumerate(meta_rows):
        c0, c1 = meta_tbl.rows[idx].cells
        c0.text = k
        c1.text = v
        _set_cell_shading(c0, "E2E8F0")
        c0.paragraphs[0].runs[0].bold = True
        c0.paragraphs[0].runs[0].font.size = Pt(9.5)
        c1.paragraphs[0].runs[0].font.size = Pt(9.5)

    doc.add_page_break()

    # --- Markdown tartalom feldolgozása ---
    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    # Fő címet (1. sor) átugorjuk, mert a címlapon már szerepel
    if lines and lines[0].startswith("# "):
        i = 1

    while i < len(lines):
        line = lines[i].rstrip()

        if not line or line.strip() == "---":
            i += 1
            continue

        # Markdown táblázat blokk
        if line.strip().startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            _add_table(doc, tbl_lines)
            continue

        # Kép: ![caption](../reports/figures/xxx.png)
        img_match = re.match(r"^!\[(.*?)\]\((.*?)\)$", line.strip())
        if img_match:
            caption, rel_img = img_match.group(1), img_match.group(2)
            img_path = (md_path.parent / rel_img).resolve()
            if img_path.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(6)
                p_img.paragraph_format.space_after = Pt(2)
                # Nagyon magas képet (pl. 03_dataset_samples.png) kisebb szélességgel illesztünk
                width_in = 3.8 if "03_dataset_samples" in img_path.name else 5.8
                p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_cap.paragraph_format.space_after = Pt(8)
                rc = p_cap.add_run(f"Ábra: {caption}")
                rc.italic = True
                rc.font.size = Pt(9)
                rc.font.color.rgb = SLATE
            i += 1
            continue

        # Címsorok
        if line.startswith("## "):
            h = doc.add_heading(line[3:].strip(), level=1)
            for r in h.runs:
                r.font.color.rgb = NAVY
            i += 1
            continue
        if line.startswith("### "):
            h = doc.add_heading(line[4:].strip(), level=2)
            for r in h.runs:
                r.font.color.rgb = NAVY
            i += 1
            continue

        # Felsorolás (- vagy 1. )
        bullet_m = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        num_m = re.match(r"^(\s*)\d+\.\s+(.*)$", line)
        if bullet_m:
            indent_level = len(bullet_m.group(1)) // 2
            p = doc.add_paragraph(style="List Bullet")
            if indent_level > 0:
                p.paragraph_format.left_indent = Inches(0.45)
            p.paragraph_format.space_after = Pt(2.5)
            _add_formatted_runs(p, bullet_m.group(2).strip())
            i += 1
            continue
        if num_m:
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.space_after = Pt(2.5)
            _add_formatted_runs(p, num_m.group(2).strip())
            i += 1
            continue

        # Normál bekezdés
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(5)
        _add_formatted_runs(p, line.strip())
        i += 1

    doc.save(out_path)
    print(f"[DOCX] Elkészült: {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB)")
    return out_path


if __name__ == "__main__":
    build_docx_from_markdown()
