"""
docs/build_final_report.py
==========================
Builds `docs/FINAL_PROJECT_REPORT.docx` (pure-Python OOXML) and
`docs/FINAL_PROJECT_REPORT.pdf` (HTML -> headless Edge print-to-pdf)
from `docs/FINAL_PROJECT_REPORT.md` and `docs/figures/`.
"""

from __future__ import annotations

import base64
import html
import re
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from PIL import Image

DOCS_DIR = Path(__file__).resolve().parent
MD_PATH = DOCS_DIR / "FINAL_PROJECT_REPORT.md"
DOCX_PATH = DOCS_DIR / "FINAL_PROJECT_REPORT.docx"
PDF_PATH = DOCS_DIR / "FINAL_PROJECT_REPORT.pdf"
HTML_TMP = DOCS_DIR / "_report_tmp.html"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"


def _xe(text: str) -> str:
    return html.escape(text, quote=False)


def _inline_runs_xml(text: str, italic_all: bool = False, bold_all: bool = False) -> str:
    tokens = re.split(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)", text)
    out = []
    for tok in tokens:
        if not tok:
            continue
        b = bold_all
        it = italic_all
        code = False
        val = tok
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            b = True
            val = tok[2:-2]
        elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            code = True
            val = tok[1:-1]
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            it = True
            val = tok[1:-1]
        # Clean markdown links [label](url) -> label
        val = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", val)
        rpr = []
        if b:
            rpr.append("<w:b/>")
        if it:
            rpr.append("<w:i/>")
        if code:
            rpr.append('<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/><w:sz w:val="19"/>')
        rpr_xml = f"<w:rPr>{''.join(rpr)}</w:rPr>" if rpr else ""
        out.append(f'<w:r>{rpr_xml}<w:t xml:space="preserve">{_xe(val)}</w:t></w:r>')
    return "".join(out) if out else '<w:r><w:t xml:space="preserve"></w:t></w:r>'


def _p_xml(
    text: str,
    style: str | None = None,
    italic_all: bool = False,
    bold_all: bool = False,
    center: bool = False,
    page_break_before: bool = False,
) -> str:
    ppr = []
    if style:
        ppr.append(f'<w:pStyle w:val="{style}"/>')
    if center:
        ppr.append('<w:jc w:val="center"/>')
    if page_break_before:
        ppr.append("<w:pageBreakBefore/>")
    ppr_xml = f"<w:pPr>{''.join(ppr)}</w:pPr>" if ppr else ""
    return f"<w:p>{ppr_xml}{_inline_runs_xml(text, italic_all=italic_all, bold_all=bold_all)}</w:p>"


def _table_xml(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    ncols = len(rows[0])
    col_w = int(9360 / max(1, ncols))
    tbl_pr = (
        "<w:tblPr>"
        '<w:tblW w:w="9360" w:type="dxa"/>'
        "<w:tblBorders>"
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="9CA3AF"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="9CA3AF"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D1D5DB"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
        "</w:tblPr>"
    )
    grid = "<w:tblGrid>" + "".join(f'<w:gridCol w:w="{col_w}"/>' for _ in range(ncols)) + "</w:tblGrid>"
    tr_xml = []
    for r_i, row in enumerate(rows):
        is_hdr = r_i == 0
        cells = []
        for c in row:
            shd = '<w:shd w:val="clear" w:color="auto" w:fill="1E3A5F"/>' if is_hdr else (
                '<w:shd w:val="clear" w:color="auto" w:fill="F9FAFB"/>' if r_i % 2 == 0 else ""
            )
            tc_pr = (
                f'<w:tcPr><w:tcW w:w="{col_w}" w:type="dxa"/>{shd}'
                '<w:tcMar><w:top w:w="60" w:type="dxa"/><w:bottom w:w="60" w:type="dxa"/>'
                '<w:left w:w="90" w:type="dxa"/><w:right w:w="90" w:type="dxa"/></w:tcMar></w:tcPr>'
            )
            if is_hdr:
                runs = f'<w:r><w:rPr><w:b/><w:color w:val="FFFFFF"/><w:sz w:val="18"/></w:rPr><w:t xml:space="preserve">{_xe(re.sub(r"[`*]", "", c))}</w:t></w:r>'
            else:
                runs = _inline_runs_xml(c)
            cells.append(f"<w:tc>{tc_pr}<w:p><w:pPr><w:spacing w:before=\"20\" w:after=\"20\"/></w:pPr>{runs}</w:p></w:tc>")
        tr_xml.append(f"<w:tr>{''.join(cells)}</w:tr>")
    return f"<w:tbl>{tbl_pr}{grid}{''.join(tr_xml)}</w:tbl>"


def _image_p_xml(rid: str, docpr_id: int, img_path: Path, max_width_in: float = 6.3) -> str:
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    cx = int(max_width_in * 914400)
    cy = int(cx * (h_px / max(1, w_px)))
    name = _xe(img_path.name)
    return (
        '<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="120" w:after="60"/></w:pPr>'
        "<w:r><w:drawing>"
        f'<wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:docPr id="{docpr_id}" name="{name}"/>'
        "<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect=\"1\"/></wp:cNvGraphicFramePr>"
        '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic><pic:nvPicPr>'
        f'<pic:cNvPr id="{docpr_id}" name="{name}"/><pic:cNvPicPr/>'
        "</pic:nvPicPr><pic:blipFill>"
        f'<a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch>'
        "</pic:blipFill><pic:spPr>"
        f'<a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        "</pic:spPr></pic:pic></a:graphicData></a:graphic>"
        "</wp:inline></w:drawing></w:r></w:p>"
    )


def build_docx(md_text: str) -> None:
    lines = md_text.splitlines()
    body_parts: list[str] = []
    media: list[tuple[str, Path]] = []
    docpr_id = 1
    first_h2_seen = False

    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s or s == "---":
            i += 1
            continue

        # Code block
        if s.startswith("```"):
            i += 1
            code_lines = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            for cl in code_lines:
                body_parts.append(_p_xml(cl, style="CodeBlock"))
            continue

        # Markdown table
        if s.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|---"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            parsed_rows = []
            for idx_r, tl in enumerate(tbl_lines):
                if idx_r == 1:
                    continue
                cells = [c.strip() for c in tl.strip("|").split("|")]
                parsed_rows.append(cells)
            body_parts.append(_table_xml(parsed_rows))
            continue

        # Image
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m_img:
            rel = m_img.group(2)
            img_path = DOCS_DIR / rel
            if img_path.exists():
                rid = f"rIdImg{len(media) + 1}"
                media.append((rid, img_path))
                body_parts.append(_image_p_xml(rid, docpr_id, img_path))
                docpr_id += 1
            i += 1
            continue

        # Headings
        if s.startswith("# "):
            body_parts.append(_p_xml(s[2:].strip(), style="Title", center=True))
            i += 1
            continue
        if s.startswith("## "):
            title = s[3:].strip()
            pb = first_h2_seen and title.startswith("Chapter ")
            first_h2_seen = True
            body_parts.append(_p_xml(title, style="Heading1", page_break_before=pb))
            i += 1
            continue
        if s.startswith("### "):
            body_parts.append(_p_xml(s[4:].strip(), style="Heading2"))
            i += 1
            continue

        # Bullet / numbered list
        if s.startswith("- "):
            body_parts.append(_p_xml("•  " + s[2:].strip(), style="Normal"))
            i += 1
            continue

        # Caption line immediately following figure
        if s.startswith("*Figure ") and s.endswith("*"):
            body_parts.append(_p_xml(s.strip("*"), style="Caption", italic_all=True, center=True))
            i += 1
            continue

        body_parts.append(_p_xml(s, style="Normal"))
        i += 1

    document_xml = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{W_NS}" xmlns:r="{R_NS}" xmlns:wp="{WP_NS}" xmlns:a="{A_NS}" xmlns:pic="{PIC_NS}">'
        f"<w:body>{''.join(body_parts)}"
        '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080"/></w:sectPr>'
        "</w:body></w:document>"
    )

    styles_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="{W_NS}">
  <w:docDefaults><w:rPrDefault><w:rPr>
    <w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/>
    <w:sz w:val="21"/><w:color w:val="1F2937"/>
  </w:rPr></w:rPrDefault></w:docDefaults>
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
    <w:pPr><w:spacing w:after="100" w:line="264" w:lineRule="auto"/></w:pPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Title">
    <w:name w:val="Title"/>
    <w:pPr><w:spacing w:before="240" w:after="160"/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="36"/><w:color w:val="1E3A5F"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
    <w:pPr><w:spacing w:before="240" w:after="100"/><w:keepNext/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="28"/><w:color w:val="1E3A5F"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/>
    <w:pPr><w:spacing w:before="180" w:after="80"/><w:keepNext/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="23"/><w:color w:val="2B5B84"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Caption">
    <w:name w:val="caption"/>
    <w:pPr><w:spacing w:before="40" w:after="140"/></w:pPr>
    <w:rPr><w:i/><w:sz w:val="18"/><w:color w:val="4B5563"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="CodeBlock">
    <w:name w:val="CodeBlock"/>
    <w:pPr><w:spacing w:before="20" w:after="20"/><w:shd w:val="clear" w:color="auto" w:fill="F3F4F6"/></w:pPr>
    <w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/><w:sz w:val="18"/></w:rPr>
  </w:style>
</w:styles>"""

    rels_xml = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>']
    rels_xml.append('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">')
    rels_xml.append('<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>')
    for rid, p in media:
        rels_xml.append(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{p.name}"/>'
        )
    rels_xml.append("</Relationships>")

    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Default Extension="png" ContentType="image/png"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        "</Types>"
    )

    with zipfile.ZipFile(DOCX_PATH, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", root_rels)
        z.writestr("word/document.xml", document_xml)
        z.writestr("word/styles.xml", styles_xml)
        z.writestr("word/_rels/document.xml.rels", "".join(rels_xml))
        for _, p in media:
            z.write(p, f"word/media/{p.name}")

    # Validate zip integrity & XML parseability
    with zipfile.ZipFile(DOCX_PATH, "r") as z:
        bad = z.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt zip member in DOCX: {bad}")
        ET.fromstring(z.read("word/document.xml"))


def _inline_html(text: str) -> str:
    esc = html.escape(text)
    esc = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", esc)
    esc = re.sub(r"`([^`]+)`", r"<code>\1</code>", esc)
    esc = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", esc)
    esc = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', esc)
    return esc


def build_pdf(md_text: str) -> None:
    lines = md_text.splitlines()
    html_parts: list[str] = []
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        if s == "---":
            html_parts.append("<hr/>")
            i += 1
            continue
        if s.startswith("```"):
            i += 1
            code = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(html.escape(lines[i]))
                i += 1
            i += 1
            html_parts.append(f"<pre><code>{chr(10).join(code)}</code></pre>")
            continue
        if s.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|---"):
            tbl = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl.append(lines[i].strip())
                i += 1
            html_parts.append("<table>")
            for idx_r, tl in enumerate(tbl):
                if idx_r == 1:
                    continue
                tag = "th" if idx_r == 0 else "td"
                cells = [c.strip() for c in tl.strip("|").split("|")]
                html_parts.append("<tr>" + "".join(f"<{tag}>{_inline_html(c)}</{tag}>" for c in cells) + "</tr>")
            html_parts.append("</table>")
            continue
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m_img:
            img_path = DOCS_DIR / m_img.group(2)
            if img_path.exists():
                b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
                html_parts.append(f'<div class="fig"><img src="data:image/png;base64,{b64}" alt="{html.escape(m_img.group(1))}"/></div>')
            i += 1
            continue
        if s.startswith("# "):
            html_parts.append(f"<h1>{_inline_html(s[2:])}</h1>")
        elif s.startswith("## "):
            cls = ' class="chapter"' if s[3:].startswith("Chapter ") else ""
            html_parts.append(f"<h2{cls}>{_inline_html(s[3:])}</h2>")
        elif s.startswith("### "):
            html_parts.append(f"<h3>{_inline_html(s[4:])}</h3>")
        elif s.startswith("- "):
            html_parts.append(f"<li>{_inline_html(s[2:])}</li>")
        elif s.startswith("*Figure ") and s.endswith("*"):
            html_parts.append(f'<p class="caption">{_inline_html(s.strip("*"))}</p>')
        else:
            html_parts.append(f"<p>{_inline_html(s)}</p>")
        i += 1

    html_doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/>
<style>
@page {{ size: letter; margin: 0.75in; }}
body {{ font-family: "Segoe UI", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1F2937; }}
h1 {{ color: #1E3A5F; font-size: 20pt; text-align: center; margin-top: 20pt; }}
h2 {{ color: #1E3A5F; font-size: 14pt; border-bottom: 1.5px solid #2B5B84; padding-bottom: 3pt; margin-top: 18pt; }}
h2.chapter {{ page-break-before: always; }}
h3 {{ color: #2B5B84; font-size: 11.5pt; margin-top: 12pt; }}
table {{ border-collapse: collapse; width: 100%; margin: 10pt 0; font-size: 9pt; page-break-inside: avoid; }}
th {{ background: #1E3A5F; color: #FFFFFF; padding: 5pt 6pt; text-align: left; }}
td {{ border-bottom: 1px solid #D1D5DB; padding: 4pt 6pt; }}
tr:nth-child(even) td {{ background: #F9FAFB; }}
code {{ font-family: Consolas, monospace; font-size: 9pt; background: #F3F4F6; padding: 1pt 3pt; }}
pre {{ background: #F3F4F6; padding: 8pt; border-radius: 4pt; font-size: 8.5pt; }}
.fig {{ text-align: center; margin: 10pt 0 4pt 0; page-break-inside: avoid; }}
.fig img {{ max-width: 98%; height: auto; }}
.caption {{ text-align: center; font-size: 9pt; color: #4B5563; font-style: italic; margin-top: 2pt; margin-bottom: 12pt; }}
li {{ margin-left: 16pt; margin-bottom: 3pt; }}
</style></head><body>{"".join(html_parts)}</body></html>"""

    HTML_TMP.write_text(html_doc, encoding="utf-8")
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    subprocess.run(
        [str(edge), "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={PDF_PATH}", HTML_TMP.as_uri()],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    HTML_TMP.unlink(missing_ok=True)


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    build_docx(md_text)
    build_pdf(md_text)
    print(f"Built DOCX ({DOCX_PATH.stat().st_size} bytes) and PDF ({PDF_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
