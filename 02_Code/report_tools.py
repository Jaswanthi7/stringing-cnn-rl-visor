# ==================================================================================================
# Project : Seeing and Steering Stringing (FFF stringing: CNN, Double DQN, Q-learning and VISOR)
# File    : report_tools.py
# Author  : Jaswanthi Vijayakumar
# Course  : ENGR_O 501 Deep and Reinforcement Learning, University of British Columbia Okanagan
# Purpose : Helpers for the HTML reports: escaping, embedded images, figure and table numbering, HTML to PDF with Edge or Chrome.
# Inputs  : HTML text and figure files
# Outputs : HTML strings, PDF and PNG files
# Usage   : imported by 6_make_report.py and 7_make_presentation.py
# ==================================================================================================
"""Small helpers shared by the report and presentation builders:
HTML -> PDF (Edge/Chrome headless), PDF -> PNG pages (pypdfium2), PNG slides -> PowerPoint (python-pptx),
figure/table HTML with automatic numbering, and the two stylesheets (paper report, 16:9 slides)."""
import base64
import html
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd


# Escape text for HTML.
def esc(s):
    return html.escape(str(s))


# Embed an image file as a base64 data URI.
def data_uri(path):
    p = Path(path)
    mime = 'image/png' if p.suffix.lower() == '.png' else 'image/jpeg'
    return f'data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}'


# Find an installed Microsoft Edge or Google Chrome for headless PDF printing.
def browser():
    for b in [shutil.which('msedge'), shutil.which('chrome'), shutil.which('google-chrome'), shutil.which('chromium'),
              r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe', r'C:\Program Files\Microsoft\Edge\Application\msedge.exe',
              r'C:\Program Files\Google\Chrome\Application\chrome.exe', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
              '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge']:
        if b and Path(b).exists():
            return b
    return None


# Print an HTML file to PDF with a headless browser.
def html_to_pdf(html_path, pdf_path, timeout=240):
    exe = browser()
    if not exe:
        print('No Edge/Chrome found: open the HTML file and print it to PDF.')
        return False
    pdf_path = Path(pdf_path).resolve()
    if pdf_path.exists():
        pdf_path.unlink()
    subprocess.run([exe, '--headless=new', '--disable-gpu', '--no-pdf-header-footer', '--virtual-time-budget=8000',
                    f'--print-to-pdf={pdf_path}', Path(html_path).resolve().as_uri()], check=False, timeout=timeout, capture_output=True)
    return pdf_path.exists()


# Render each PDF page to a PNG image.
def pdf_to_pngs(pdf_path, out_dir, scale=2.0):
    import pypdfium2 as pdfium
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(str(pdf_path))
    paths = []
    for i in range(len(doc)):
        p = out_dir / f'slide_{i + 1:02d}.png'
        doc[i].render(scale=scale).to_pil().save(p)
        paths.append(p)
    return paths


def pngs_to_pptx(pngs, pptx_path, notes=None):
    """One full-bleed picture per 16:9 slide, with speaker notes."""
    from pptx import Presentation
    from pptx.util import Emu
    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)       # 13.333 x 7.5 in
    blank = prs.slide_layouts[6]
    for i, p in enumerate(pngs):
        s = prs.slides.add_slide(blank)
        s.shapes.add_picture(str(p), 0, 0, width=prs.slide_width, height=prs.slide_height)
        if notes and i < len(notes) and notes[i]:
            s.notes_slide.notes_text_frame.text = notes[i]
    prs.save(str(pptx_path))
    return pptx_path


class Numbered:
    """Figures/tables carry @@FIG:key@@ / @@TAB:key@@ placeholders, numbered in reading order by finish()."""

    # Remember the results folder that figure paths are relative to.
    def __init__(self, results_root):
        self.root = Path(results_root)

    # HTML for a numbered, captioned figure (embedded image), or a placeholder if the file is missing.
    def fig(self, rel, caption, width_in=None):
        p = self.root / rel
        if not p.exists():
            return f'<p class="missing">[missing figure: {esc(rel)}]</p>'
        key = re.sub(r'[^A-Za-z0-9_-]', '-', rel)
        if width_in is None:
            from PIL import Image
            with Image.open(p) as im:
                width_in = im.size[0] / 200
        return (f'<figure id="{key}"><img src="{data_uri(p)}" style="width:min(100%,{width_in:.2f}in)" alt="{esc(caption[:100])}">'
                f'<figcaption><b>Fig. @@FIG:{key}@@.</b> {caption}</figcaption></figure>')

    # Placeholder for a figure reference, numbered later by finish().
    @staticmethod
    def ref_fig(rel):
        return '@@FIGREF:' + re.sub(r'[^A-Za-z0-9_-]', '-', rel) + '@@'

    # Placeholder for a table reference, numbered later by finish().
    @staticmethod
    def ref_tab(key):
        return f'@@TABREF:{key}@@'

    # Render a data frame as a captioned HTML table, highlighting one row if asked.
    @staticmethod
    def table(df, caption, key, num_cols=(), highlight=None):
        head = ''.join(f'<th class="{"n" if c in num_cols else ""}">{esc(c)}</th>' for c in df.columns)
        body = []
        for _, row in df.iterrows():
            cls = ' class="hl"' if highlight is not None and highlight(row) else ''
            body.append(f'<tr{cls}>' + ''.join(f'<td class="{"n" if c in num_cols else ""}">{esc(row[c])}</td>' for c in df.columns) + '</tr>')
        return (f'<table id="t-{key}"><caption><b>Table @@TAB:{key}@@.</b> {caption}</caption><thead><tr>{head}</tr></thead>'
                f'<tbody>{"".join(body)}</tbody></table>')

    # Replace figure and table placeholders by numbers in order of first appearance.
    @staticmethod
    def finish(body):
        for kind in ['FIG', 'TAB']:
            keys = list(dict.fromkeys(re.findall(rf'@@{kind}:([\w-]+)@@', body)))
            num = {k: i + 1 for i, k in enumerate(keys)}
            body = re.sub(rf'@@{kind}(?:REF)?:([\w-]+)@@', lambda m: str(num.get(m.group(1), '?')), body)
        return body


REPORT_CSS = """
:root{--ink:#191919;--ink2:#555;--rule:#e3e3e3;--accent:#257de0;--wash:#f3f7fc;--warm:#fff4ee}
@page{size:Letter;margin:15mm 15mm 16mm}
*{box-sizing:border-box}
body{font:10.4pt/1.56 Georgia,Cambria,'Times New Roman',serif;color:var(--ink);max-width:185mm;margin:24px auto;padding:0 12px}
h1,h2,h3,figcaption,table,.meta,.kw,.label,.note,.box,.pill{font-family:'Segoe UI',system-ui,-apple-system,Arial,sans-serif}
h1{font-size:20pt;line-height:1.2;margin:.1em 0 .3em;font-weight:650;letter-spacing:-.01em}
h2{font-size:13.2pt;margin:1.6em 0 .45em;padding-bottom:.2em;border-bottom:1px solid var(--rule);font-weight:650;break-after:avoid}
h3{font-size:11pt;margin:1.1em 0 .3em;font-weight:650;break-after:avoid}
p{margin:.4em 0 .65em;text-align:justify;hyphens:auto}
.meta{color:var(--ink2);font-size:9.4pt;margin-bottom:1em}
.abstract,.box{background:var(--wash);border-left:3px solid var(--accent);padding:10px 14px;margin:.9em 0}
.box.warm{background:var(--warm);border-left-color:#f47230}
.label{font-size:8.4pt;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:var(--accent)}
figure{margin:1em 0 1.2em;break-inside:avoid;text-align:center}
figure img{max-width:100%;height:auto}
figcaption{font-size:8.8pt;line-height:1.42;color:#3d3d3d;text-align:left;margin-top:.35em}
table{border-collapse:collapse;width:100%;font-size:8.4pt;line-height:1.32;font-variant-numeric:tabular-nums;margin:.45em 0 1.1em;break-inside:avoid}
caption{caption-side:top;text-align:left;font-size:8.8pt;color:#3d3d3d;padding-bottom:.3em}
th{border-bottom:1.3px solid var(--ink);border-top:1.3px solid var(--ink);text-align:left;padding:4px 6px;font-weight:600;vertical-align:bottom}
td{border-bottom:1px solid var(--rule);padding:3.5px 6px;vertical-align:top}
td.n,th.n{text-align:right;white-space:nowrap}
tr.hl td{background:#eef5fe;font-weight:600}
tbody tr:last-child td{border-bottom:1.3px solid var(--ink)}
.eq{font-family:'Cambria Math',Cambria,Georgia,serif;text-align:center;margin:.55em 0 .75em;font-size:10.8pt}
.note{font-size:8.9pt;color:var(--ink2);background:#fafafa;border:1px solid var(--rule);border-radius:6px;padding:8px 12px;margin:.7em 0}
.refs{font-size:8.9pt;line-height:1.42}
.missing{color:#c00;font-family:monospace}
code{font-family:Consolas,'Courier New',monospace;font-size:8.8pt;background:#f2f2f2;padding:0 3px;border-radius:3px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media print{body{margin:0;max-width:none;padding:0}.pb{break-before:page}a{color:inherit;text-decoration:none}}
"""
