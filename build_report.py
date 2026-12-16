"""Run the analysis once and export an offline report and a percent-format Python notebook."""

import argparse
import asyncio
from html import escape
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
BOOK = ROOT / "reports" / "weekly_demand.ipynb"
SCRIPT = ROOT / "forecast" / "notebooks" / "peak_demand_forecast.py"
STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f3f5f6;color:#20354b;font:16px/1.6 "Segoe UI",Arial,sans-serif;
font-variant-numeric:tabular-nums}
main{max-width:1110px;margin:24px auto;padding:32px 56px;background:white;border-top:4px solid #087871}
header,footer{display:flex;justify-content:space-between;flex-wrap:wrap;color:#466174;font-size:13px}
header{padding-bottom:12px;border-bottom:1px solid #ccdbe2;font-weight:600}
h1,h2,h3{line-height:1.45;color:#14364e;break-after:avoid}
h1,h2{font-family:Georgia,"Times New Roman",serif;font-weight:normal}
h1{font-size:37px;line-height:1.2;margin:25px 0 16px;letter-spacing:-.02em}
h2{font-size:28px;margin:38px 0 12px;border-top:1px solid #d1e1e8;padding-top:18px}
h3{font-size:18px;margin:24px 0 8px}
p{margin:8px 0 16px}
nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,222px),1fr));
gap:5px 14px;margin:22px 0 0;font-size:14px}
nav a{border-bottom:1px solid #d1e1e8;padding:5px 0}
nav a:hover{background:#e3f4ef}
a{color:#006f68;text-decoration:none} a:hover{text-decoration:underline}
img{display:block;max-width:100%;height:auto;margin:12px auto 22px}
footer{border-top:1px solid #ccdbe2;padding:16px 0;margin-top:30px}
.cards,.data,.note,img,tr{break-inside:avoid}
@media(max-width:760px){main{padding:20px 14px;margin:0}h1{font-size:26px}h2{font-size:21px}}
@media print{@page{size:A4;margin:14mm}*{print-color-adjust:exact;-webkit-print-color-adjust:exact}
body,main{margin:0;background:white}body{font-size:10pt}main{padding:0;border:none}
nav,footer a{display:none}h1{font-size:20pt}h2{font-size:15pt;margin-top:16px}h3{font-size:12pt}
table{font-size:8pt!important}th,td{padding:4px!important}.data{overflow:visible!important}
.note{font-size:10pt!important}.cards>div{padding:8px!important;flex-basis:130px!important}
.cards>div>div{font-size:9pt!important}.cards>div>div:nth-child(2){font-size:14pt!important}}
"""


def reading_copy(book):
    """Preserve notebook order and insert navigation after the opening summary."""
    intro, chapters, toc = [], [], []
    blocks = intro
    heading = title = ""
    for cell in book.cells:
        if cell.cell_type == "markdown":
            for part in cell.source.strip().split("\n\n"):
                prefix, _, text = part.partition(" ")
                if prefix not in ("#", "##", "###"):
                    blocks.append(f"<p>{escape(part)}</p>")
                    continue
                heading = escape(text.strip())
                if prefix == "#":
                    title = heading
                anchor = ""
                if prefix == "##":
                    blocks = chapters
                    ref = f"part-{len(toc)+1}"
                    toc.append(f'<a href="#{ref}">{heading}</a>')
                    anchor = f' id="{ref}"'
                blocks.append(f"<h{len(prefix)}{anchor}>{heading}</h{len(prefix)}>")
            continue
        for out in cell.get("outputs", []):
            data = out.get("data", {})
            if "image/png" in data:
                blocks.append(f'<img alt="{heading}" src="data:image/png;base64,{data["image/png"].strip()}">')
            elif "text/html" in data:
                blocks.append(data["text/html"])
            else:
                raise ValueError(f"Review unexpected notebook output: {out.get('text', str(out)[:450])}")
    if not title or not toc:
        raise ValueError("Missing report title or sections.")
    return (f'<!doctype html><html lang="en-AU"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>'
            f'<style>{STYLE}</style></head><body><main id="top">'
            '<header><span>Sydney electricity demand &nbsp; / &nbsp; 2024 backtest</span>'
            '<span>Confidential &nbsp; · &nbsp; Authorised use only</span></header>'
            + "\n".join(intro)
            + '<nav aria-label="Contents">' + "".join(toc) + '</nav>' + "\n".join(chapters)
            + '<footer><span>Hourly records supplied by ENEA Australia Pty Ltd. All rights reserved.</span>'
            '<a href="#top">Back to summary ↑</a></footer></main></body></html>')


def python_copy(book):
    """Keep the companion script in sync with the report, including its markdown cells."""
    parts = [
        "# Generated from reports/weekly_demand.ipynb by build_report.py.\n"
        "# Edit the notebook and rebuild to update this file."
    ]
    for cell in book.cells:
        if cell.cell_type == "markdown":
            lines = [("# " + line).rstrip() for line in cell.source.splitlines()]
            parts.append("# %% [markdown]\n" + "\n".join(lines))
        elif cell.cell_type == "code":
            parts.append("# %%\n" + cell.source)
    script = "\n\n".join(parts) + "\n"
    compile(script, str(SCRIPT), "exec")
    return script


def build(execute=True):
    book = nbformat.read(BOOK, as_version=4)
    if execute:
        os.environ["LOKY_MAX_CPU_COUNT"] = "1"
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        os.environ["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"
        if sys.platform == "win32":
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        with TemporaryDirectory(prefix="weekly_demand_") as temp:
            env = dict(os.environ, IPYTHONDIR=str(Path(temp) / "ipython"),
                       MPLCONFIGDIR=str(Path(temp) / "matplotlib"))
            NotebookClient(book, kernel_name="python3", timeout=300,
                           resources={"metadata": {"path": str(BOOK.parent)}}).execute(env=env)
    if any(c.execution_count is None for c in book.cells if c.cell_type == "code"):
        raise ValueError("Run every code cell before exporting the report.")
    nbformat.validate(book)
    html = reading_copy(book)
    if execute:
        script = python_copy(book)
        SCRIPT.parent.mkdir(parents=True, exist_ok=True)
        SCRIPT.write_text(script, encoding="utf-8")
        nbformat.write(book, BOOK)
    BOOK.with_suffix(".html").write_text(html, encoding="utf-8")
    print(f"Built {BOOK.stem} with {html.count('data:image/png;base64,')} figures.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html-only", action="store_true", help="Reuse the outputs of a previously executed notebook.")
    build(not parser.parse_args().html_only)
