"""Small display helpers shared by the executed notebook and its offline reading copy."""

from html import escape
from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import HTML, Image, display


def paragraph(text):
    """Use regular body text for chart explanations and notes on data preparation."""
    display(HTML(f'<p style="font-size:16px;line-height:1.6;margin:8px 0 15px">{text}</p>'))


def note(text, *, risk=False):
    """Set off a finding with a rule in the same colour as the relevant chart series."""
    line = "#bc4a1b" if risk else "#087871"
    display(HTML(f'<div class="note" style="border-left:3px solid {line};padding:2px 16px;'
                 f'font-size:16px;line-height:1.6;margin:15px 0 18px">{text}</div>'))


def cards(items):
    blocks = []
    for label, value, detail in items:
        blocks.append(
            '<div style="flex:1 1 172px;padding:12px 12px;background:#f3f7f8;border-top:2px solid #087871">'
            f'<div style="color:#385364;font-size:13px;font-weight:600">{escape(label)}</div>'
            f'<div style="color:#14364e;font-weight:650;font-size:23px;margin:3px 0">{escape(value)}</div>'
            f'<div style="color:#435f70;font-size:13px">{escape(detail)}</div></div>')
    display(HTML('<div class="cards" style="display:flex;gap:6px;flex-wrap:wrap;margin:14px 0 16px">'
                 + "".join(blocks) + "</div>"))


def table(frame, *, prose=False, highlight=None):
    """Left-align descriptions, right-align numbers and visibly distinguish missing metrics."""
    def cell(value, pos, header=False):
        tag = "th" if header else "td"
        align = "left" if pos == 0 or prose else "right"
        wrap = "normal" if header or prose else "nowrap"
        style = (f"text-align:{align};vertical-align:middle;white-space:{wrap};padding:8px 10px;"
                 "border:0;border-bottom:1px solid #e2e9ed;background:inherit;color:inherit")
        label = "—" if pd.isna(value) else escape(str(value))
        scope = ' scope="col"' if header else ''
        return f'<{tag}{scope} style="{style}">{label}</{tag}>'

    header = "".join(cell(v, j, True) for j, v in enumerate(frame.columns))
    rows = []
    for i, values in enumerate(frame.itertuples(index=False, name=None)):
        focus = highlight is not None and values[0] == highlight
        bg = "#e3f4ef" if focus else "#f2f6f9" if i % 2 else "#ffffff"
        row = "".join(cell(v, j) for j, v in enumerate(values))
        rows.append(f'<tr style="background:{bg};color:#1c354b;font-weight:{600 if focus else 400}">{row}</tr>')
    display(HTML('<div class="data" style="overflow-x:auto;margin:5px 0 14px">'
                 '<table style="width:100%;font-size:14px;line-height:1.55;border-collapse:collapse;'
                 'font-variant-numeric:tabular-nums;margin:0"><thead>'
                 f'<tr style="background:#254660;color:white">{header}</tr></thead>'
                 f'<tbody>{"".join(rows)}</tbody></table></div>'))


def figure(fig):
    """Write exactly one PNG output, independent of the notebook's interactive backend."""
    buffer = BytesIO()
    try:
        fig.savefig(buffer, format="png", dpi=145, bbox_inches="tight", pad_inches=0.12)
        display(Image(data=buffer.getvalue(), width=1060))
    finally:
        plt.close(fig)
