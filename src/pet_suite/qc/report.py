"""
Self-contained HTML QC reports.

A report is a title plus a list of sections; each section holds figures
(PNG files, embedded so the HTML stands alone), tables (pandas DataFrames or
dicts) and text.  Everything is HTML-escaped.

Example::

    from pet_suite.qc.report import write_report

    write_report(
        "qc/sub-01_report.html",
        "sub-01 amyloid SUVR",
        [
            {"heading": "Reference region", "figures": [suvr["qc_png"]],
             "table": {"Reference value": suvr["reference"]["value"]}},
            {"heading": "Regional SUVR", "table": regions["table"]},
        ],
    )
"""

from __future__ import annotations

import base64
import html
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pet_suite._version import __version__

_STYLE = """
body { font-family: -apple-system, Helvetica, Arial, sans-serif; margin: 2em auto;
       max-width: 1100px; color: #222; }
h1 { font-size: 1.5em; } h2 { font-size: 1.15em; margin-top: 1.8em;
       border-bottom: 1px solid #ddd; padding-bottom: .2em; }
table { border-collapse: collapse; font-size: .85em; margin: .5em 0; }
th, td { border: 1px solid #ddd; padding: .25em .6em; text-align: right; }
th { background: #f4f4f4; } td:first-child, th:first-child { text-align: left; }
img { max-width: 100%; margin: .5em 0; }
.meta { color: #777; font-size: .8em; }
"""


def _table_html(table: Any) -> str:
    if isinstance(table, Mapping):
        rows = "".join(
            f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(_fmt(v))}</td></tr>"
            for k, v in table.items()
        )
        return f"<table>{rows}</table>"
    if hasattr(table, "to_html"):  # pandas DataFrame
        return table.to_html(index=False, float_format=lambda v: f"{v:.4g}", na_rep="n/a")
    raise TypeError(f"table must be a mapping or a DataFrame, got {type(table).__name__}")


def _fmt(value: Any) -> str:
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def _figure_html(path: str | Path) -> str:
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    alt = html.escape(Path(path).name)
    return f'<img alt="{alt}" src="data:image/png;base64,{data}">'


def write_report(
    out_html: str | Path,
    title: str,
    sections: Sequence[Mapping[str, Any]],
) -> Path:
    """
    Write a self-contained HTML report.

    Each section is a mapping with optional keys ``heading`` (str), ``text``
    (str), ``figures`` (PNG paths) and ``table`` (DataFrame or mapping).
    """
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        f"<title>{html.escape(title)}</title><style>{_STYLE}</style></head><body>",
        f"<h1>{html.escape(title)}</h1>",
        f'<p class="meta">pet-suite {html.escape(__version__)} · '
        f"{datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} · research use only</p>",
    ]
    for section in sections:
        unknown = set(section) - {"heading", "text", "figures", "table"}
        if unknown:
            raise ValueError(f"unknown section keys: {sorted(unknown)}")
        if section.get("heading"):
            parts.append(f"<h2>{html.escape(section['heading'])}</h2>")
        if section.get("text"):
            parts.append(f"<p>{html.escape(section['text'])}</p>")
        for fig in section.get("figures") or []:
            if fig:
                parts.append(_figure_html(fig))
        if section.get("table") is not None:
            parts.append(_table_html(section["table"]))
    parts.append("</body></html>")

    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text("\n".join(parts), encoding="utf-8")
    return out_html
