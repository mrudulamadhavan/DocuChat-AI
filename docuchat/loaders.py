"""Turn uploaded files into (text, metadata) segments."""
from __future__ import annotations

import io
from dataclasses import dataclass, field

SUPPORTED = (".pdf", ".html", ".htm", ".xlsx", ".txt", ".md")


@dataclass
class Segment:
    text: str
    source: str
    location: str = ""  # page number, sheet name, ...
    meta: dict = field(default_factory=dict)


def load_file(name: str, data: bytes) -> list[Segment]:
    ext = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext == ".pdf":
        return _load_pdf(name, data)
    if ext in (".html", ".htm"):
        return _load_html(name, data)
    if ext == ".xlsx":
        return _load_xlsx(name, data)
    if ext in (".txt", ".md"):
        return [Segment(data.decode("utf-8", errors="ignore"), name)]
    raise ValueError(f"Unsupported file type: {name}")


def _load_pdf(name: str, data: bytes) -> list[Segment]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    out = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            out.append(Segment(text, name, f"page {i}"))
    return out


def _load_html(name: str, data: bytes) -> list[Segment]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(data, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = "\n".join(l.strip() for l in soup.get_text("\n").splitlines() if l.strip())
    return [Segment(text, name)] if text else []


def _load_xlsx(name: str, data: bytes) -> list[Segment]:
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    out = []
    for ws in wb.worksheets:
        rows = []
        for row in ws.iter_rows(values_only=True):
            cells = ["" if c is None else str(c) for c in row]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            out.append(Segment("\n".join(rows), name, f"sheet '{ws.title}'"))
    return out
