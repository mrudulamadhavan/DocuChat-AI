"""Simple recursive character splitter (no heavy dependencies)."""
from __future__ import annotations

SEPARATORS = ["\n\n", "\n", ". ", " "]


def split_text(text: str, size: int = 800, overlap: int = 100) -> list[str]:
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    return [c for c in _split(text, size, SEPARATORS) if c.strip()] if overlap == 0 else _with_overlap(
        _split(text, size - overlap, SEPARATORS), overlap
    )


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    if not seps:
        return [text[i : i + size] for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    parts, chunks, cur = text.split(sep), [], ""
    for p in parts:
        piece = p if not cur else cur + sep + p
        if len(piece) <= size:
            cur = piece
            continue
        if cur:
            chunks.append(cur)
        if len(p) > size:
            chunks.extend(_split(p, size, rest))
            cur = ""
        else:
            cur = p
    if cur:
        chunks.append(cur)
    return chunks


def _with_overlap(chunks: list[str], overlap: int) -> list[str]:
    out = []
    for i, c in enumerate(chunks):
        out.append(c if i == 0 else chunks[i - 1][-overlap:] + " " + c)
    return [c.strip() for c in out if c.strip()]
