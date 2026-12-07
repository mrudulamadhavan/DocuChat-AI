from __future__ import annotations

from .chunking import split_text
from .llm import generate
from .loaders import load_file
from .store import Hit, VectorStore


class DocuChat:
    """Ingest files -> chunk -> embed -> retrieve -> answer."""

    def __init__(self, embed_fn, llm_cfg: dict | None = None):
        self.store = VectorStore(embed_fn)
        self.llm_cfg = llm_cfg or {}
        self.files: set[str] = set()

    def ingest(self, name: str, data: bytes, chunk_size: int = 800, overlap: int = 100) -> int:
        if name in self.files:
            return 0
        texts, srcs, locs = [], [], []
        for seg in load_file(name, data):
            for chunk in split_text(seg.text, chunk_size, overlap):
                texts.append(chunk)
                srcs.append(seg.source)
                locs.append(seg.location)
        self.store.add(texts, srcs, locs)
        self.files.add(name)
        return len(texts)

    def ask(self, question: str, k: int = 4) -> tuple[str, list[Hit]]:
        hits = self.store.search(question, k)
        if not hits:
            return "Upload a document first.", []
        context = "\n\n".join(f"[{i}] ({h.source} {h.location})\n{h.text}" for i, h in enumerate(hits, 1))
        answer = generate(f"Context:\n{context}\n\nQuestion: {question}", self.llm_cfg)
        if answer is None:
            answer = "_No LLM configured — showing the most relevant passages below._"
        return answer, hits
