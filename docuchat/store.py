"""In-memory vector store using sentence-transformers + cosine similarity."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Hit:
    text: str
    source: str
    location: str
    score: float


class VectorStore:
    def __init__(self, embed_fn):
        self._embed = embed_fn  # list[str] -> np.ndarray (normalized)
        self.items: list[tuple[str, str, str]] = []
        self.matrix: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.items)

    def add(self, texts: list[str], sources: list[str], locations: list[str]) -> None:
        if not texts:
            return
        vecs = np.asarray(self._embed(texts), dtype="float32")
        self.matrix = vecs if self.matrix is None else np.vstack([self.matrix, vecs])
        self.items.extend(zip(texts, sources, locations))

    def search(self, query: str, k: int = 4) -> list[Hit]:
        if self.matrix is None:
            return []
        q = np.asarray(self._embed([query]), dtype="float32")[0]
        scores = self.matrix @ q
        top = np.argsort(-scores)[:k]
        return [Hit(*self.items[i], float(scores[i])) for i in top]
