"""In-memory vector store using numpy. Holds chunks from any number of documents."""

from dataclasses import dataclass

import numpy as np

from .pdf_loader import Chunk


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity, higher = more relevant


class VectorStore:
    def __init__(self):
        self.vectors: np.ndarray | None = None
        self.chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if len(chunks) == 0:
            return
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])
        self.chunks.extend(chunks)

    def remove_source(self, source: str) -> None:
        """Drop every chunk that came from the given file."""
        keep = [i for i, c in enumerate(self.chunks) if c.source != source]
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep] if keep and self.vectors is not None else None

    def search(self, query_vector: np.ndarray, k: int) -> list[SearchResult]:
        if self.vectors is None or not self.chunks:
            return []
        # Vectors are normalised, so the dot product equals cosine similarity
        scores = self.vectors @ query_vector
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [SearchResult(self.chunks[i], float(scores[i])) for i in top]

    @property
    def sources(self) -> list[str]:
        return list(dict.fromkeys(c.source for c in self.chunks))

    def __len__(self) -> int:
        return len(self.chunks)
