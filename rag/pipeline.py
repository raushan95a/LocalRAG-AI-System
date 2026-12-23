"""Ties loading, retrieval and generation together."""

from collections.abc import Iterator

from .config import Settings
from .embedder import Embedder
from .llm import LocalLLM
from .pdf_loader import load_pdf
from .vector_store import SearchResult, VectorStore

SYSTEM_PROMPT = """You are a helpful assistant that answers questions about the user's documents.

Rules:
- Use ONLY the numbered context passages provided. Do not use outside knowledge.
- Cite the passages you used like [1] or [2][3].
- If the context answers the question fully or partly, give that answer.
  Mention briefly anything the context does not cover.
- Only if NOTHING in the context is relevant, reply with just:
  "I couldn't find that in the uploaded documents."
- Be clear and concise. Use bullet points for lists. Do not repeat yourself."""


def format_context(results: list[SearchResult]) -> str:
    return "\n\n".join(
        f"[{i}] ({r.chunk.source}, page {r.chunk.page})\n{r.chunk.text}"
        for i, r in enumerate(results, start=1)
    )


class RagPipeline:
    def __init__(self, settings: Settings, embedder: Embedder, llm: LocalLLM):
        self.settings = settings
        self.embedder = embedder
        self.llm = llm
        self.store = VectorStore()

    def add_pdf(self, path: str, name: str) -> int:
        """Index a PDF (replacing any earlier copy with the same name). Returns chunk count."""
        chunks = load_pdf(path, name, self.settings.chunk_size, self.settings.chunk_overlap)
        self.store.remove_source(name)
        self.store.add(chunks, self.embedder.embed([c.text for c in chunks]))
        return len(chunks)

    def remove_pdf(self, name: str) -> None:
        self.store.remove_source(name)

    def retrieve(self, query: str) -> list[SearchResult]:
        vector = self.embedder.embed([query])[0]
        return self.store.search(vector, self.settings.top_k)

    @staticmethod
    def search_query(question: str, history: list[dict], max_followup_words: int = 8) -> str:
        """
        Text used for retrieval. Short follow-ups such as "explain that simpler"
        carry no topic of their own, so they are searched together with the
        previous question.
        """
        previous = [m["content"] for m in history if m["role"] == "user"]
        if previous and len(question.split()) <= max_followup_words:
            return f"{previous[-1]} {question}"
        return question

    def answer(self, question: str, history: list[dict]) -> tuple[Iterator[str], list[SearchResult]]:
        """
        Retrieve context for the question and start streaming an answer.

        `history` is the earlier chat as [{"role": ..., "content": ...}]; the last
        few turns are included so follow-ups like "explain that more" work.
        Returns (token stream, retrieved passages).
        """
        results = self.retrieve(self.search_query(question, history))

        recent = history[-2 * self.settings.history_turns:] if self.settings.history_turns else []
        user_msg = f"Context:\n{format_context(results)}\n\nQuestion: {question}"
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *recent,
            {"role": "user", "content": user_msg},
        ]
        stream = self.llm.stream_chat(
            messages,
            max_new_tokens=self.settings.max_new_tokens,
            temperature=self.settings.temperature,
            top_p=self.settings.top_p,
        )
        return stream, results
