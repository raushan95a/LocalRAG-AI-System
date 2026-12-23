"""Sentence embeddings with MiniLM via plain transformers (no sentence-transformers needed)."""

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


class Embedder:
    def __init__(self, model_name: str, batch_size: int = 32):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()

    @torch.no_grad()
    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        encoded = self.tokenizer(
            texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
        ).to(self.device)
        hidden = self.model(**encoded).last_hidden_state

        # Mean pooling that ignores padding tokens
        mask = encoded["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return pooled.cpu().numpy().astype(np.float32)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (N, dim) array of L2-normalised vectors."""
        if not texts:
            return np.zeros((0, self.model.config.hidden_size), dtype=np.float32)
        batches = [
            self._embed_batch(texts[i:i + self.batch_size])
            for i in range(0, len(texts), self.batch_size)
        ]
        return np.vstack(batches)
