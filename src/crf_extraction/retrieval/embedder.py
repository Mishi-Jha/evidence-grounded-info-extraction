"""Text embedders. All return L2-normalised float32 rows, so inner product = cosine."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Default model is multilingual: queries are English, notes English or Italian."""

    def __init__(self, model_name: str, device: str | None = None, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)


class HashingEmbedder:
    """Character n-gram hashing. No download, deterministic; used in tests and smoke runs."""

    def __init__(self, dim: int = 512):
        self.vectorizer = HashingVectorizer(
            analyzer="char_wb", ngram_range=(3, 4), n_features=dim, norm="l2"
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.vectorizer.transform(texts).toarray().astype(np.float32)
