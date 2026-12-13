"""Embedding models behind one small interface."""

import hashlib
import os
import re
from typing import Protocol

import httpx
import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return a float32 array of shape (len(texts), dim), L2-normalized."""


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(norms, 1e-12)).astype("float32")


class HashingEmbedder:
    """Deterministic, dependency-free embedder (hashed word and bigram features).

    Not semantic, but fast and reproducible: used for tests, CI and offline demos.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        words = _TOKEN.findall(text.lower())
        return words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for feat in self._features(text):
                h = int.from_bytes(hashlib.md5(feat.encode()).digest()[:8], "little")
                out[row, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return _normalize(out)


class OpenAIEmbedder:
    def __init__(
        self,
        model: str = "text-embedding-3-small",
        dim: int = 1536,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        batch_size: int = 128,
    ):
        self.model, self.dim, self.batch_size = model, dim, batch_size
        self._client = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key or os.environ['OPENAI_API_KEY']}"},
            timeout=60,
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = self._client.post(
                "/embeddings",
                json={
                    "model": self.model,
                    "input": texts[i : i + self.batch_size],
                    "dimensions": self.dim,
                },
            )
            resp.raise_for_status()
            vectors.extend(
                d["embedding"] for d in sorted(resp.json()["data"], key=lambda d: d["index"])
            )
        return _normalize(np.asarray(vectors, dtype="float32"))


class SentenceTransformerEmbedder:
    """Local open-source model, e.g. BAAI/bge-small-en-v1.5 (pip install .[local-models])."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        return _normalize(self._model.encode(texts, normalize_embeddings=True))
