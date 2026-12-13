import faiss
import numpy as np


class DenseIndex:
    """Exact inner-product search over normalized vectors (cosine similarity) with FAISS.

    ``IndexFlatIP`` is exact and fine up to a few hundred thousand chunks; swap in
    ``IndexHNSWFlat`` or a managed store (Pinecone, Milvus) beyond that.
    """

    def __init__(self, dim: int):
        self.dim = dim
        self._index = faiss.IndexFlatIP(dim)

    def __len__(self) -> int:
        return self._index.ntotal

    def add(self, vectors: np.ndarray) -> None:
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"expected shape (n, {self.dim}), got {vectors.shape}")
        self._index.add(np.ascontiguousarray(vectors, dtype="float32"))

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        if len(self) == 0:
            return []
        scores, ids = self._index.search(
            np.ascontiguousarray(query.reshape(1, -1)), min(k, len(self))
        )
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i != -1]

    def save(self, path: str) -> None:
        faiss.write_index(self._index, path)

    @classmethod
    def load(cls, path: str) -> "DenseIndex":
        raw = faiss.read_index(path)
        obj = cls(raw.d)
        obj._index = raw
        return obj
