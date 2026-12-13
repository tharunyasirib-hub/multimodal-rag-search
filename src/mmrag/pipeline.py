"""The end-to-end pipeline: ingest → index (dense + sparse) → hybrid retrieve → rerank → answer."""

import json
import logging
from pathlib import Path

from .documents import Chunk
from .embeddings import Embedder, HashingEmbedder
from .generate import LLM, Answer, ExtractiveLLM, answer_question
from .index import BM25Index, DenseIndex
from .ingest import Captioner, NoCaptioner, ingest_pdf, ingest_text
from .retrieval import Hit, NoReranker, Reranker, reciprocal_rank_fusion

log = logging.getLogger(__name__)
TEXT_SUFFIXES = {".txt", ".md", ".markdown"}


class RAGPipeline:
    def __init__(
        self,
        embedder: Embedder | None = None,
        llm: LLM | None = None,
        reranker: Reranker | None = None,
        captioner: Captioner | None = None,
        candidates: int = 30,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ):
        self.embedder = embedder or HashingEmbedder()
        self.llm = llm or ExtractiveLLM()
        self.reranker = reranker or NoReranker()
        self.captioner = captioner or NoCaptioner()
        self.candidates = candidates
        self.weights = [dense_weight, sparse_weight]
        self.chunks: list[Chunk] = []
        self.dense = DenseIndex(self.embedder.dim)
        self.sparse = BM25Index()
        self._seen: set[str] = set()

    # ---- indexing -------------------------------------------------------------------------
    def add_chunks(self, chunks: list[Chunk]) -> int:
        new = [c for c in chunks if c.id not in self._seen]
        if not new:
            return 0
        self.dense.add(self.embedder.embed([c.text for c in new]))
        self.sparse.add([c.text for c in new])
        self.chunks.extend(new)
        self._seen.update(c.id for c in new)
        return len(new)

    def ingest_path(self, path: str | Path) -> int:
        path = Path(path)
        files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
        added = 0
        for f in files:
            suffix = f.suffix.lower()
            if suffix == ".pdf":
                added += self.add_chunks(ingest_pdf(f, self.captioner))
            elif suffix in TEXT_SUFFIXES:
                added += self.add_chunks(ingest_text(f))
            else:
                log.info("skipping unsupported file", extra={"file": str(f)})
        return added

    # ---- querying -------------------------------------------------------------------------
    def retrieve(self, query: str, top_k: int = 5, modality: str | None = None) -> list[Hit]:
        dense = self.dense.search(self.embedder.embed([query])[0], self.candidates)
        sparse = self.sparse.search(query, self.candidates)
        dense_ranks = {i: r for r, (i, _) in enumerate(dense)}
        sparse_ranks = {i: r for r, (i, _) in enumerate(sparse)}
        fused = reciprocal_rank_fusion(
            [[i for i, _ in dense], [i for i, _ in sparse]], weights=self.weights
        )
        hits = [
            Hit(self.chunks[i], score, dense_ranks.get(i), sparse_ranks.get(i))
            for i, score in fused
            if modality is None or self.chunks[i].modality == modality
        ]
        return self.reranker.rerank(query, hits[: self.candidates], top_k)

    def ask(self, question: str, top_k: int = 5) -> tuple[Answer, list[Hit]]:
        hits = self.retrieve(question, top_k)
        return answer_question(question, hits, self.llm), hits

    # ---- persistence ----------------------------------------------------------------------
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.dense.save(str(d / "dense.faiss"))
        (d / "chunks.jsonl").write_text("\n".join(json.dumps(c.to_dict()) for c in self.chunks))

    @classmethod
    def load(cls, directory: str | Path, **kwargs) -> "RAGPipeline":
        d = Path(directory)
        pipe = cls(**kwargs)
        lines = (d / "chunks.jsonl").read_text().splitlines()
        pipe.chunks = [Chunk(**json.loads(line)) for line in lines if line]
        pipe.dense = DenseIndex.load(str(d / "dense.faiss"))
        if pipe.dense.dim != pipe.embedder.dim:
            raise ValueError("saved index was built with a different embedder")
        pipe.sparse.add([c.text for c in pipe.chunks])
        pipe._seen = {c.id for c in pipe.chunks}
        return pipe
