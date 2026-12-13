from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mmrag import Chunk, RAGPipeline
from mmrag.api import create_app
from mmrag.documents import split_text
from mmrag.embeddings import HashingEmbedder
from mmrag.evaluation import evaluate
from mmrag.generate import NOT_FOUND, answer_question
from mmrag.index import BM25Index, DenseIndex
from mmrag.ingest import ingest_pdf
from mmrag.ingest.pdf import table_to_markdown
from mmrag.retrieval import Hit, reciprocal_rank_fusion

ROOT = Path(__file__).resolve().parents[1]


# ---- chunking ----------------------------------------------------------------------------
def test_split_text_respects_size_and_overlap():
    text = " ".join(f"w{i}" for i in range(500))
    chunks = split_text(text, max_words=100, overlap=20)
    assert all(len(c.split()) <= 100 for c in chunks)
    assert chunks[0].split()[-20:] == chunks[1].split()[:20]
    assert "w499" in chunks[-1]


def test_split_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        split_text("a b c", max_words=10, overlap=10)


# ---- indexes and fusion ------------------------------------------------------------------
def test_bm25_finds_exact_codes():
    idx = BM25Index()
    idx.add(["invoice INV-20240001 was paid", "the weather is nice", "refunds take a week"])
    assert idx.search("INV-20240001", 3)[0][0] == 0


def test_dense_index_roundtrip(tmp_path):
    emb = HashingEmbedder(64)
    idx = DenseIndex(64)
    idx.add(emb.embed(["refund policy", "pricing table", "data retention"]))
    assert idx.search(emb.embed(["refund policy"])[0], 1)[0][0] == 0
    idx.save(str(tmp_path / "i.faiss"))
    assert len(DenseIndex.load(str(tmp_path / "i.faiss"))) == 3


def test_dense_index_rejects_wrong_dim():
    with pytest.raises(ValueError):
        DenseIndex(8).add(np.zeros((1, 4), dtype="float32"))


def test_hashing_embedder_is_normalized_and_deterministic():
    a = HashingEmbedder(32).embed(["hello world"])
    b = HashingEmbedder(32).embed(["hello world"])
    assert np.allclose(a, b)
    assert np.isclose(np.linalg.norm(a[0]), 1.0)


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])
    assert fused[0][0] == 1  # ranked high in both lists
    assert {d for d, _ in fused} == {1, 2, 3, 4}


# ---- ingestion ---------------------------------------------------------------------------
def test_table_to_markdown():
    md = table_to_markdown([["Plan", "Price"], ["Starter", "$29"], [None, None]])
    assert md.splitlines() == ["| Plan | Price |", "|---|---|", "| Starter | $29 |"]


def test_pdf_ingestion_extracts_tables_separately(docs_dir):
    chunks = ingest_pdf(docs_dir / "pricing_guide.pdf")
    tables = [c for c in chunks if c.modality == "table"]
    texts = [c for c in chunks if c.modality == "text"]
    assert len(tables) == 1
    assert "| Growth | $99 | 10 | 24 hours |" in tables[0].text
    assert any("$12 per seat" in c.text for c in texts)
    assert not any("24 hours" in c.text for c in texts)  # table cells not duplicated as text


# ---- end to end --------------------------------------------------------------------------
@pytest.fixture
def pipeline(docs_dir) -> RAGPipeline:
    pipe = RAGPipeline()
    assert pipe.ingest_path(docs_dir) > 0
    return pipe


def test_hybrid_retrieval_and_cited_answer(pipeline):
    answer, hits = pipeline.ask(
        "How many days do I have to get a refund on an annual subscription?"
    )
    assert "30 days" in hits[0].chunk.text
    assert answer.citations and answer.citations[0]["n"] == 1
    assert answer.grounded


def test_table_question_retrieves_table(pipeline):
    hits = pipeline.retrieve("support SLA for the Growth plan", top_k=3)
    assert any(h.chunk.modality == "table" for h in hits)


def test_modality_filter(pipeline):
    hits = pipeline.retrieve("plan prices", top_k=5, modality="table")
    assert hits and all(h.chunk.modality == "table" for h in hits)


def test_reingest_is_idempotent(pipeline, docs_dir):
    assert pipeline.ingest_path(docs_dir) == 0


def test_hallucinated_citations_are_removed():
    class BadLLM:
        def chat(self, system, user):
            return "Refunds take 30 days [1] [7]."

    hits = [Hit(Chunk("c1", "doc.md", "Refunds take 30 days."), 1.0)]
    answer = answer_question("q", hits, BadLLM())
    assert "[7]" not in answer.text
    assert [c["n"] for c in answer.citations] == [1]


def test_no_hits_means_not_found():
    assert answer_question("q", [], None).text == NOT_FOUND


def test_save_and_load(pipeline, tmp_path):
    pipeline.save(tmp_path / "idx")
    loaded = RAGPipeline.load(tmp_path / "idx")
    assert len(loaded.chunks) == len(pipeline.chunks)
    assert loaded.retrieve("refund", 1)[0].chunk.id == pipeline.retrieve("refund", 1)[0].chunk.id


def test_evaluation_metrics(pipeline):
    metrics = evaluate(pipeline, ROOT / "eval" / "questions.jsonl", k=5)
    assert metrics["questions"] == 6
    assert metrics["hit_rate@5"] >= 0.8


def test_api(docs_dir):
    client = TestClient(create_app(RAGPipeline()))
    with open(docs_dir / "returns_policy.md", "rb") as f:
        up = client.post("/documents", files={"file": ("returns_policy.md", f, "text/markdown")})
    assert up.status_code == 200 and up.json()["chunks_added"] > 0
    resp = client.post(
        "/query", json={"question": "How long is data kept after a subscription ends?"}
    )
    body = resp.json()
    assert resp.status_code == 200
    assert body["sources"] and body["citations"]
    assert (
        client.post(
            "/documents", files={"file": ("x.exe", b"MZ", "application/octet-stream")}
        ).status_code
        == 415
    )
