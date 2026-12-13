"""FastAPI service: upload documents, then ask questions and get cited answers."""

import os
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .pipeline import TEXT_SUFFIXES, RAGPipeline


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)


class Source(BaseModel):
    n: int
    chunk_id: str
    source: str
    modality: str
    score: float
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    grounded: bool
    citations: list[dict]
    sources: list[Source]


def build_pipeline() -> RAGPipeline:
    """OpenAI models when a key is set; otherwise the offline embedder and extractive answerer."""
    if os.getenv("OPENAI_API_KEY"):
        from .embeddings import OpenAIEmbedder
        from .generate import OpenAIChat
        from .ingest import OpenAIVisionCaptioner

        return RAGPipeline(OpenAIEmbedder(), OpenAIChat(), captioner=OpenAIVisionCaptioner())
    return RAGPipeline()


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    app = FastAPI(title="Multi-modal RAG search", version="0.1.0")
    app.state.pipeline = pipeline or build_pipeline()

    @app.get("/healthz")
    def health() -> dict:
        return {"status": "ok", "chunks": len(app.state.pipeline.chunks)}

    @app.post("/documents")
    async def upload(file: UploadFile = File(...)) -> dict:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in TEXT_SUFFIXES | {".pdf"}:
            raise HTTPException(415, f"unsupported file type '{suffix}'")
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / Path(file.filename).name
            with dest.open("wb") as out:
                shutil.copyfileobj(file.file, out)
            added = app.state.pipeline.ingest_path(dest)
        return {"file": file.filename, "chunks_added": added}

    @app.post("/query", response_model=QueryResponse)
    def query(body: QueryRequest) -> QueryResponse:
        answer, hits = app.state.pipeline.ask(body.question, body.top_k)
        sources = [
            Source(
                n=i,
                chunk_id=h.chunk.id,
                source=h.chunk.citation,
                modality=h.chunk.modality,
                score=round(h.score, 5),
                snippet=h.chunk.text[:300],
            )
            for i, h in enumerate(hits, start=1)
        ]
        return QueryResponse(
            answer=answer.text,
            grounded=answer.grounded,
            citations=answer.citations,
            sources=sources,
        )

    return app


app = create_app()
