# Multi-Modal RAG Search

Ask questions in plain English over dense PDFs, tables and images, and get answers that cite the exact passages they came from.

> **About this repo.** This is an open-source reference build of the retrieval patterns I use at work. The production system and its data belong to my employer, so this version was written from scratch for the public, and it contains no proprietary code, data or production metrics. The sample documents are fictional.

## How it works

```
PDF / Markdown ──▶ ingest ──┬── page text ──▶ chunks (paragraph-aware, overlapping)
                            ├── tables ─────▶ Markdown tables (kept whole, not split)
                            └── images ─────▶ GPT-4o vision captions
                                     │
                         ┌───────────┴───────────┐
                     FAISS (dense)          BM25 (keyword)
                         └──── reciprocal rank fusion ────▶ optional cross-encoder re-rank
                                                    │
                                     GPT-4o answer with [n] citations
                                (citations to unseen sources are stripped)
```

Why hybrid retrieval? Embeddings are good at meaning ("how long do I have to return it?") but blur exact strings such as invoice formats, product codes and names. BM25 catches those. Reciprocal rank fusion combines the two by rank, so their different score scales need no calibration.

## Features

- **Multi-modal ingestion**: page text with `pypdf`/`pdfplumber`; tables detected and stored as Markdown so rows stay together; embedded images captioned by a vision model so charts and figures become searchable.
- **Hybrid retrieval**: FAISS inner-product search plus BM25, fused with RRF; filter by modality (`text`, `table`, `image`).
- **Re-ranking**: optional cross-encoder (`ms-marco-MiniLM`) for precision on the final top-k.
- **Grounded answers**: every claim cites a numbered source; hallucinated citation numbers are removed; "not found" when the documents don't say.
- **Pluggable models**: OpenAI embeddings and GPT-4o, local `sentence-transformers` models, or a fully offline mode (hashing embedder + extractive answers) used in tests and CI.
- **Swappable stores**: in-memory BM25 or Elasticsearch; FAISS flat index, with notes for HNSW or a managed store.
- **Evaluation**: hit rate@k and MRR on a labeled question set, to compare dense vs. sparse vs. hybrid.
- **API and CLI**: FastAPI upload and query endpoints; `mmrag ingest / ask / eval`.

## Quick start (offline, no API key)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

mmrag ingest sample_docs --index .index
mmrag ask "What is the support SLA on the Growth plan?" --index .index
mmrag eval eval/questions.jsonl --docs sample_docs
```

## With OpenAI models

```bash
export OPENAI_API_KEY=sk-...
uvicorn mmrag.api:app --reload
curl -F file=@sample_docs/pricing_guide.pdf localhost:8000/documents
curl -s localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question": "How much do extra seats cost?"}' | jq
```

With a key set, the service uses `text-embedding-3-small`, GPT-4o for answers and GPT-4o vision for image captions. For local models: `pip install -e ".[local-models]"` and pass `SentenceTransformerEmbedder()` and `CrossEncoderReranker()` to `RAGPipeline`.

## Using it as a library

```python
from mmrag import RAGPipeline
from mmrag.embeddings import OpenAIEmbedder
from mmrag.generate import OpenAIChat

rag = RAGPipeline(embedder=OpenAIEmbedder(), llm=OpenAIChat("gpt-4o"))
rag.ingest_path("contracts/")
answer, hits = rag.ask("What is the termination notice period?")
print(answer.text, answer.citations)
```

## Tests

```bash
pytest -q
```

Covers chunking, both indexes, fusion, PDF table extraction (including that table cells aren't duplicated as loose text), cited answers, hallucinated-citation stripping, save/load, the evaluation metrics and the API.

## Project layout

```
src/mmrag/
  ingest/        pdf.py (text + tables + images), text.py, captioning.py
  index/         dense.py (FAISS), sparse.py (BM25, Elasticsearch)
  embeddings.py  OpenAI, sentence-transformers, offline hashing
  retrieval.py   reciprocal rank fusion, re-rankers
  generate.py    prompt, cited answers, citation checks
  pipeline.py    ingest → index → retrieve → answer, save/load
  evaluation.py  hit rate@k, MRR
  api.py, cli.py
```

## License

MIT
