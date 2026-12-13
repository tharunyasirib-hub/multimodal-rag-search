"""Retrieval evaluation: hit rate@k and MRR against labeled questions.

Each line of the JSONL file: {"question": "...", "relevant_doc": "file.pdf", "contains": "phrase"}
A retrieved chunk counts as relevant if it comes from ``relevant_doc`` and (when given)
contains ``contains``. Compare settings (dense only, BM25 only, hybrid) by changing weights.
"""

import json
from pathlib import Path

from .pipeline import RAGPipeline


def _relevant(chunk, case: dict) -> bool:
    if case.get("relevant_doc") and chunk.doc_id != case["relevant_doc"]:
        return False
    phrase = case.get("contains")
    return phrase is None or phrase.lower() in chunk.text.lower()


def evaluate(pipeline: RAGPipeline, questions_path: str | Path, k: int = 5) -> dict:
    cases = [
        json.loads(line) for line in Path(questions_path).read_text().splitlines() if line.strip()
    ]
    hits_at_k, reciprocal_ranks = 0, []
    for case in cases:
        results = pipeline.retrieve(case["question"], top_k=k)
        rank = next((i for i, h in enumerate(results, start=1) if _relevant(h.chunk, case)), None)
        hits_at_k += rank is not None
        reciprocal_ranks.append(1 / rank if rank else 0.0)
    n = max(len(cases), 1)
    return {
        "questions": len(cases),
        f"hit_rate@{k}": round(hits_at_k / n, 3),
        "mrr": round(sum(reciprocal_ranks) / n, 3),
    }
