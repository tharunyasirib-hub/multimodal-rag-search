"""Command line: build an index from a folder, then ask questions against it.

mmrag ingest sample_docs/ --index .index
mmrag ask "What is the refund window?" --index .index
mmrag eval eval/questions.jsonl --docs sample_docs/
"""

import argparse
import json

from .api import build_pipeline
from .pipeline import RAGPipeline


def _cmd_ingest(args):
    pipe = build_pipeline()
    added = pipe.ingest_path(args.path)
    pipe.save(args.index)
    print(f"indexed {added} chunks into {args.index}")


def _cmd_ask(args):
    base = build_pipeline()
    pipe = RAGPipeline.load(args.index, embedder=base.embedder, llm=base.llm)
    answer, hits = pipe.ask(args.question, args.top_k)
    print(answer.text, "\n")
    for i, h in enumerate(hits, start=1):
        print(f"[{i}] {h.chunk.citation}  score={h.score:.4f}")


def _cmd_eval(args):
    from .evaluation import evaluate

    pipe = build_pipeline()
    pipe.ingest_path(args.docs)
    print(json.dumps(evaluate(pipe, args.questions, k=args.k), indent=2))


def main():
    parser = argparse.ArgumentParser(prog="mmrag")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("ingest", help="index a file or folder")
    p.add_argument("path")
    p.add_argument("--index", default=".index")
    p.set_defaults(func=_cmd_ingest)

    p = sub.add_parser("ask", help="ask a question")
    p.add_argument("question")
    p.add_argument("--index", default=".index")
    p.add_argument("--top-k", type=int, default=5)
    p.set_defaults(func=_cmd_ask)

    p = sub.add_parser("eval", help="retrieval metrics on a labeled question set")
    p.add_argument("questions")
    p.add_argument("--docs", required=True)
    p.add_argument("--k", type=int, default=5)
    p.set_defaults(func=_cmd_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
