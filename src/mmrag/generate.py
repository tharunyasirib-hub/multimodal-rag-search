"""Grounded answer generation with numbered citations."""

import os
import re
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from .retrieval import Hit

SYSTEM_PROMPT = (
    "You answer questions using only the numbered sources provided. Cite every claim with the "
    "source number in square brackets, like [2]. Sources may be text, tables in Markdown, or image "
    "descriptions. If the sources do not contain the answer, say you could not find it in the "
    "documents. Never invent facts or citations."
)
NOT_FOUND = "I could not find this in the indexed documents."
_CITE = re.compile(r"\[(\d+)\]")


class LLM(Protocol):
    def chat(self, system: str, user: str) -> str: ...


class OpenAIChat:
    def __init__(
        self,
        model: str = "gpt-4o",
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        temperature: float = 0.0,
    ):
        self.model, self.temperature = model, temperature
        self._client = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key or os.environ['OPENAI_API_KEY']}"},
            timeout=60,
        )

    def chat(self, system: str, user: str) -> str:
        resp = self._client.post(
            "/chat/completions",
            json={
                "model": self.model,
                "temperature": self.temperature,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


class ExtractiveLLM:
    """Offline stand-in: returns the best source's first sentence, cited. For tests and demos."""

    def chat(self, system: str, user: str) -> str:
        match = re.search(r"\[1\] \(.*?\)\n(.+?)(?:\n\n\[2\]|\n\nQuestion:)", user, re.S)
        if not match:
            return NOT_FOUND
        first = re.split(r"(?<=[.!?])\s", match.group(1).strip(), maxsplit=1)[0]
        return f"{first} [1]"


@dataclass
class Answer:
    text: str
    citations: list[dict] = field(default_factory=list)
    grounded: bool = True


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = [f"[{i}] ({h.chunk.citation})\n{h.chunk.text}" for i, h in enumerate(hits, start=1)]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def answer_question(question: str, hits: list[Hit], llm: LLM) -> Answer:
    if not hits:
        return Answer(NOT_FOUND, grounded=False)
    text = llm.chat(SYSTEM_PROMPT, build_prompt(question, hits))
    cited = sorted({int(n) for n in _CITE.findall(text)})
    valid = [n for n in cited if 1 <= n <= len(hits)]
    # Citations to sources that were never shown are hallucinated: strip and flag them.
    for bad in set(cited) - set(valid):
        text = text.replace(f"[{bad}]", "")
    citations = [
        {
            "n": n,
            "chunk_id": hits[n - 1].chunk.id,
            "source": hits[n - 1].chunk.citation,
            "modality": hits[n - 1].chunk.modality,
        }
        for n in valid
    ]
    grounded = bool(valid) or NOT_FOUND.lower()[:20] in text.lower()
    return Answer(text.strip(), citations, grounded)
