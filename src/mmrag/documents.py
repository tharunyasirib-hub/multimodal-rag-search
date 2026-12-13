from dataclasses import asdict, dataclass, field
from typing import Literal

Modality = Literal["text", "table", "image"]


@dataclass
class Chunk:
    """One retrievable unit: a passage of text, a table rendered as Markdown, or an image caption."""

    id: str
    doc_id: str
    text: str
    modality: Modality = "text"
    page: int | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def citation(self) -> str:
        where = f"p.{self.page}" if self.page is not None else ""
        return " ".join(p for p in (self.doc_id, where, f"[{self.modality}]") if p)

    def to_dict(self) -> dict:
        return asdict(self)


def split_text(text: str, max_words: int = 180, overlap: int = 40) -> list[str]:
    """Split on paragraph boundaries first, then by words with overlap for long paragraphs."""
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")
    paragraphs = [p.strip() for p in text.replace("\r", "").split("\n\n") if p.strip()]
    chunks: list[str] = []
    buffer: list[str] = []
    for para in paragraphs:
        words = para.split()
        if len(buffer) + len(words) <= max_words:
            buffer.extend(words)
            continue
        if buffer:
            chunks.append(" ".join(buffer))
            buffer = buffer[-overlap:] if overlap else []
        while len(buffer) + len(words) > max_words:
            room = max_words - len(buffer)
            buffer.extend(words[:room])
            chunks.append(" ".join(buffer))
            words = words[room:]
            buffer = buffer[-overlap:] if overlap else []
        buffer.extend(words)
    if buffer and (not chunks or " ".join(buffer) not in chunks[-1]):
        chunks.append(" ".join(buffer))
    return chunks
