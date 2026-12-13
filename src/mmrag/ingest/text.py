from pathlib import Path

from ..documents import Chunk, split_text


def ingest_text(path: str | Path, max_words: int = 180, overlap: int = 40) -> list[Chunk]:
    """Plain text and Markdown files."""
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    return [
        Chunk(id=f"{path.name}:text{i}", doc_id=path.name, text=piece)
        for i, piece in enumerate(split_text(text, max_words, overlap))
    ]
