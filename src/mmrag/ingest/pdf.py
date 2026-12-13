"""PDF ingestion: page text, tables (as Markdown) and embedded images (as captions)."""

import logging
from pathlib import Path

import pdfplumber
from pypdf import PdfReader

from ..documents import Chunk, split_text
from .captioning import Captioner, NoCaptioner

log = logging.getLogger(__name__)


def table_to_markdown(rows: list[list[str | None]]) -> str | None:
    rows = [[(c or "").replace("\n", " ").strip() for c in row] for row in rows if row]
    rows = [r for r in rows if any(r)]
    if len(rows) < 2:
        return None
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    header, body = rows[0], rows[1:]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def ingest_pdf(
    path: str | Path,
    captioner: Captioner | None = None,
    max_words: int = 180,
    overlap: int = 40,
) -> list[Chunk]:
    path = Path(path)
    doc_id = path.name
    captioner = captioner or NoCaptioner()
    chunks: list[Chunk] = []

    with pdfplumber.open(path) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            # Tables first, so their cells are not also indexed as loose text.
            tables = page.find_tables()
            text_page = page
            for t_idx, table in enumerate(tables):
                md = table_to_markdown(table.extract())
                if md:
                    chunks.append(
                        Chunk(
                            id=f"{doc_id}:p{page_no}:table{t_idx}",
                            doc_id=doc_id,
                            text=md,
                            modality="table",
                            page=page_no,
                        )
                    )
                text_page = text_page.outside_bbox(table.bbox)
            text = text_page.extract_text() or ""
            for c_idx, piece in enumerate(split_text(text, max_words, overlap)):
                chunks.append(
                    Chunk(
                        id=f"{doc_id}:p{page_no}:text{c_idx}",
                        doc_id=doc_id,
                        text=piece,
                        modality="text",
                        page=page_no,
                    )
                )

    if not isinstance(captioner, NoCaptioner):
        reader = PdfReader(path)
        for page_no, page in enumerate(reader.pages, start=1):
            for i_idx, image in enumerate(page.images):
                try:
                    caption = captioner.caption(
                        image.data, mime=f"image/{image.name.split('.')[-1]}"
                    )
                except Exception:  # one bad image should not stop the document
                    log.exception("captioning failed", extra={"doc": doc_id, "page": page_no})
                    continue
                if caption:
                    chunks.append(
                        Chunk(
                            id=f"{doc_id}:p{page_no}:image{i_idx}",
                            doc_id=doc_id,
                            text=caption,
                            modality="image",
                            page=page_no,
                            metadata={"image_name": image.name},
                        )
                    )
    log.info("ingested pdf", extra={"doc": doc_id, "chunks": len(chunks)})
    return chunks
