"""Multi-modal retrieval-augmented generation over PDFs, tables and images."""

from .documents import Chunk
from .pipeline import RAGPipeline

__all__ = ["Chunk", "RAGPipeline"]
__version__ = "0.1.0"
