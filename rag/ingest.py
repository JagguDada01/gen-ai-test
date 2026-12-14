"""PDF ingestion and overlapping text chunking."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import List

from pypdf import PdfReader


@dataclass(frozen=True)
class DocumentChunk:
    """Single chunk extracted from a PDF page with provenance metadata."""

    chunk_id: str
    text: str
    page: int
    chunk_index: int
    source: str


def _normalize_page_text(raw_text: str) -> str:
    """Clean extracted PDF text while preserving line and paragraph structure."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.splitlines()]
    cleaned = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _find_split_point(text: str, start: int, max_end: int) -> int:
    """Choose a natural split boundary (newline or space) near max_end."""
    if max_end >= len(text):
        return len(text)
    min_split = start + max(1, (max_end - start) // 2)
    for sep in ("\n\n", "\n", ". ", " "):
        pos = text.rfind(sep, min_split, max_end)
        if pos != -1:
            return pos + len(sep)
    return max_end


def chunk_text(text: str, chunk_size: int = 700, chunk_overlap: int = 180) -> List[str]:
    """Split text into overlapping chunks respecting natural boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = _find_split_point(text, start, min(start + chunk_size, len(text)))
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        next_start = max(start + 1, end - chunk_overlap)
        start = next_start
    return chunks


def load_and_chunk_pdf(
    pdf_path: Path,
    chunk_size: int = 700,
    chunk_overlap: int = 180,
) -> List[DocumentChunk]:
    """Load every page of the PDF and split it into overlapping chunks."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Assigned PDF not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    all_chunks: List[DocumentChunk] = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = _normalize_page_text(page.extract_text() or "")
        if not text:
            continue
        page_chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for idx, piece in enumerate(page_chunks, start=1):
            all_chunks.append(
                DocumentChunk(
                    chunk_id=f"page_{page_num}_chunk_{idx}",
                    text=piece,
                    page=page_num,
                    chunk_index=idx,
                    source=pdf_path.name,
                )
            )
    return all_chunks
