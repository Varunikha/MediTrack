"""Page-preserving document text extraction reusing LocalOCRProcessor and optional DOCX."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path

from utils.ocr_processor import (
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_PDF_EXTENSIONS,
    SUPPORTED_TEXT_EXTENSIONS,
    LocalOCRProcessor,
)

SUPPORTED_MEMORY_EXTENSIONS: frozenset[str] = (
    SUPPORTED_PDF_EXTENSIONS
    | SUPPORTED_IMAGE_EXTENSIONS
    | SUPPORTED_TEXT_EXTENSIONS
    | frozenset({".docx", ".csv", ".json"})
)


@dataclass
class ExtractedPage:
    """Extracted text content for a single logical page or document section."""

    page_number: int
    text: str
    method: str = "text"


@dataclass
class ExtractedDocument:
    """Normalized extraction result returned across PDF, DOCX, image, and text formats."""

    filename: str
    file_hash: str
    page_count: int
    pages: list[ExtractedPage] = field(default_factory=list)
    extraction_method: str = "unknown"

    @property
    def full_text(self) -> str:
        return "\n\n".join(
            f"[Page {p.page_number}]\n{p.text.strip()}"
            for p in self.pages
            if p.text and p.text.strip()
        )


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hash for per-patient document deduplication."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _extract_docx(file_path: Path) -> tuple[list[ExtractedPage], str]:
    """Extract text paragraphs and tables from a Word (.docx) document."""
    try:
        from docx import Document
    except ImportError as exc:
        raise ImportError(
            "python-docx is required to extract .docx files. Install with `pip install python-docx`."
        ) from exc

    doc = Document(str(file_path))
    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            style_name = (para.style.name or "").lower() if para.style else ""
            if "heading" in style_name:
                parts.append(f"\n## {para.text.strip()}")
            else:
                parts.append(para.text.strip())
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    content = "\n".join(parts).strip()
    return [ExtractedPage(page_number=1, text=content, method="python-docx")], "python-docx"


def extract_document(
    file_path: Path | str,
    *,
    ocr_processor: LocalOCRProcessor | None = None,
) -> ExtractedDocument:
    """Extract page-preserving text reusing MediTrack's LocalOCRProcessor."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_MEMORY_EXTENSIONS:
        raise ValueError(
            f"Unsupported document format '{suffix}'. Supported: {sorted(SUPPORTED_MEMORY_EXTENSIONS)}"
        )

    file_hash = compute_file_hash(path)

    if suffix == ".docx":
        pages, method = _extract_docx(path)
        return ExtractedDocument(
            filename=path.name,
            file_hash=file_hash,
            page_count=max(1, len(pages)),
            pages=pages,
            extraction_method=method,
        )

    if suffix in {".csv", ".json"}:
        content = path.read_text(encoding="utf-8", errors="replace").strip()
        pages = [ExtractedPage(page_number=1, text=content, method="plain_text")]
        return ExtractedDocument(
            filename=path.name,
            file_hash=file_hash,
            page_count=1,
            pages=pages,
            extraction_method="plain_text",
        )

    processor = ocr_processor if ocr_processor is not None else LocalOCRProcessor()
    ocr_result = processor.process_file(path)
    page_texts = ocr_result.page_texts or (ocr_result.raw_text,)
    pages = [
        ExtractedPage(
            page_number=idx,
            text=page_text.strip(),
            method=ocr_result.engine,
        )
        for idx, page_text in enumerate(page_texts, start=1)
        if page_text and page_text.strip()
    ]
    return ExtractedDocument(
        filename=path.name,
        file_hash=file_hash,
        page_count=max(1, ocr_result.page_count),
        pages=pages,
        extraction_method=ocr_result.engine,
    )
