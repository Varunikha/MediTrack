"""Section-aware and page-preserving text chunker for medical documents."""

from __future__ import annotations

from dataclasses import dataclass
import re

from config import CHUNK_OVERLAP_CHARS, CHUNK_SIZE_CHARS
from utils.document_extractor import ExtractedDocument, ExtractedPage

SECTION_HEADING_RE = re.compile(
    r"^(?:#{1,4}\s+(.+)|([A-Z][A-Z0-9\s/&,\-]{2,55}):?\s*)$"
)
CLINICAL_LABEL_RE = re.compile(
    r"^(Medications?|Prescriptions?|Rx|Assessment(?:\s*&\s*Plan)?|Plan|"
    r"Diagnosis|Impression|Lab\s+Results?|Laboratory\s+Findings?|Follow-?Up|"
    r"Recommendations?|Chief\s+Complaint|History|Vital\s+Signs?|Allergies|"
    r"Consultation\s+Notes?|Discharge\s+Summary|Tests?\s+Recommended)\s*:?\s*(.*)$",
    re.IGNORECASE,
)


@dataclass
class DocumentChunk:
    """Single text chunk retaining document, page, and section provenance."""

    chunk_index: int
    page_number: int
    section_title: str
    chunk_text: str


def _detect_section_heading(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or len(stripped) > 75:
        return None
    clinical_match = CLINICAL_LABEL_RE.match(stripped)
    if clinical_match:
        return clinical_match.group(1).strip().title()
    match = SECTION_HEADING_RE.match(stripped)
    if match:
        heading = (match.group(1) or match.group(2) or "").strip(" :#")
        if 3 <= len(heading) <= 60 and not heading.isdigit():
            return heading.title() if heading.isupper() else heading
    return None


def _split_paragraphs_into_segments(
    text: str, default_section: str = "General"
) -> list[tuple[str, str]]:
    """Group lines into (section_title, paragraph_text) segments."""
    segments: list[tuple[str, str]] = []
    current_section = default_section
    buffer: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if buffer:
                segments.append((current_section, " ".join(buffer)))
                buffer = []
            continue

        heading = _detect_section_heading(line)
        if heading:
            if buffer:
                segments.append((current_section, " ".join(buffer)))
                buffer = []
            current_section = heading
            buffer.append(line)
            continue

        buffer.append(line)

    if buffer:
        segments.append((current_section, " ".join(buffer)))
    return segments


def _split_long_text(
    text: str, chunk_size: int, chunk_overlap: int
) -> list[str]:
    """Split oversized paragraph on sentence/word boundaries with controlled overlap."""
    if len(text) <= chunk_size:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > chunk_size:
            words = sentence.split()
            for word in words:
                candidate = f"{current} {word}".strip()
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    current = word
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            overlap_tail = current[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
            if " " in overlap_tail:
                overlap_tail = overlap_tail.split(" ", 1)[1]
            current = f"{overlap_tail} {sentence}".strip() if overlap_tail else sentence

    if current:
        chunks.append(current)
    return chunks


def chunk_pages(
    pages: list[ExtractedPage],
    chunk_size: int = CHUNK_SIZE_CHARS,
    chunk_overlap: int = CHUNK_OVERLAP_CHARS,
) -> list[DocumentChunk]:
    """Split extracted pages into overlapping chunks with page and section metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    result: list[DocumentChunk] = []
    chunk_idx = 0
    last_section = "General"

    for page in pages:
        page_text = (page.text or "").strip()
        if not page_text:
            continue

        segments = _split_paragraphs_into_segments(page_text, default_section=last_section)
        current_text = ""
        current_section = last_section

        for section, paragraph in segments:
            last_section = section
            if len(paragraph) > chunk_size:
                if current_text:
                    result.append(
                        DocumentChunk(
                            chunk_index=chunk_idx,
                            page_number=page.page_number,
                            section_title=current_section,
                            chunk_text=current_text.strip(),
                        )
                    )
                    chunk_idx += 1
                    current_text = ""
                for sub_chunk in _split_long_text(paragraph, chunk_size, chunk_overlap):
                    result.append(
                        DocumentChunk(
                            chunk_index=chunk_idx,
                            page_number=page.page_number,
                            section_title=section,
                            chunk_text=sub_chunk.strip(),
                        )
                    )
                    chunk_idx += 1
                current_section = section
                continue

            candidate = f"{current_text}\n{paragraph}".strip() if current_text else paragraph
            if len(candidate) <= chunk_size:
                current_text = candidate
                current_section = section if current_text == paragraph else current_section
            else:
                result.append(
                    DocumentChunk(
                        chunk_index=chunk_idx,
                        page_number=page.page_number,
                        section_title=current_section,
                        chunk_text=current_text.strip(),
                    )
                )
                chunk_idx += 1
                overlap_tail = (
                    current_text[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
                )
                if " " in overlap_tail:
                    overlap_tail = overlap_tail.split(" ", 1)[1]
                current_text = (
                    f"{overlap_tail}\n{paragraph}".strip()
                    if overlap_tail and len(overlap_tail) + len(paragraph) + 1 <= chunk_size
                    else paragraph
                )
                current_section = section

        if current_text.strip():
            result.append(
                DocumentChunk(
                    chunk_index=chunk_idx,
                    page_number=page.page_number,
                    section_title=current_section,
                    chunk_text=current_text.strip(),
                )
            )
            chunk_idx += 1

    return result


def chunk_extracted_document(
    document: ExtractedDocument,
    chunk_size: int = CHUNK_SIZE_CHARS,
    chunk_overlap: int = CHUNK_OVERLAP_CHARS,
) -> list[DocumentChunk]:
    """Convenience wrapper to chunk an ExtractedDocument."""
    return chunk_pages(
        document.pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
