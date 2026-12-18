"""Local CPU-based OCR and PDF text extraction utilities for MediTrack."""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Sequence

from PIL import Image, UnidentifiedImageError

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
)
SUPPORTED_TEXT_EXTENSIONS: frozenset[str] = frozenset({".txt", ".md"})
SUPPORTED_PDF_EXTENSIONS: frozenset[str] = frozenset({".pdf"})
SUPPORTED_EXTENSIONS: frozenset[str] = (
    SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_TEXT_EXTENSIONS | SUPPORTED_PDF_EXTENSIONS
)


class OCRError(Exception):
    """Base exception for local OCR and document text extraction failures."""


class OCRDependencyError(OCRError):
    """Raised when a required local OCR or PDF library is not installed."""


class OCRProcessingError(OCRError):
    """Raised when an input document cannot be read or contains unsupported format."""


@dataclass(frozen=True)
class OCRResult:
    """Extracted text and local OCR metadata preserved for auditability."""

    raw_text: str
    source_type: str
    page_count: int
    engine: str
    ocr_confidence: float | None
    page_texts: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)
    source_name: str = ""


def _import_pymupdf() -> Any:
    try:
        import pymupdf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise OCRDependencyError(
            "PyMuPDF ('pymupdf') is required to read PDF documents locally. "
            "Install it with `pip install pymupdf`."
        ) from exc
    return pymupdf


def _create_rapidocr_engine() -> Any:
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]
    except ImportError as exc:
        raise OCRDependencyError(
            "RapidOCR ('rapidocr-onnxruntime') is required for local CPU OCR. "
            "Install it with `pip install rapidocr-onnxruntime`."
        ) from exc
    return RapidOCR()


class LocalOCRProcessor:
    """Extracts text from text, image, and PDF prescriptions using local CPU tools."""

    def __init__(
        self,
        *,
        ocr_engine: Callable[[Any], Any] | None = None,
    ) -> None:
        self._ocr_engine = ocr_engine

    def _get_ocr_engine(self) -> Callable[[Any], Any]:
        if self._ocr_engine is None:
            self._ocr_engine = _create_rapidocr_engine()
        return self._ocr_engine

    def process_file(self, file_path: Path | str) -> OCRResult:
        """Read a prescription file from disk and extract its raw text."""
        path = Path(file_path)
        if not path.is_file():
            raise OCRProcessingError(f"Prescription file does not exist: {path}")

        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise OCRProcessingError(
                f"Unsupported file type '{suffix or '<none>'}'. "
                f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
            )

        data = path.read_bytes()
        return self.process_bytes(data, filename=path.name)

    def process_bytes(self, data: bytes, *, filename: str) -> OCRResult:
        """Extract text from raw file bytes based on the filename extension."""
        if not data:
            raise OCRProcessingError(f"Input file '{filename}' is empty.")

        suffix = Path(filename).suffix.lower()
        if suffix in SUPPORTED_TEXT_EXTENSIONS:
            return self._extract_plain_text(data, filename=filename)
        if suffix in SUPPORTED_IMAGE_EXTENSIONS:
            return self._extract_image_text(data, filename=filename)
        if suffix in SUPPORTED_PDF_EXTENSIONS:
            return self._extract_pdf_text(data, filename=filename)

        raise OCRProcessingError(
            f"Unsupported file extension '{suffix or '<none>'}' for '{filename}'."
        )

    def process_text(self, text: str, *, source_name: str = "direct_text") -> OCRResult:
        """Wrap raw prescription text into an ``OCRResult`` without altering it."""
        if not isinstance(text, str) or not text.strip():
            raise OCRProcessingError("Prescription text input must be non-empty.")
        return OCRResult(
            raw_text=text,
            source_type="text",
            page_count=1,
            engine="direct_text",
            ocr_confidence=1.0,
            page_texts=(text,),
            warnings=(),
            source_name=source_name,
        )

    def _extract_plain_text(self, data: bytes, *, filename: str) -> OCRResult:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = data.decode("latin-1", errors="replace")

        if not text.strip():
            raise OCRProcessingError(f"Text file '{filename}' contains no readable text.")

        return OCRResult(
            raw_text=text,
            source_type="text",
            page_count=1,
            engine="plain_text",
            ocr_confidence=1.0,
            page_texts=(text,),
            warnings=(),
            source_name=filename,
        )

    def _extract_image_text(self, data: bytes, *, filename: str) -> OCRResult:
        try:
            with Image.open(BytesIO(data)) as img:
                normalized = img.convert("RGB")
                buf = BytesIO()
                normalized.save(buf, format="PNG")
                png_bytes = buf.getvalue()
        except (UnidentifiedImageError, OSError) as exc:
            raise OCRProcessingError(
                f"Failed to decode image '{filename}': {exc}"
            ) from exc

        text, scores = self._run_ocr_on_image_bytes(png_bytes)
        warnings: list[str] = []
        if not text.strip():
            warnings.append("OCR detected no readable text in the uploaded image.")

        avg_conf = round(sum(scores) / len(scores), 4) if scores else 0.0
        return OCRResult(
            raw_text=text,
            source_type="image",
            page_count=1,
            engine="rapidocr",
            ocr_confidence=avg_conf,
            page_texts=(text,),
            warnings=tuple(warnings),
            source_name=filename,
        )

    def _extract_pdf_text(self, data: bytes, *, filename: str) -> OCRResult:
        fitz = _import_pymupdf()
        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise OCRProcessingError(f"Failed to open PDF '{filename}': {exc}") from exc

        page_texts: list[str] = []
        scores: list[float] = []
        used_embedded = False
        used_ocr = False
        warnings: list[str] = []

        try:
            if doc.page_count == 0:
                raise OCRProcessingError(f"PDF '{filename}' contains 0 pages.")

            for page_index in range(doc.page_count):
                page = doc.load_page(page_index)
                embedded = (page.get_text("text") or "").strip()
                if embedded:
                    used_embedded = True
                    page_texts.append(embedded)
                    scores.append(1.0)
                else:
                    used_ocr = True
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                    ocr_text, page_scores = self._run_ocr_on_image_bytes(pix.tobytes("png"))
                    page_texts.append(ocr_text)
                    scores.extend(page_scores)
        finally:
            doc.close()

        combined = "\n\n".join(part for part in page_texts if part.strip())
        if not combined.strip():
            warnings.append("PDF extraction yielded no readable text.")

        if used_embedded and used_ocr:
            engine = "pymupdf+rapidocr"
        elif used_ocr:
            engine = "rapidocr"
        else:
            engine = "pymupdf_text"

        avg_conf = round(sum(scores) / len(scores), 4) if scores else 0.0
        return OCRResult(
            raw_text=combined,
            source_type="pdf",
            page_count=len(page_texts),
            engine=engine,
            ocr_confidence=avg_conf,
            page_texts=tuple(page_texts),
            warnings=tuple(warnings),
            source_name=filename,
        )

    def _run_ocr_on_image_bytes(self, image_bytes: bytes) -> tuple[str, list[float]]:
        engine = self._get_ocr_engine()
        try:
            raw_output = engine(image_bytes)
        except OCRError:
            raise
        except Exception as exc:
            raise OCRProcessingError(f"Local OCR engine failed: {exc}") from exc

        detections: Any = raw_output[0] if isinstance(raw_output, tuple) else raw_output
        if not detections:
            return "", []

        lines: list[str] = []
        scores: list[float] = []
        for item in detections:
            if isinstance(item, Sequence) and len(item) >= 3:
                text_part = str(item[1]).strip()
                if text_part:
                    lines.append(text_part)
                try:
                    score_val = float(item[2])
                    scores.append(max(0.0, min(1.0, score_val)))
                except (TypeError, ValueError):
                    pass
        return "\n".join(lines), scores
