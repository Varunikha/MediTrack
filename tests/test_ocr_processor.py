"""Unit tests for local CPU OCR and PDF extraction utilities."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from PIL import Image

from utils.ocr_processor import (
    LocalOCRProcessor,
    OCRDependencyError,
    OCRProcessingError,
)


class OCRProcessorTests(unittest.TestCase):
    def test_process_text_and_txt_file_preserves_verbatim_text(self) -> None:
        raw = "Rx:\nMetformin ER 500 mg PO BID\nDr. Maya Lin\n"
        processor = LocalOCRProcessor()

        direct = processor.process_text(raw)
        self.assertEqual(direct.raw_text, raw)
        self.assertEqual(direct.source_type, "text")
        self.assertEqual(direct.ocr_confidence, 1.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            rx_path = Path(tmpdir) / "sample_rx.txt"
            rx_path.write_bytes(raw.encode("utf-8"))
            from_file = processor.process_file(rx_path)
            self.assertEqual(from_file.raw_text, raw)
            self.assertEqual(from_file.source_name, "sample_rx.txt")
            self.assertEqual(from_file.engine, "plain_text")
            self.assertEqual(from_file.ocr_confidence, 1.0)

    def test_process_image_bytes_computes_ocr_confidence_with_engine(self) -> None:
        img = Image.new("RGB", (120, 40), color="white")
        buf = BytesIO()
        img.save(buf, format="PNG")

        fake_detections = [
            ([[0, 0], [100, 0], [100, 20], [0, 20]], "Lisinopril 20 mg", 0.95),
            ([[0, 22], [100, 22], [100, 38], [0, 38]], "Once daily PO", 0.85),
        ]
        processor = LocalOCRProcessor(ocr_engine=lambda _bytes: (fake_detections, 0.05))
        result = processor.process_bytes(buf.getvalue(), filename="rx.png")

        self.assertEqual(result.source_type, "image")
        self.assertEqual(result.engine, "rapidocr")
        self.assertEqual(result.page_count, 1)
        self.assertEqual(result.raw_text, "Lisinopril 20 mg\nOnce daily PO")
        self.assertAlmostEqual(result.ocr_confidence or 0.0, 0.9, places=4)
        self.assertEqual(result.warnings, ())

    def test_process_image_empty_detection_returns_warning_and_zero_confidence(self) -> None:
        img = Image.new("RGB", (60, 30), color="white")
        buf = BytesIO()
        img.save(buf, format="PNG")

        processor = LocalOCRProcessor(ocr_engine=lambda _bytes: (None, 0.02))
        result = processor.process_bytes(buf.getvalue(), filename="blank.jpg")

        self.assertEqual(result.raw_text, "")
        self.assertEqual(result.ocr_confidence, 0.0)
        self.assertTrue(result.warnings)

    def test_process_pdf_embedded_text_and_scanned_fallback(self) -> None:
        try:
            import pymupdf
        except ImportError:
            self.skipTest("pymupdf not installed")

        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Rx: Atorvastatin 40 mg once daily at bedtime")
        pdf_bytes = doc.tobytes()
        doc.close()

        processor = LocalOCRProcessor(
            ocr_engine=lambda _bytes: (
                [([[0, 0], [10, 0], [10, 10], [0, 10]], "Scanned fallback line", 0.88)],
                0.01,
            )
        )
        digital_result = processor.process_bytes(pdf_bytes, filename="digital_rx.pdf")
        self.assertEqual(digital_result.source_type, "pdf")
        self.assertEqual(digital_result.engine, "pymupdf_text")
        self.assertIn("Atorvastatin 40 mg", digital_result.raw_text)
        self.assertEqual(digital_result.ocr_confidence, 1.0)

        # Create a blank/image-only PDF page with no embedded text to test OCR fallback.
        scanned_doc = pymupdf.open()
        scanned_doc.new_page()
        scanned_bytes = scanned_doc.tobytes()
        scanned_doc.close()

        scanned_result = processor.process_bytes(scanned_bytes, filename="scanned_rx.pdf")
        self.assertEqual(scanned_result.engine, "rapidocr")
        self.assertEqual(scanned_result.raw_text, "Scanned fallback line")
        self.assertAlmostEqual(scanned_result.ocr_confidence or 0.0, 0.88, places=4)

    def test_real_rapidocr_engine_extracts_rendered_prescription_image(self) -> None:
        from PIL import ImageDraw, ImageFont

        img = Image.new("RGB", (600, 140), color="white")
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default(size=24)
        draw.text((20, 20), "Metformin ER 500 mg", fill="black", font=font)
        draw.text((20, 65), "Take twice daily", fill="black", font=font)
        buf = BytesIO()
        img.save(buf, format="PNG")

        processor = LocalOCRProcessor()
        result = processor.process_bytes(buf.getvalue(), filename="real_rx.png")
        self.assertEqual(result.source_type, "image")
        self.assertEqual(result.engine, "rapidocr")
        self.assertIsNotNone(result.ocr_confidence)
        self.assertIn("metformin", result.raw_text.lower())

    def test_error_handling_for_invalid_inputs_and_missing_dependencies(self) -> None:
        processor = LocalOCRProcessor()

        with self.assertRaises(OCRProcessingError):
            processor.process_file("does_not_exist.txt")

        with self.assertRaises(OCRProcessingError):
            processor.process_bytes(b"", filename="empty.txt")

        with self.assertRaises(OCRProcessingError):
            processor.process_bytes(b"hello", filename="notes.docx")

        with self.assertRaises(OCRProcessingError):
            processor.process_bytes(b"not-a-valid-png", filename="broken.png")

        with mock.patch(
            "utils.ocr_processor._import_pymupdf",
            side_effect=OCRDependencyError("pymupdf missing"),
        ):
            with self.assertRaises(OCRDependencyError):
                processor.process_bytes(b"%PDF-1.4", filename="sample.pdf")


if __name__ == "__main__":
    unittest.main()
