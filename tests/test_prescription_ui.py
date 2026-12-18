"""Tests for Streamlit Prescription Intelligence upload, verification, and persistence UI."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from PIL import Image
import pymupdf
from streamlit.testing.v1 import AppTest

from agents.prescription_agent import (
    PrescriptionAnalysisResult,
    ReviewWarning,
    VerifiedMedicationInput,
)
from config import load_config
from database import (
    fetch_agent_activity_logs,
    fetch_medical_documents,
    fetch_medications,
    fetch_primary_patient,
    initialize_database,
)
from ollama_client import OllamaConnectionError
from services import (
    MAX_PRESCRIPTION_UPLOAD_BYTES,
    DuplicateSubmissionError,
    UploadValidationError,
    analyze_prescription_upload,
    load_dashboard_snapshot,
    render_pdf_preview_png,
    save_approved_medications_safe,
    validate_prescription_upload,
)
from utils.prescription_parser import ExtractedMedication


def _make_png_bytes() -> bytes:
    img = Image.new("RGB", (240, 80), color="white")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_pdf_bytes(text: str = "Rx: Rosuvastatin 10 mg PO QHS") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _build_prescription_test_script(
    *,
    db_path: str,
    uploads_dir: str,
    uploaded_filename: str | None = None,
    uploaded_bytes: bytes | None = None,
) -> str:
    return f"""
import streamlit as st
from config import load_config
from services import load_dashboard_snapshot
from ui_theme import inject_theme
from views import render_prescription_intelligence_page

inject_theme()
cfg = load_config()
snap = load_dashboard_snapshot(db_path={db_path!r})
if {uploaded_bytes is not None} and "rx_agent_state" not in st.session_state:
    pass
render_prescription_intelligence_page(
    snap,
    cfg,
    db_path={db_path!r},
    uploads_dir={uploads_dir!r},
)
"""


class PrescriptionUploadAndServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_rx_ui.db"
        self.uploads_dir = Path(self._tmpdir.name) / "uploads"
        initialize_database(self.db_path, seed_if_empty=True)
        patient = fetch_primary_patient(db_path=self.db_path)
        assert patient is not None
        self.patient_id = int(patient["id"])

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_upload_validation_and_pdf_preview(self) -> None:
        png_bytes = _make_png_bytes()
        pdf_bytes = _make_pdf_bytes()

        self.assertEqual(validate_prescription_upload("rx.png", png_bytes), ".png")
        self.assertEqual(validate_prescription_upload("rx.pdf", pdf_bytes), ".pdf")
        self.assertEqual(validate_prescription_upload("rx.jpg", b"\xff\xd8\xff\xe0test"), ".jpg")
        self.assertEqual(validate_prescription_upload("rx.jpeg", b"\xff\xd8\xff\xe0test"), ".jpeg")

        preview_png, page_count = render_pdf_preview_png(pdf_bytes)
        self.assertEqual(page_count, 1)
        self.assertTrue(preview_png.startswith(b"\x89PNG\r\n\x1a\n"))

        with self.assertRaises(UploadValidationError):
            validate_prescription_upload("rx.txt", b"hello")
        with self.assertRaises(UploadValidationError):
            validate_prescription_upload("rx.png", b"")
        with self.assertRaises(UploadValidationError):
            validate_prescription_upload("rx.png", b"fake-not-png")
        with self.assertRaises(UploadValidationError):
            validate_prescription_upload("rx.pdf", b"not-pdf")
        with self.assertRaises(UploadValidationError):
            validate_prescription_upload(
                "huge.png",
                b"\x89PNG\r\n\x1a\n" + b"0" * MAX_PRESCRIPTION_UPLOAD_BYTES,
            )

    def test_duplicate_submission_prevention_and_document_preservation(self) -> None:
        png_bytes = _make_png_bytes()
        analysis = PrescriptionAnalysisResult(
            patient_id=self.patient_id,
            patient_name="Eleanor Vance",
            raw_ocr_text="Rx: Rosuvastatin 10 mg PO QHS",
            ocr_source_type="image",
            ocr_engine="rapidocr",
            ocr_confidence=0.91,
            llm_confidence=0.94,
            model_used="qwen3:4b",
            used_backup=False,
            latency_ms=420,
            medications=(
                ExtractedMedication(
                    medication_name="Rosuvastatin",
                    dosage="10 mg",
                    frequency="Once daily at bedtime",
                    route="Oral",
                    prescriber="Dr. Arjun Patel",
                    indication="Hyperlipidemia",
                    start_date="2026-12-14",
                    end_date=None,
                    next_refill_date="2027-01-14",
                    notes="Take at bedtime",
                ),
            ),
            document_date="2026-12-14",
            source_provider="Heart Clinic",
            warnings=(),
            global_ambiguities=(),
            ocr_warnings=(),
        )

        # Trying to save an existing demo medication (Metformin ER 500 mg Twice daily with meals) is blocked.
        with self.assertRaises(DuplicateSubmissionError):
            save_approved_medications_safe(
                patient_id=self.patient_id,
                approved_medications=[
                    VerifiedMedicationInput(
                        medication_name="Metformin ER",
                        dosage="500 mg",
                        frequency="Twice daily with meals",
                        route="Oral",
                        verified=True,
                    )
                ],
                analysis_result=analysis,
                uploaded_filename="dup.png",
                uploaded_bytes=png_bytes,
                uploads_dir=self.uploads_dir,
                db_path=self.db_path,
            )

        save_res = save_approved_medications_safe(
            patient_id=self.patient_id,
            approved_medications=[
                VerifiedMedicationInput(
                    medication_name="Rosuvastatin",
                    dosage="10 mg",
                    frequency="Once daily at bedtime",
                    route="Oral",
                    verified=True,
                    prescriber="Dr. Arjun Patel",
                    indication="Hyperlipidemia",
                    start_date="2026-12-14",
                    notes="Take at bedtime",
                )
            ],
            analysis_result=analysis,
            uploaded_filename="rosuvastatin.png",
            uploaded_bytes=png_bytes,
            uploads_dir=self.uploads_dir,
            db_path=self.db_path,
        )
        self.assertEqual(len(save_res.saved_medication_ids), 1)
        self.assertIsNotNone(save_res.saved_document_id)

        preserved_files = list(self.uploads_dir.glob("*rosuvastatin.png"))
        self.assertEqual(len(preserved_files), 1)
        self.assertEqual(preserved_files[0].read_bytes(), png_bytes)

        # Resubmitting the exact same verified medication is rejected as duplicate.
        with self.assertRaises(DuplicateSubmissionError):
            save_approved_medications_safe(
                patient_id=self.patient_id,
                approved_medications=[
                    VerifiedMedicationInput(
                        medication_name="Rosuvastatin",
                        dosage="10 mg",
                        frequency="Once daily at bedtime",
                        route="Oral",
                        verified=True,
                    )
                ],
                analysis_result=analysis,
                uploaded_filename="rosuvastatin.png",
                uploaded_bytes=png_bytes,
                uploads_dir=self.uploads_dir,
                db_path=self.db_path,
            )

    def test_streamlit_verification_ui_editing_approval_rejection_and_persistence(self) -> None:
        pdf_bytes = _make_pdf_bytes("Rx 1: Amoxicillin 500 mg\nRx 2: Rosuvastatin 10 mg PO QHS")
        mock_result = PrescriptionAnalysisResult(
            patient_id=self.patient_id,
            patient_name="Eleanor Vance",
            raw_ocr_text="Rx 1: Amoxicillin 500 mg\nRx 2: Rosuvastatin 10 mg PO QHS",
            ocr_source_type="pdf",
            ocr_engine="pymupdf_text",
            ocr_confidence=1.0,
            llm_confidence=0.89,
            model_used="qwen3:4b",
            used_backup=False,
            latency_ms=510,
            medications=(
                ExtractedMedication(
                    medication_name="Amoxicillin",
                    dosage="500 mg",
                    frequency=None,
                    route="Oral",
                    prescriber="Dr. Maya Lin",
                    indication=None,
                    start_date=None,
                    end_date="7 days",
                    next_refill_date=None,
                    notes="Finish full course",
                    missing_fields=("frequency", "start_date"),
                    ambiguities=("Frequency not printed clearly",),
                    llm_confidence=0.78,
                ),
                ExtractedMedication(
                    medication_name="Rosuvastatin",
                    dosage="10 mg",
                    frequency="Once daily at bedtime",
                    route="Oral",
                    prescriber="Dr. Arjun Patel",
                    indication="Hyperlipidemia",
                    start_date="2026-12-14",
                    end_date=None,
                    next_refill_date="2027-01-14",
                    notes="Take with or without food",
                    missing_fields=(),
                    ambiguities=(),
                    llm_confidence=0.95,
                ),
            ),
            document_date="2026-12-14",
            source_provider="Metro Clinic",
            warnings=(
                ReviewWarning(
                    warning_type="allergy",
                    severity="high",
                    medication_name="Amoxicillin",
                    matched_against="penicillin",
                    message="Potential allergy warning for Amoxicillin (Penicillin class).",
                ),
                ReviewWarning(
                    warning_type="duplicate",
                    severity="medium",
                    medication_name="Metformin ER",
                    matched_against="Metformin ER",
                    message="Sample duplicate warning display check.",
                ),
            ),
            global_ambiguities=(),
            ocr_warnings=(),
        )

        script = _build_prescription_test_script(
            db_path=str(self.db_path),
            uploads_dir=str(self.uploads_dir),
        )
        at = AppTest.from_string(script, default_timeout=15)
        at.run()
        self.assertFalse(at.exception)

        # Inject an analyzed upload into session state (simulating completed Qwen3:4B extraction).
        at.session_state["rx_agent_state"] = {
            "upload_hash": "abc123hash",
            "filename": "rx_sample.pdf",
            "file_bytes": pdf_bytes,
            "result": mock_result,
        }
        at.run()
        self.assertFalse(at.exception)

        # Verify results, OCR/LLM confidence, and raw OCR text are rendered, and defaults are Pending Review.
        text_area_values = [ta.value for ta in at.text_area]
        self.assertTrue(any("Amoxicillin 500 mg" in v for v in text_area_values))
        decisions = [r.value for r in at.radio]
        self.assertEqual(decisions, ["Pending Review", "Pending Review"])

        # Reject Entry #1 (Amoxicillin allergy warning), Edit & Approve Entry #2 (Rosuvastatin).
        at.radio[0].set_value("Reject")
        at.text_input(key="rx_abc123hash_1_dosage").set_value("20 mg")
        at.text_input(key="rx_abc123hash_1_notes").set_value("Verified 20 mg evening dose")
        at.radio[1].set_value("Approve")
        at.button(key="rx_save_btn").click().run()
        self.assertFalse(at.exception)

        meds = fetch_medications(self.patient_id, db_path=self.db_path)
        med_names = [m["medication_name"] for m in meds]
        self.assertIn("Rosuvastatin", med_names)
        self.assertNotIn("Amoxicillin", med_names)

        rosu = next(m for m in meds if m["medication_name"] == "Rosuvastatin")
        self.assertEqual(rosu["dosage"], "20 mg")
        self.assertEqual(rosu["notes"], "Verified 20 mg evening dose")

        docs = fetch_medical_documents(self.patient_id, db_path=self.db_path)
        self.assertTrue(any(d["title"] == "Uploaded Prescription: rx_sample.pdf" for d in docs))
        logs = fetch_agent_activity_logs(self.patient_id, db_path=self.db_path)
        self.assertEqual(logs[0]["action"], "Save verified medications")

        # Save button is disabled after saving to prevent duplicate submission.
        self.assertTrue(at.button(key="rx_save_btn").disabled)

    def test_analyze_prescription_upload_surfaces_ollama_error_cleanly(self) -> None:
        pdf_bytes = _make_pdf_bytes("Rx: Atorvastatin 40 mg PO QHS")
        with mock.patch(
            "agents.prescription_agent.PrescriptionParser.parse",
            side_effect=OllamaConnectionError("Cannot connect to http://localhost:11434/api/chat"),
        ):
            with self.assertRaises(OllamaConnectionError):
                analyze_prescription_upload(
                    patient_id=self.patient_id,
                    filename="sample.pdf",
                    file_bytes=pdf_bytes,
                    db_path=self.db_path,
                )

        logs = fetch_agent_activity_logs(self.patient_id, db_path=self.db_path)
        self.assertEqual(logs[0]["status"], "error")
        self.assertEqual(logs[0]["agent_id"], "agent_1")


if __name__ == "__main__":
    unittest.main()
