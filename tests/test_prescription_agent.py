"""Unit and integration tests for Agent 1 (Prescription Intelligence Agent)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import urllib.error
import urllib.request

from agents.prescription_agent import (
    AGENT_ID,
    PrescriptionIntelligenceAgent,
    PrescriptionVerificationError,
    VerifiedMedicationInput,
)
from database import (
    fetch_agent_activity_logs,
    fetch_medical_documents,
    fetch_medications,
    fetch_primary_patient,
    initialize_database,
)
from utils.ocr_processor import LocalOCRProcessor
from utils.prescription_parser import PrescriptionParser


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class PrescriptionAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_meditrack_agent1.db"
        initialize_database(self.db_path, seed_if_empty=True)
        patient = fetch_primary_patient(db_path=self.db_path)
        assert patient is not None
        self.patient_id = int(patient["id"])

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_agent_reuses_qwen3_4b_client_with_no_auto_backup(self) -> None:
        agent = PrescriptionIntelligenceAgent(db_path=self.db_path)
        self.assertEqual(agent.client.model, "qwen3:4b")
        self.assertEqual(agent.client.endpoint, "http://localhost:11434/api/chat")
        self.assertFalse(agent.client.allow_backup_fallback)

    def test_parser_allows_nulls_for_missing_fields_and_flags_ambiguities(self) -> None:
        captured: dict[str, object] = {}

        def fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeHTTPResponse(
                {
                    "model": "qwen3:4b",
                    "done": True,
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "medications": [
                                    {
                                        "medication_name": "Amoxicillin",
                                        "dosage": None,
                                        "frequency": "Three times daily",
                                        "route": "Oral",
                                        "prescriber": None,
                                        "indication": None,
                                        "start_date": None,
                                        "end_date": None,
                                        "next_refill_date": None,
                                        "notes": "Take until finished",
                                        "ambiguities": ["Dosage strength is illegible on scan"],
                                        "confidence": 0.62,
                                    }
                                ],
                                "document_date": None,
                                "source_provider": "Corner Pharmacy",
                                "global_ambiguities": ["Date stamped partially cropped"],
                                "llm_confidence": 0.65,
                            }
                        ),
                    },
                }
            )

        parser = PrescriptionParser()
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            parsed = parser.parse("Amoxicillin ??? TID PO")

        body = captured["body"]
        assert isinstance(body, dict)
        self.assertEqual(body["model"], "qwen3:4b")
        self.assertEqual(len(parsed.medications), 1)
        med = parsed.medications[0]
        self.assertEqual(med.medication_name, "Amoxicillin")
        self.assertIsNone(med.dosage)
        self.assertIsNone(med.prescriber)
        self.assertIn("dosage", med.missing_fields)
        self.assertIn("prescriber", med.missing_fields)
        self.assertIn("start_date", med.missing_fields)
        self.assertEqual(med.ambiguities, ("Dosage strength is illegible on scan",))
        self.assertAlmostEqual(med.llm_confidence or 0.0, 0.62, places=4)
        self.assertTrue(med.requires_verification)

    def test_analyze_detects_allergy_and_duplicate_warnings_without_saving_meds(self) -> None:
        raw_rx = "Rx 1: Amoxicillin 500 mg PO TID\nRx 2: Metformin ER 500 mg PO BID"
        initial_med_count = len(fetch_medications(self.patient_id, db_path=self.db_path))

        def fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
            return _FakeHTTPResponse(
                {
                    "model": "qwen3:4b",
                    "done": True,
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "medications": [
                                    {
                                        "medication_name": "Amoxicillin",
                                        "dosage": "500 mg",
                                        "frequency": "Three times daily",
                                        "route": "Oral",
                                        "prescriber": "Dr. Maya Lin",
                                        "indication": None,
                                        "start_date": "2026-12-14",
                                        "end_date": None,
                                        "next_refill_date": None,
                                        "notes": None,
                                        "ambiguities": [],
                                        "confidence": 0.91,
                                    },
                                    {
                                        "medication_name": "Metformin ER",
                                        "dosage": "500 mg",
                                        "frequency": "Twice daily",
                                        "route": "Oral",
                                        "prescriber": "Dr. Maya Lin",
                                        "indication": "Type 2 Diabetes",
                                        "start_date": "2026-12-14",
                                        "end_date": None,
                                        "next_refill_date": None,
                                        "notes": None,
                                        "ambiguities": [],
                                        "confidence": 0.94,
                                    },
                                ],
                                "document_date": "2026-12-14",
                                "source_provider": "City Care Clinic",
                                "global_ambiguities": [],
                                "llm_confidence": 0.92,
                            }
                        ),
                    },
                }
            )

        fake_ocr = LocalOCRProcessor(
            ocr_engine=lambda _b: (
                [([[0, 0], [10, 0], [10, 10], [0, 10]], raw_rx, 0.87)],
                0.01,
            )
        )
        agent = PrescriptionIntelligenceAgent(db_path=self.db_path, ocr_processor=fake_ocr)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = agent.analyze_document(raw_text=raw_rx, patient_id=self.patient_id)

        self.assertEqual(result.raw_ocr_text, raw_rx)
        self.assertEqual(result.ocr_confidence, 1.0)
        self.assertAlmostEqual(result.llm_confidence or 0.0, 0.92, places=4)
        self.assertTrue(result.requires_human_verification)

        warning_types = {w.warning_type for w in result.warnings}
        self.assertIn("allergy", warning_types)
        self.assertIn("duplicate", warning_types)

        # Unverified extraction must NOT auto-insert into medications.
        after_med_count = len(fetch_medications(self.patient_id, db_path=self.db_path))
        self.assertEqual(after_med_count, initial_med_count)

        # Agent activity must be logged in SQLite.
        logs = fetch_agent_activity_logs(self.patient_id, db_path=self.db_path)
        latest = logs[0]
        self.assertEqual(latest["agent_id"], AGENT_ID)
        self.assertEqual(latest["model_name"], "qwen3:4b")
        self.assertEqual(latest["status"], "warning")
        payload = json.loads(latest["structured_payload"])
        self.assertEqual(payload["raw_ocr_text"], raw_rx)
        self.assertEqual(payload["ocr_confidence"], 1.0)
        self.assertAlmostEqual(payload["llm_confidence"], 0.92, places=4)

    def test_human_verification_required_before_saving_to_sqlite(self) -> None:
        agent = PrescriptionIntelligenceAgent(db_path=self.db_path)

        with self.assertRaises(PrescriptionVerificationError):
            agent.save_verified_medications(
                patient_id=self.patient_id,
                verified_medications=[
                    VerifiedMedicationInput(
                        medication_name="Rosuvastatin",
                        dosage="10 mg",
                        frequency="Once daily",
                        route="Oral",
                        verified=False,
                    )
                ],
            )

        with self.assertRaises(PrescriptionVerificationError):
            agent.save_verified_medications(
                patient_id=self.patient_id,
                verified_medications=[
                    VerifiedMedicationInput(
                        medication_name="Rosuvastatin",
                        dosage="",
                        frequency="Once daily",
                        route="Oral",
                        verified=True,
                    )
                ],
            )

        def fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
            return _FakeHTTPResponse(
                {
                    "model": "qwen3:4b",
                    "done": True,
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "medications": [
                                    {
                                        "medication_name": "Rosuvastatin",
                                        "dosage": "10 mg",
                                        "frequency": "Once daily at bedtime",
                                        "route": "Oral",
                                        "prescriber": "Dr. Arjun Patel, MD",
                                        "indication": "Hyperlipidemia",
                                        "start_date": "2026-12-14",
                                        "end_date": None,
                                        "next_refill_date": "2027-01-14",
                                        "notes": "Verified sample",
                                        "ambiguities": [],
                                        "confidence": 0.95,
                                    }
                                ],
                                "document_date": "2026-12-14",
                                "source_provider": "Heart & Vascular Center",
                                "global_ambiguities": [],
                                "llm_confidence": 0.95,
                            }
                        ),
                    },
                }
            )

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            analysis = agent.analyze_document(
                raw_text="Rx: Rosuvastatin 10 mg PO QHS - Dr. Arjun Patel, MD",
                patient_id=self.patient_id,
            )

        save_result = agent.save_verified_medications(
            patient_id=self.patient_id,
            verified_medications=[
                VerifiedMedicationInput(
                    medication_name="Rosuvastatin",
                    dosage="10 mg",
                    frequency="Once daily at bedtime",
                    route="Oral",
                    verified=True,
                    prescriber="Dr. Arjun Patel, MD",
                    indication="Hyperlipidemia",
                    start_date="2026-12-14",
                    next_refill_date="2027-01-14",
                    status="active",
                    notes="Confirmed by patient",
                )
            ],
            analysis_result=analysis,
            archive_document=True,
            file_ref="uploads/rosuvastatin_rx.txt",
        )

        self.assertEqual(len(save_result.saved_medication_ids), 1)
        self.assertIsNotNone(save_result.saved_document_id)

        meds = fetch_medications(self.patient_id, db_path=self.db_path)
        names = [m["medication_name"] for m in meds]
        self.assertIn("Rosuvastatin", names)

        docs = fetch_medical_documents(self.patient_id, db_path=self.db_path)
        self.assertTrue(any(d["document_type"] == "Prescription" for d in docs))

        logs = fetch_agent_activity_logs(self.patient_id, db_path=self.db_path)
        self.assertEqual(logs[0]["action"], "Save verified medications")
        self.assertEqual(logs[0]["status"], "completed")

    def test_analyze_logs_error_when_ollama_unavailable(self) -> None:
        agent = PrescriptionIntelligenceAgent(db_path=self.db_path)
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError(ConnectionRefusedError("refused")),
        ):
            with self.assertRaises(Exception):
                agent.analyze_document(
                    raw_text="Lisinopril 20 mg PO daily",
                    patient_id=self.patient_id,
                )

        logs = fetch_agent_activity_logs(self.patient_id, db_path=self.db_path)
        self.assertEqual(logs[0]["status"], "error")
        self.assertEqual(logs[0]["agent_id"], AGENT_ID)

    @unittest.skipUnless(
        os.getenv("MEDITRACK_RUN_LIVE_OLLAMA") == "1",
        "Set MEDITRACK_RUN_LIVE_OLLAMA=1 to run live Ollama verification.",
    )
    def test_live_qwen3_prescription_extraction(self) -> None:
        agent = PrescriptionIntelligenceAgent(db_path=self.db_path)
        sample_rx = (
            "Patient: Eleanor Vance\n"
            "Date: 2026-12-14\n"
            "Prescriber: Dr. Maya Lin, MD\n"
            "Rx: Lisinopril 20 mg\n"
            "Sig: Take 1 tablet by mouth once daily in the morning\n"
        )
        result = agent.analyze_document(raw_text=sample_rx, patient_id=self.patient_id)
        self.assertEqual(result.model_used, "qwen3:4b")
        self.assertFalse(result.used_backup)
        self.assertEqual(result.raw_ocr_text, sample_rx)
        self.assertGreaterEqual(len(result.medications), 1)
        self.assertTrue(
            any(
                m.medication_name and "lisinopril" in m.medication_name.lower()
                for m in result.medications
            )
        )


if __name__ == "__main__":
    unittest.main()
