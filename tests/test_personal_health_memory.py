"""Comprehensive tests for Agent 4: Personal Health Memory (RAG, FAISS, isolation, UI)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
from typing import Sequence
import unittest
from unittest import mock
import urllib.error
import urllib.request

from docx import Document
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pymupdf
from streamlit.testing.v1 import AppTest

from agents.personal_health_memory import AGENT_ID, PersonalHealthMemoryAgent
from database import (
    fetch_agent_activity_logs,
    fetch_chat_history,
    fetch_document_chunks,
    fetch_medical_documents,
    fetch_primary_patient,
    get_connection,
    initialize_database,
)
from services import ingest_health_memory_document
from utils.document_chunker import chunk_extracted_document
from utils.document_extractor import extract_document
from utils.embedding_service import LocalEmbeddingService
from utils.vector_store import PatientVectorStore


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class DeterministicKeywordEmbedder:
    """Fast 24-dim deterministic embedder for offline Agent 4 tests."""

    CONCEPTS = [
        "metformin",
        "lisinopril",
        "atorvastatin",
        "aspirin",
        "hba1c",
        "cholesterol",
        "troponin",
        "echocardiogram",
        "follow-up",
        "october",
        "november",
        "prescription",
        "consultation",
        "recommended",
        "test",
        "results",
    ]

    @property
    def dimension(self) -> int:
        return len(self.CONCEPTS) + 8

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        lowered = text.lower()
        for idx, kw in enumerate(self.CONCEPTS):
            if kw in lowered:
                vec[idx] += 2.0
        for token in lowered.split():
            bucket = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % 8
            vec[len(self.CONCEPTS) + bucket] += 0.25
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query).reshape(1, -1)


def _make_pdf(path: Path, pages: list[list[str]]) -> Path:
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page()
        y = 50
        for line in lines:
            page.insert_text((50, y), line, fontsize=11)
            y += 18
    doc.save(str(path))
    doc.close()
    return path


def _build_memory_page_script(db_path: str, uploads_dir: str, vector_dir: str) -> str:
    return f"""
from config import load_config
from services import load_dashboard_snapshot
from ui_theme import inject_theme
from views import render_personal_health_memory_page

inject_theme()
cfg = load_config()
snap = load_dashboard_snapshot(db_path={db_path!r})
render_personal_health_memory_page(
    snap,
    cfg,
    db_path={db_path!r},
    uploads_dir={uploads_dir!r},
    vector_dir={vector_dir!r},
)
"""


class PersonalHealthMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.db_path = self.tmp / "test_agent4.db"
        self.uploads_dir = self.tmp / "uploads"
        self.vector_dir = self.tmp / "vectors"
        initialize_database(self.db_path, seed_if_empty=True)
        patient = fetch_primary_patient(db_path=self.db_path)
        assert patient is not None
        self.patient_id = int(patient["id"])

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _insert_second_patient(self) -> int:
        with get_connection(self.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO patients (
                    mrn, full_name, date_of_birth, age, gender, blood_type,
                    primary_physician, phone, email, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "MT-2026-9999",
                    "Marcus Vance",
                    "1965-03-20",
                    61,
                    "Male",
                    "A+",
                    "Dr. Arjun Patel, MD",
                    "555-0199",
                    "marcus@example.org",
                    "active",
                    "2026-12-01T09:00:00Z",
                    "2026-12-01T09:00:00Z",
                ),
            )
            return int(cursor.lastrowid)

    def test_document_extraction_pdf_docx_image_and_chunking_pages(self) -> None:
        pdf_path = _make_pdf(
            self.tmp / "multi_page.pdf",
            [
                ["PRESCRIPTION", "Metformin 500 mg twice daily with meals."],
                ["LAB RESULTS", "HbA1c test results showed 6.8%."],
            ],
        )
        extracted_pdf = extract_document(pdf_path)
        self.assertEqual(extracted_pdf.page_count, 2)
        chunks = chunk_extracted_document(extracted_pdf)
        self.assertEqual({c.page_number for c in chunks}, {1, 2})
        self.assertIn("Prescription", {c.section_title for c in chunks})

        docx_path = self.tmp / "consult.docx"
        docx_doc = Document()
        docx_doc.add_heading("Consultation Notes", level=1)
        docx_doc.add_paragraph("Recommended repeating Fasting Lipid Profile in 3 months.")
        docx_doc.save(str(docx_path))
        extracted_docx = extract_document(docx_path)
        self.assertEqual(extracted_docx.extraction_method, "python-docx")
        self.assertIn("Fasting Lipid Profile", extracted_docx.full_text)

        img_path = self.tmp / "rx_scan.png"
        img = Image.new("RGB", (680, 140), color="white")
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default(size=24)
        draw.text((20, 45), "PRESCRIPTION: METFORMIN 500 MG", fill="black", font=font)
        img.save(str(img_path))
        extracted_img = extract_document(img_path)
        self.assertEqual(extracted_img.extraction_method, "rapidocr")
        self.assertIn("METFORMIN", extracted_img.full_text.upper())

    def test_local_embedding_offline_fallback_produces_normalized_384d_vectors(self) -> None:
        with mock.patch(
            "utils.embedding_service._load_sentence_transformer",
            side_effect=ConnectionError("offline"),
        ):
            embedder = LocalEmbeddingService(allow_offline_fallback=True)
            vecs = embedder.embed_texts(["Metformin 500 mg daily", "HbA1c 6.8 percent"])
            self.assertFalse(embedder.is_transformer_active)
            self.assertEqual(vecs.shape, (2, 384))
            norms = np.linalg.norm(vecs, axis=1)
            self.assertAlmostEqual(float(norms[0]), 1.0, places=4)

    def test_faiss_persistence_deduplication_and_strict_patient_isolation(self) -> None:
        patient_b_id = self._insert_second_patient()
        vs = PatientVectorStore(db_path=self.db_path, index_dir=self.vector_dir)
        agent = PersonalHealthMemoryAgent(
            db_path=self.db_path,
            vector_store=vs,
            embedding_service=DeterministicKeywordEmbedder(),
            uploads_dir=self.uploads_dir,
            vector_dir=self.vector_dir,
            min_similarity=0.15,
        )

        pdf_a = _make_pdf(
            self.tmp / "eleanor_rx.pdf",
            [["PRESCRIPTION", "Medications: Metformin 500 mg and Lisinopril 10 mg."]],
        )
        pdf_b = _make_pdf(
            self.tmp / "marcus_cardio.pdf",
            [
                [
                    "DISCHARGE SUMMARY",
                    "Medications: Atorvastatin 20 mg and Aspirin 81 mg.",
                    "Test Results: Troponin-I negative, Echocardiogram recommended.",
                ]
            ],
        )

        res_a1 = agent.ingest_uploaded_bytes(
            self.patient_id,
            "eleanor_rx.pdf",
            pdf_a.read_bytes(),
            doc_type="Prescription",
        )
        self.assertFalse(res_a1.deduplicated)
        self.assertGreaterEqual(res_a1.chunks_indexed, 1)

        # Original uploaded file must be preserved under patient-scoped folder.
        saved_files = list((self.uploads_dir / f"patient_{self.patient_id}").glob("*eleanor_rx.pdf"))
        self.assertEqual(len(saved_files), 1)

        # Re-ingesting identical bytes for same patient deduplicates cleanly.
        res_a2 = agent.ingest_document(self.patient_id, pdf_a, doc_type="Prescription")
        self.assertTrue(res_a2.deduplicated)
        self.assertEqual(vs.count_patient_vectors(self.patient_id), res_a1.chunks_indexed)

        agent.ingest_uploaded_bytes(
            patient_b_id,
            "marcus_cardio.pdf",
            pdf_b.read_bytes(),
            doc_type="Discharge Summary",
        )

        # Patient A retrieval must NEVER leak Patient B's chunks.
        cross_ctx = agent.retrieve_context(self.patient_id, "Atorvastatin Troponin Echocardiogram")
        self.assertTrue(all(c.patient_id == self.patient_id for c in cross_ctx))
        self.assertTrue(all("Troponin" not in c.chunk_text for c in cross_ctx))
        self.assertTrue(all("Atorvastatin" not in c.chunk_text for c in cross_ctx))

        docs_a = fetch_medical_documents(self.patient_id, db_path=self.db_path)
        self.assertTrue(any(d["title"] == "eleanor_rx.pdf" for d in docs_a))
        chunks_a = fetch_document_chunks(self.patient_id, db_path=self.db_path)
        self.assertEqual(len(chunks_a), res_a1.chunks_indexed)

    def test_qwen_rag_answer_and_extractive_fallback(self) -> None:
        vs = PatientVectorStore(db_path=self.db_path, index_dir=self.vector_dir)
        agent = PersonalHealthMemoryAgent(
            db_path=self.db_path,
            vector_store=vs,
            embedding_service=DeterministicKeywordEmbedder(),
            uploads_dir=self.uploads_dir,
            vector_dir=self.vector_dir,
            min_similarity=0.15,
        )
        self.assertEqual(agent.client.model, "qwen3:4b")
        self.assertEqual(agent.client.endpoint, "http://localhost:11434/api/chat")
        self.assertFalse(agent.client.allow_backup_fallback)

        consult_pdf = _make_pdf(
            self.tmp / "consult_oct.pdf",
            [
                [
                    "CONSULTATION NOTES",
                    "Last recorded follow-up appointment: October 14, 2026.",
                    "Tests recommended: Repeat HbA1c panel.",
                ]
            ],
        )
        agent.ingest_document(self.patient_id, consult_pdf, doc_type="Clinical Note")

        captured: dict[str, object] = {}

        def fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
            captured["url"] = req.full_url
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeHTTPResponse(
                {
                    "model": "qwen3:4b",
                    "done": True,
                    "message": {
                        "role": "assistant",
                        "content": (
                            "A repeat HbA1c panel was recommended "
                            "[Document: consult_oct.pdf, Page 1, Section: Consultation Notes]."
                        ),
                    },
                }
            )

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            ans = agent.ask(
                self.patient_id,
                "What tests were recommended in my consultation notes?",
            )

        self.assertTrue(ans.used_llm)
        self.assertEqual(ans.model_name, "qwen3:4b")
        self.assertIn("HbA1c", ans.answer)
        self.assertGreaterEqual(len(ans.citations), 1)
        self.assertEqual(ans.citations[0].filename, "consult_oct.pdf")
        self.assertEqual(ans.citations[0].page_number, 1)

        body = captured["body"]
        assert isinstance(body, dict)
        self.assertEqual(body["model"], "qwen3:4b")
        self.assertEqual(captured["url"], "http://localhost:11434/api/chat")

        # Extractive fallback when Ollama daemon is unreachable.
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError(ConnectionRefusedError("refused")),
        ):
            fallback_ans = agent.ask(
                self.patient_id,
                "When was my last recorded follow-up appointment?",
            )
        self.assertFalse(fallback_ans.used_llm)
        self.assertIn("October 14, 2026", fallback_ans.answer)
        self.assertGreaterEqual(len(fallback_ans.citations), 1)

        history = fetch_chat_history(self.patient_id, db_path=self.db_path)
        self.assertEqual(len(history), 2)
        logs = fetch_agent_activity_logs(self.patient_id, db_path=self.db_path)
        self.assertTrue(any(l["agent_id"] == AGENT_ID for l in logs))

    def test_streamlit_personal_health_memory_ui_end_to_end(self) -> None:
        pdf_path = _make_pdf(
            self.tmp / "ui_rx.pdf",
            [["PRESCRIPTION", "Metformin 500 mg twice daily and Lisinopril 10 mg once daily."]],
        )
        with mock.patch(
            "utils.embedding_service._load_sentence_transformer",
            side_effect=ConnectionError("offline"),
        ):
            ingest_health_memory_document(
                patient_id=self.patient_id,
                filename="ui_rx.pdf",
                raw_bytes=pdf_path.read_bytes(),
                doc_type="Prescription",
                db_path=self.db_path,
                uploads_dir=self.uploads_dir,
                vector_dir=self.vector_dir,
            )

        script = _build_memory_page_script(
            str(self.db_path),
            str(self.uploads_dir),
            str(self.vector_dir),
        )
        at = AppTest.from_string(script, default_timeout=30)
        at.run()
        self.assertFalse(at.exception)

        def fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
            return _FakeHTTPResponse(
                {
                    "model": "qwen3:4b",
                    "done": True,
                    "message": {
                        "role": "assistant",
                        "content": "Metformin 500 mg twice daily [Document: ui_rx.pdf, Page 1, Section: Prescription].",
                    },
                }
            )

        with (
            mock.patch(
                "utils.embedding_service._load_sentence_transformer",
                side_effect=ConnectionError("offline"),
            ),
            mock.patch("urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            at.text_input(key="phm_question_input").set_value(
                "What did my prescription mention about Metformin and Lisinopril?"
            )
            at.button(key="phm_ask_btn").click()
            at.run()

        self.assertFalse(at.exception)
        rendered_text = " ".join(
            [m.value for m in at.markdown] + [c.value for c in at.caption]
        )
        self.assertIn("Metformin 500 mg", rendered_text)
        self.assertIn("ui_rx.pdf", rendered_text)
        self.assertNotIn("Indexed Chunks", rendered_text)

        # Delete the uploaded document via its Delete button and confirm removal
        docs_before = fetch_medical_documents(self.patient_id, db_path=self.db_path)
        uploaded_row = next(d for d in docs_before if d["title"] == "ui_rx.pdf")
        doc_id = int(uploaded_row["id"])
        with mock.patch(
            "utils.embedding_service._load_sentence_transformer",
            side_effect=ConnectionError("offline"),
        ):
            at.button(key=f"phm_delete_{doc_id}").click()
            at.run()
        self.assertFalse(at.exception)
        docs_after = fetch_medical_documents(self.patient_id, db_path=self.db_path)
        self.assertFalse(any(int(d["id"]) == doc_id for d in docs_after))
        self.assertEqual(fetch_document_chunks(self.patient_id, db_path=self.db_path), [])
        vs = PatientVectorStore(db_path=self.db_path, index_dir=self.vector_dir)
        self.assertEqual(vs.count_patient_vectors(self.patient_id), 0)

    def test_delete_document_isolates_patients_and_clears_rag_context(self) -> None:
        from services import check_ollama_service_status, delete_health_memory_document

        patient_b_id = self._insert_second_patient()
        vs = PatientVectorStore(db_path=self.db_path, index_dir=self.vector_dir)
        agent = PersonalHealthMemoryAgent(
            db_path=self.db_path,
            vector_store=vs,
            embedding_service=DeterministicKeywordEmbedder(),
            uploads_dir=self.uploads_dir,
            vector_dir=self.vector_dir,
            min_similarity=0.15,
        )
        pdf_a = _make_pdf(
            self.tmp / "temp_rx.pdf",
            [["PRESCRIPTION", "Metformin 500 mg daily."]],
        )
        res = agent.ingest_uploaded_bytes(
            self.patient_id,
            "temp_rx.pdf",
            pdf_a.read_bytes(),
            doc_type="Prescription",
        )
        saved_files = list((self.uploads_dir / f"patient_{self.patient_id}").glob("*temp_rx.pdf"))
        self.assertEqual(len(saved_files), 1)

        # Patient B cannot delete Patient A's document
        denied = delete_health_memory_document(
            patient_id=patient_b_id,
            document_id=res.document_id,
            db_path=self.db_path,
            uploads_dir=self.uploads_dir,
            vector_dir=self.vector_dir,
            agent=agent,
        )
        self.assertIsNone(denied)
        self.assertEqual(vs.count_patient_vectors(self.patient_id), res.chunks_indexed)

        # Patient A deletes it cleanly -> DB row, chunks, FAISS vectors, and file removed
        removed = delete_health_memory_document(
            patient_id=self.patient_id,
            document_id=res.document_id,
            db_path=self.db_path,
            uploads_dir=self.uploads_dir,
            vector_dir=self.vector_dir,
            agent=agent,
        )
        self.assertIsNotNone(removed)
        self.assertEqual(removed["removed_vectors"], res.chunks_indexed)
        self.assertTrue(removed["removed_file"])
        self.assertEqual(vs.count_patient_vectors(self.patient_id), 0)
        self.assertFalse(saved_files[0].exists())

        # Check Ollama status probe handling (offline + online mocked)
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError(ConnectionRefusedError("refused")),
        ):
            offline_status = check_ollama_service_status()
            self.assertFalse(offline_status["running"])

        with mock.patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse({"models": [{"name": "qwen3:4b"}]}),
        ):
            online_status = check_ollama_service_status()
            self.assertTrue(online_status["running"])
            self.assertTrue(online_status["has_primary_model"])


if __name__ == "__main__":
    unittest.main()
