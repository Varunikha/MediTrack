"""Stage 2 foundation tests: SQLite schema, synthetic data, Qwen client integration, and Streamlit UI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest import mock
import urllib.error
import urllib.request

from database import (
    fetch_agent_activity_logs,
    get_connection,
    initialize_database,
)
from services import load_dashboard_snapshot, set_follow_up_task_status, test_qwen_connection


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class DatabaseFoundationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_meditrack.db"
        initialize_database(self.db_path, seed_if_empty=True)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_all_six_tables_created_and_foreign_keys_enforced(self) -> None:
        expected_tables = {
            "patients",
            "medications",
            "appointments",
            "medical_documents",
            "follow_up_tasks",
            "agent_activity_logs",
        }
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
            table_names = {row["name"] for row in rows}
            self.assertTrue(expected_tables.issubset(table_names))

            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO medications (
                        patient_id, medication_name, dosage, frequency, route,
                        prescriber, indication, start_date, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        99999,
                        "TestMed",
                        "10 mg",
                        "Daily",
                        "Oral",
                        "Dr. Test",
                        "Test",
                        "2026-01-01",
                        "active",
                        "2026-12-14T00:00:00Z",
                        "2026-12-14T00:00:00Z",
                    ),
                )

    def test_synthetic_demo_data_seeded_idempotently_for_one_patient(self) -> None:
        # Calling initialize_database a second time must not duplicate demo rows.
        initialize_database(self.db_path, seed_if_empty=True)

        with get_connection(self.db_path) as conn:
            patient_count = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
            self.assertEqual(patient_count, 1)

        snapshot = load_dashboard_snapshot(self.db_path)
        self.assertEqual(snapshot.patient["full_name"], "Eleanor Vance")
        self.assertEqual(snapshot.patient["mrn"], "MT-2026-0418")
        self.assertEqual(len(snapshot.medications), 5)
        self.assertEqual(len(snapshot.appointments), 4)
        self.assertEqual(len(snapshot.medical_documents), 5)
        self.assertEqual(len(snapshot.follow_up_tasks), 5)
        self.assertGreaterEqual(len(snapshot.agent_activity_logs), 5)
        self.assertFalse(snapshot.timeline.empty)
        self.assertTrue((snapshot.agent_activity_logs["model_name"] == "qwen3:4b").all())

    def test_follow_up_status_update_persists_to_sqlite(self) -> None:
        snapshot = load_dashboard_snapshot(self.db_path)
        task_id = int(snapshot.follow_up_tasks.iloc[0]["id"])
        set_follow_up_task_status(task_id, "completed", db_path=self.db_path)

        updated = load_dashboard_snapshot(self.db_path)
        row = updated.follow_up_tasks[updated.follow_up_tasks["id"] == task_id].iloc[0]
        self.assertEqual(row["status"], "completed")


class ApplicationQwenIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_qwen.db"
        initialize_database(self.db_path, seed_if_empty=True)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_app_communicates_with_existing_qwen_client_and_logs_activity(self) -> None:
        snapshot = load_dashboard_snapshot(self.db_path)
        patient_id = int(snapshot.patient["id"])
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
                        "content": '{"status": "ok", "service": "meditrack"}',
                    },
                }
            )

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = test_qwen_connection(
                patient_id=patient_id,
                record_log=True,
                db_path=self.db_path,
            )

        self.assertTrue(result["ok"])
        self.assertEqual(result["endpoint"], "http://localhost:11434/api/chat")
        self.assertEqual(result["requested_model"], "qwen3:4b")
        self.assertEqual(result["responded_model"], "qwen3:4b")
        self.assertFalse(result["used_backup"])
        self.assertEqual(result["parsed_json"], {"status": "ok", "service": "meditrack"})

        body = captured["body"]
        assert isinstance(body, dict)
        self.assertEqual(body["model"], "qwen3:4b")
        self.assertEqual(captured["url"], "http://localhost:11434/api/chat")

        logs = fetch_agent_activity_logs(patient_id, db_path=self.db_path)
        self.assertEqual(logs[0]["action"], "Verify Qwen3:4B endpoint")
        self.assertEqual(logs[0]["model_name"], "qwen3:4b")
        self.assertEqual(logs[0]["status"], "completed")

    def test_app_handles_qwen_connection_failure_gracefully(self) -> None:
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError(ConnectionRefusedError("Connection refused")),
        ):
            result = test_qwen_connection()

        self.assertFalse(result["ok"])
        self.assertEqual(result["error_type"], "OllamaConnectionError")
        self.assertIn("http://localhost:11434/api/chat", result["error"])

    @unittest.skipUnless(
        os.getenv("MEDITRACK_RUN_LIVE_OLLAMA") == "1",
        "Set MEDITRACK_RUN_LIVE_OLLAMA=1 to run live Ollama verification.",
    )
    def test_live_app_to_qwen_client_communication(self) -> None:
        result = test_qwen_connection()
        self.assertTrue(result["ok"], msg=str(result))
        self.assertEqual(result["responded_model"], "qwen3:4b")
        self.assertEqual(result["parsed_json"].get("status"), "ok")


class StreamlitPagesSmokeTests(unittest.TestCase):
    def test_all_simplified_pages_render_without_exceptions(self) -> None:
        from streamlit.testing.v1 import AppTest
        from views import PAGES

        self.assertEqual(
            PAGES,
            (
                "Home",
                "Prescription Intelligence",
                "Appointment Guardian",
                "Personal Health Memory",
            ),
        )
        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        for page_name in PAGES:
            with self.subTest(page=page_name):
                at = AppTest.from_file(app_path, default_timeout=15)
                at.run()
                self.assertFalse(at.exception, msg=f"Login screen failed: {at.exception}")
                at.button(key="auth_demo_login_btn").click().run()
                self.assertFalse(at.exception, msg=f"Demo login failed: {at.exception}")
                if page_name != PAGES[0]:
                    at.sidebar.radio[0].set_value(page_name).run()
                    self.assertFalse(
                        at.exception,
                        msg=f"Page '{page_name}' raised exception: {at.exception}",
                    )


if __name__ == "__main__":
    unittest.main()
