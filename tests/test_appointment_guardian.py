"""Tests for Agent 3 (Predictive Appointment Guardian) real RF model, migrations, and approval gate."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import pandas as pd

from agents.appointment_guardian import (
    AGENT_ID,
    PredictiveAppointmentGuardian,
)
from config import APPOINTMENT_METRICS_PATH, APPOINTMENT_MODEL_PATH
from database import (
    fetch_agent_activity_logs,
    fetch_appointment_by_id,
    fetch_latest_appointment_prediction,
    fetch_pending_actions,
    fetch_primary_patient,
    get_connection,
    initialize_database,
    insert_appointment,
)
from utils.appointment_preprocessing import (
    EXCLUDED_SENSITIVE_COLUMNS,
    FEATURE_COLUMNS,
    build_kaggle_training_frame,
    clean_kaggle_dataset,
)

LEGACY_SCHEMA_WITHOUT_AGENT3 = """
PRAGMA foreign_keys = ON;
CREATE TABLE patients (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mrn TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    date_of_birth TEXT NOT NULL,
    age INTEGER NOT NULL,
    gender TEXT NOT NULL,
    blood_type TEXT NOT NULL,
    primary_physician TEXT NOT NULL,
    phone TEXT NOT NULL,
    email TEXT NOT NULL,
    allergies TEXT NOT NULL DEFAULT '',
    chronic_conditions TEXT NOT NULL DEFAULT '',
    emergency_contact TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE appointments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    provider_name TEXT NOT NULL,
    specialty TEXT NOT NULL,
    location TEXT NOT NULL,
    appointment_at TEXT NOT NULL,
    duration_minutes INTEGER NOT NULL DEFAULT 30,
    prep_instructions TEXT NOT NULL DEFAULT '',
    risk_level TEXT NOT NULL DEFAULT 'low',
    status TEXT NOT NULL DEFAULT 'scheduled',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE CASCADE
);
"""


class AppointmentGuardianTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_agent3.db"
        initialize_database(self.db_path, seed_if_empty=True)
        patient = fetch_primary_patient(db_path=self.db_path)
        assert patient is not None
        self.patient_id = int(patient["id"])

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_copied_model_paths_and_real_joblib_load(self) -> None:
        self.assertTrue(APPOINTMENT_MODEL_PATH.is_file())
        self.assertTrue(APPOINTMENT_METRICS_PATH.is_file())
        metrics = json.loads(APPOINTMENT_METRICS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(metrics["algorithm"], "RandomForestClassifier")
        self.assertEqual(metrics["feature_columns"], FEATURE_COLUMNS)

        guardian = PredictiveAppointmentGuardian(db_path=self.db_path)
        bundle = guardian._load_bundle()
        self.assertIn("model", bundle)
        self.assertEqual(bundle.get("model_version"), "rf-noshow-v1.0")
        self.assertEqual(bundle.get("feature_columns"), FEATURE_COLUMNS)

    def test_kaggle_preprocessing_and_leak_free_features(self) -> None:
        raw = pd.DataFrame(
            [
                {
                    "PatientId": 101.0,
                    "AppointmentID": 1,
                    "Gender": "F",
                    "ScheduledDay": "2026-05-01T10:00:00Z",
                    "AppointmentDay": "2026-05-05T00:00:00Z",
                    "Age": 40,
                    "Neighbourhood": "CENTRO",
                    "Scholarship": 1,
                    "Hipertension": 1,
                    "Diabetes": 0,
                    "Alcoholism": 0,
                    "Handcap": 0,
                    "SMS_received": 1,
                    "No-show": "No",
                },
                {
                    "PatientId": 101.0,
                    "AppointmentID": 2,
                    "Gender": "F",
                    "ScheduledDay": "2026-05-06T09:00:00Z",
                    "AppointmentDay": "2026-05-20T00:00:00Z",
                    "Age": 40,
                    "Neighbourhood": "CENTRO",
                    "Scholarship": 1,
                    "Hipertension": 1,
                    "Diabetes": 0,
                    "Alcoholism": 0,
                    "Handcap": 0,
                    "SMS_received": 0,
                    "No-show": "Yes",
                },
                {
                    "PatientId": 102.0,
                    "AppointmentID": 3,
                    "Gender": "M",
                    "ScheduledDay": "2026-05-01T10:00:00Z",
                    "AppointmentDay": "2026-05-02T00:00:00Z",
                    "Age": -1,
                    "Neighbourhood": "CENTRO",
                    "Scholarship": 0,
                    "Hipertension": 0,
                    "Diabetes": 0,
                    "Alcoholism": 0,
                    "Handcap": 0,
                    "SMS_received": 0,
                    "No-show": "No",
                },
            ]
        )
        cleaned, report = clean_kaggle_dataset(raw)
        self.assertEqual(report.dropped_invalid_age, 1)
        self.assertEqual(report.retained_rows, 2)
        for col in EXCLUDED_SENSITIVE_COLUMNS:
            self.assertNotIn(col, cleaned.columns)

        X, y, _ = build_kaggle_training_frame(raw)
        self.assertEqual(list(X.columns), FEATURE_COLUMNS)
        self.assertEqual(int(X.iloc[0]["prior_appointments"]), 0)
        self.assertEqual(int(X.iloc[1]["prior_appointments"]), 1)
        self.assertEqual(y.tolist(), [0, 1])

    def test_additive_migration_preserves_legacy_rows_without_fabricating_scheduled_at(self) -> None:
        legacy_db = Path(self._tmpdir.name) / "legacy_meditrack.db"
        conn = sqlite3.connect(str(legacy_db))
        conn.executescript(LEGACY_SCHEMA_WITHOUT_AGENT3)
        conn.execute(
            """
            INSERT INTO patients (
                mrn, full_name, date_of_birth, age, gender, blood_type,
                primary_physician, phone, email, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "MT-LEGACY-1",
                "Legacy Patient",
                "1970-01-01",
                56,
                "Female",
                "A+",
                "Dr. Test",
                "555-0100",
                "legacy@example.org",
                "active",
                "2026-11-01T09:00:00Z",
                "2026-11-01T09:00:00Z",
            ),
        )
        conn.execute(
            """
            INSERT INTO appointments (
                patient_id, title, provider_name, specialty, location,
                appointment_at, duration_minutes, risk_level, status, notes,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                1,
                "Legacy Visit",
                "Dr. Test",
                "Cardiology",
                "Room 1",
                "2026-12-20 10:00",
                30,
                "low",
                "confirmed",
                "Legacy note",
                "2026-11-28T10:00:00Z",
                "2026-11-28T10:00:00Z",
            ),
        )
        conn.commit()
        conn.close()

        # Run non-destructive migrations
        initialize_database(legacy_db, seed_if_empty=True)

        with get_connection(legacy_db) as check_conn:
            cols = {
                row["name"]
                for row in check_conn.execute("PRAGMA table_info(appointments)").fetchall()
            }
            self.assertIn("scheduled_at", cols)
            self.assertIn("sms_received", cols)
            self.assertIn("appointment_type", cols)
            tables = {
                row["name"]
                for row in check_conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            self.assertIn("appointment_predictions", tables)
            self.assertIn("pending_actions", tables)

        migrated_appt = fetch_appointment_by_id(1, db_path=legacy_db)
        assert migrated_appt is not None
        self.assertIsNone(migrated_appt["scheduled_at"])
        self.assertEqual(migrated_appt["sms_received"], 0)
        self.assertEqual(migrated_appt["appointment_type"], "Follow-up")

        # Unavailable scheduled_at must be handled honestly without fabricating a numeric score.
        guardian = PredictiveAppointmentGuardian(db_path=legacy_db)
        assessment = guardian.predict_appointment(1, persist_prediction=True, log_activity=True)
        self.assertFalse(assessment.booking_timestamp_available)
        self.assertFalse(assessment.prediction_available)
        self.assertIsNone(assessment.no_show_probability)
        self.assertEqual(assessment.risk_level, "unknown")
        self.assertIsNone(assessment.recommended_action)
        self.assertIsNone(fetch_latest_appointment_prediction(1, db_path=legacy_db))

        logs = fetch_agent_activity_logs(1, db_path=legacy_db)
        self.assertEqual(logs[0]["agent_id"], AGENT_ID)
        self.assertEqual(logs[0]["status"], "warning")

    def test_real_rf_prediction_persistence_and_approval_gate(self) -> None:
        # Insert 3 prior no-show visits so the real RF differentiates risk levels clearly.
        for idx in range(3):
            insert_appointment(
                patient_id=self.patient_id,
                title=f"Past Missed Visit {idx + 1}",
                provider_name="Dr. Arjun Patel, MD",
                specialty="Cardiology",
                location="Heart Center",
                scheduled_at=f"2026-0{idx + 1}-01T09:00:00",
                appointment_at=f"2026-0{idx + 1}-25T09:00:00",
                sms_received=0,
                status="no_show",
                db_path=self.db_path,
            )

        low_appt_id = insert_appointment(
            patient_id=self.patient_id,
            title="Same-Day Confirmed Lab Check",
            provider_name="MetroLab Diagnostics",
            specialty="Laboratory",
            location="Suite 110",
            scheduled_at="2026-12-20T08:00:00",
            appointment_at="2026-12-20T14:00:00",
            sms_received=1,
            status="confirmed",
            db_path=self.db_path,
        )
        high_appt_id = insert_appointment(
            patient_id=self.patient_id,
            title="Long-Lead Specialist Follow-Up",
            provider_name="Dr. Elena Rostova, MD",
            specialty="Endocrinology",
            location="Pavilion B",
            scheduled_at="2026-11-01T15:00:00",
            appointment_at="2026-12-28T09:00:00",
            sms_received=0,
            status="scheduled",
            db_path=self.db_path,
        )

        guardian = PredictiveAppointmentGuardian(db_path=self.db_path)
        self.assertEqual(guardian.client.model, "qwen3:4b")
        self.assertEqual(guardian.client.endpoint, "http://localhost:11434/api/chat")

        assessments = guardian.assess_upcoming_appointments(
            patient_id=self.patient_id,
            persist_predictions=True,
            log_activity=True,
        )
        by_id = {a.appointment_id: a for a in assessments}

        low_assess = by_id[low_appt_id]
        high_assess = by_id[high_appt_id]

        self.assertTrue(low_assess.prediction_available)
        self.assertTrue(high_assess.prediction_available)
        assert low_assess.no_show_probability is not None
        assert high_assess.no_show_probability is not None
        self.assertGreater(high_assess.no_show_probability, low_assess.no_show_probability)
        self.assertEqual(high_assess.risk_level, "high")
        self.assertTrue(high_assess.needs_additional_reminder)
        self.assertGreaterEqual(len(high_assess.contributing_factors), 3)
        self.assertIn("not causation", high_assess.explanation_text.lower())

        # Seeded legacy appointments without scheduled_at are handled honestly without failing.
        legacy_seeded = [a for a in assessments if not a.booking_timestamp_available]
        self.assertEqual(len(legacy_seeded), 3)
        for item in legacy_seeded:
            self.assertIsNone(item.no_show_probability)
            self.assertEqual(item.risk_level, "unknown")

        # Verify prediction persistence in appointment_predictions.
        saved_pred = fetch_latest_appointment_prediction(high_appt_id, db_path=self.db_path)
        assert saved_pred is not None
        self.assertEqual(saved_pred["patient_id"], self.patient_id)
        self.assertAlmostEqual(
            float(saved_pred["no_show_probability"]),
            high_assess.no_show_probability,
            places=3,
        )
        self.assertEqual(saved_pred["risk_level"], "high")
        self.assertEqual(saved_pred["model_version"], "rf-noshow-v1.0")

        # Verify human-in-the-loop reminder approval & rejection without sending SMS.
        action_id = guardian.queue_reminder_for_approval(high_assess)
        pending = fetch_pending_actions(
            patient_id=self.patient_id,
            status="pending_approval",
            db_path=self.db_path,
        )
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["id"], action_id)

        rejected = guardian.review_queued_action(
            action_id,
            "rejected",
            approved_by="coordinator_test",
        )
        assert rejected is not None
        self.assertEqual(rejected["status"], "rejected")
        appt_after_reject = fetch_appointment_by_id(high_appt_id, db_path=self.db_path)
        assert appt_after_reject is not None
        self.assertEqual(appt_after_reject["sms_received"], 0)

        action_id_2 = guardian.queue_reminder_for_approval(high_assess)
        approved = guardian.review_queued_action(
            action_id_2,
            "approved",
            approved_by="coordinator_test",
        )
        assert approved is not None
        self.assertEqual(approved["status"], "approved")
        # Approval must NOT flip sms_received to 1 or claim SMS delivery.
        appt_after_approve = fetch_appointment_by_id(high_appt_id, db_path=self.db_path)
        assert appt_after_approve is not None
        self.assertEqual(appt_after_approve["sms_received"], 0)
        self.assertEqual(appt_after_approve["status"], "scheduled")

        logs = fetch_agent_activity_logs(self.patient_id, db_path=self.db_path)
        self.assertEqual(logs[0]["agent_id"], AGENT_ID)
        self.assertEqual(logs[0]["action"], "Review queued reminder action")

    def test_document_appointment_extraction_and_improvement_goals(self) -> None:
        from unittest import mock

        guardian = PredictiveAppointmentGuardian(db_path=self.db_path)
        note_bytes = (
            b"DISCHARGE SUMMARY\n"
            b"Doctor: Dr. Priya Nair, MD (Endocrinology)\n"
            b"Follow-up appointment in 2 weeks.\n"
            b"Goals before next visit:\n"
            b"- Check fasting blood glucose every morning and log readings.\n"
            b"- Repeat HbA1c blood test 3 days before visit.\n"
            b"- Bring current medication list.\n"
        )

        # Offline heuristic extraction works even without Ollama running
        offline_plan = guardian.extract_appointment_guidance_from_bytes(
            patient_id=self.patient_id,
            filename="endo_discharge.txt",
            raw_bytes=note_bytes,
            use_llm=False,
        )
        self.assertEqual(offline_plan.specialty, "Endocrinology")
        self.assertIn("Priya Nair", offline_plan.doctor_name)
        self.assertIn("2 week", offline_plan.recommended_timeframe.lower())
        self.assertIsNotNone(offline_plan.recommended_date)
        self.assertIsNotNone(offline_plan.book_by_date)
        self.assertGreaterEqual(len(offline_plan.improvement_goals), 2)

        # Mocked Qwen3:4B structured JSON extraction
        fake_resp = mock.Mock(
            model="qwen3:4b",
            parsed_json={
                "appointment_title": "Endocrinology HbA1c Review",
                "doctor_name": "Dr. Priya Nair, MD",
                "specialty": "Endocrinology",
                "location": "Diabetes Pavilion, Suite 3B",
                "recommended_date": "2027-01-05",
                "recommended_time": "10:15",
                "book_by_date": "2026-12-28",
                "recommended_timeframe": "In 2 weeks (Jan 5, 2027)",
                "booking_urgency": "Soon",
                "prep_instructions": "Fasting HbA1c lab + 14-day glucose log",
                "improvement_goals": [
                    "Log fasting blood glucose daily for 14 days",
                    "Complete repeat HbA1c test before January 5",
                ],
                "summary_notes": "Review glucose trends and repeat HbA1c with Dr. Nair.",
            },
        )
        with mock.patch.object(guardian.client, "chat", return_value=fake_resp):
            llm_plan = guardian.extract_appointment_guidance_from_bytes(
                patient_id=self.patient_id,
                filename="endo_discharge.txt",
                raw_bytes=note_bytes,
                use_llm=True,
            )
        self.assertTrue(llm_plan.used_llm)
        self.assertEqual(llm_plan.appointment_title, "Endocrinology HbA1c Review")
        self.assertEqual(llm_plan.recommended_date, "2027-01-05")
        self.assertEqual(llm_plan.book_by_date, "2026-12-28")
        self.assertEqual(len(llm_plan.improvement_goals), 2)

        # Stored SQLite records improvement analysis
        rec_plan = guardian.analyze_next_appointment_improvements(
            self.patient_id,
            use_llm=False,
        )
        self.assertFalse(rec_plan.used_llm)
        self.assertGreaterEqual(len(rec_plan.improvement_goals), 1)


if __name__ == "__main__":
    unittest.main()
