"""UI and end-to-end workflow tests for Appointment Guardian page."""

from __future__ import annotations

from datetime import date, time as dt_time, timedelta
from pathlib import Path
import tempfile
import unittest

from streamlit.testing.v1 import AppTest

from database import (
    fetch_agent_activity_logs,
    fetch_appointment_by_id,
    fetch_appointment_predictions,
    fetch_appointments,
    fetch_pending_actions,
    fetch_primary_patient,
    initialize_database,
)


def _build_guardian_page_script(db_path: str) -> str:
    return f"""
from config import load_config
from services import load_dashboard_snapshot
from ui_theme import inject_theme
from views import render_appointment_guardian_page

inject_theme()
cfg = load_config()
snap = load_dashboard_snapshot(db_path={db_path!r})
render_appointment_guardian_page(snap, cfg, db_path={db_path!r})
"""


class AppointmentGuardianUITests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_ag_ui.db"
        initialize_database(self.db_path, seed_if_empty=True)
        patient = fetch_primary_patient(db_path=self.db_path)
        assert patient is not None
        self.patient_id = int(patient["id"])

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_create_appointment_real_rf_prediction_and_approval_rejection_ui(self) -> None:
        script = _build_guardian_page_script(str(self.db_path))
        at = AppTest.from_string(script, default_timeout=30)
        at.run()
        self.assertFalse(at.exception)

        # Legacy seeded appointments without scheduled_at show "Insufficient booking history".
        df_values = " ".join(
            " ".join(str(v) for v in df.value.to_numpy().ravel())
            for df in at.dataframe
        )
        captions = " ".join(c.value for c in at.caption)
        self.assertIn("Insufficient booking history", df_values)
        self.assertIn("not certainties", captions)

        # Create a new appointment with explicit booking and appointment timestamps.
        today = date.today()
        appt_date = today + timedelta(days=21)
        next(t for t in at.text_input if t.label == "Appointment Title").set_value(
            "Diabetes Lipid Follow-Up"
        )
        next(t for t in at.text_input if t.label == "Doctor Name").set_value("Dr. Maya Lin, MD")
        next(t for t in at.text_input if t.label == "Specialty").set_value(
            "Internal Medicine"
        )
        next(d for d in at.date_input if d.label == "Appointment Date").set_value(appt_date)
        next(tm for tm in at.time_input if tm.label == "Appointment Time").set_value(
            dt_time(10, 15)
        )
        next(d for d in at.date_input if d.label == "Booking Date").set_value(today)
        next(tm for tm in at.time_input if tm.label == "Booking Time").set_value(
            dt_time(8, 30)
        )

        create_btn = next(b for b in at.button if b.label == "Create Appointment")
        create_btn.click()
        at.run()
        self.assertFalse(at.exception)

        appts = fetch_appointments(self.patient_id, db_path=self.db_path)
        created = next(a for a in appts if a["title"] == "Diabetes Lipid Follow-Up")
        new_id = int(created["id"])
        self.assertEqual(created["patient_id"], self.patient_id)
        self.assertIsNotNone(created["scheduled_at"])

        # Assess the newly created appointment using the real Random Forest model.
        assess_new_btn = at.button(key="ag_assess_new_btn")
        assess_new_btn.click()
        at.run()
        self.assertFalse(at.exception)

        preds = fetch_appointment_predictions(self.patient_id, db_path=self.db_path)
        self.assertEqual(len(preds), 1)
        self.assertEqual(preds[0]["appointment_id"], new_id)
        self.assertEqual(preds[0]["model_version"], "rf-noshow-v1.0")
        self.assertIn(preds[0]["risk_level"], {"low", "medium", "high"})

        # Propose a reminder for approval and test Reject then Re-queue + Approve.
        at.button(key=f"ag_queue_{new_id}").click()
        at.run()
        self.assertFalse(at.exception)

        pending = fetch_pending_actions(
            patient_id=self.patient_id,
            status="pending_approval",
            db_path=self.db_path,
        )
        self.assertEqual(len(pending), 1)
        action_id_1 = int(pending[0]["id"])

        at.button(key=f"ag_reject_{action_id_1}").click()
        at.run()
        self.assertFalse(at.exception)
        rejected = fetch_pending_actions(patient_id=self.patient_id, db_path=self.db_path)
        self.assertEqual(rejected[0]["status"], "rejected")

        # Re-propose and approve -> approval records authorization only, sms_received remains 0.
        at.button(key=f"ag_queue_{new_id}").click()
        at.run()
        self.assertFalse(at.exception)
        pending_2 = fetch_pending_actions(
            patient_id=self.patient_id,
            status="pending_approval",
            db_path=self.db_path,
        )
        self.assertEqual(len(pending_2), 1)
        action_id_2 = int(pending_2[0]["id"])

        at.button(key=f"ag_approve_{action_id_2}").click()
        at.run()
        self.assertFalse(at.exception)

        all_actions = fetch_pending_actions(patient_id=self.patient_id, db_path=self.db_path)
        approved_row = next(a for a in all_actions if int(a["id"]) == action_id_2)
        self.assertEqual(approved_row["status"], "approved")

        appt_after = fetch_appointment_by_id(new_id, db_path=self.db_path)
        assert appt_after is not None
        self.assertEqual(appt_after["sms_received"], 0)

        # Assess All Upcoming Appointments across mixed legacy + new appointments.
        at.button(key="ag_assess_all_btn").click()
        at.run()
        self.assertFalse(at.exception)

        logs = fetch_agent_activity_logs(self.patient_id, db_path=self.db_path)
        self.assertTrue(any(log["agent_id"] == "agent_3" for log in logs))

    def test_analyze_stored_records_prefills_booking_form_cleanly(self) -> None:
        from unittest import mock

        script = _build_guardian_page_script(str(self.db_path))
        at = AppTest.from_string(script, default_timeout=30)
        at.run()
        self.assertFalse(at.exception)

        with mock.patch(
            "urllib.request.urlopen",
            side_effect=OSError("offline"),
        ):
            at.button(key="ag_analyze_records_btn").click().run()

        self.assertFalse(at.exception)
        rendered = " ".join(m.value for m in at.markdown)
        self.assertIn("When to Book:", rendered)
        self.assertIn("What to Improve & Prepare Before Next Appointment:", rendered)
        self.assertTrue(bool(at.text_input(key="ag_form_prep").value))


if __name__ == "__main__":
    unittest.main()
