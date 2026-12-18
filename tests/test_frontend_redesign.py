"""Tests for login, multi-profile family isolation, notifications, Home navigation, and Database Viewer."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

from streamlit.testing.v1 import AppTest

from database import (
    DEFAULT_DB_PATH,
    DEMO_ACCOUNT_EMAIL,
    DEMO_ACCOUNT_PASSWORD,
    authenticate_account,
    create_account,
    create_patient_profile,
    fetch_profiles_for_account,
    initialize_database,
    insert_appointment,
    insert_medication,
)
from services import (
    DATABASE_VIEWER_TABLES,
    _open_readonly_sqlite,
    delete_family_profile,
    fetch_readonly_table_preview,
    load_home_summary,
    load_profile_notifications,
)


class HomeAndDatabaseViewerServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_redesign.db"
        initialize_database(self.db_path, seed_if_empty=True)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_home_summary_reads_dynamic_sqlite_counts(self) -> None:
        summary = load_home_summary(db_path=self.db_path)
        self.assertEqual(summary.total_patients, 1)
        self.assertEqual(summary.total_medications, 5)
        self.assertEqual(summary.total_appointments, 4)
        self.assertEqual(summary.total_medical_documents, 5)
        self.assertEqual(summary.patient_name, "Eleanor Vance")
        self.assertFalse(summary.appointments_by_status.empty)

    def test_readonly_database_viewer_reads_all_tables_and_masks_contacts(self) -> None:
        self.assertEqual(
            DATABASE_VIEWER_TABLES,
            (
                "patients",
                "medications",
                "appointments",
                "medical_documents",
                "follow_up_tasks",
                "agent_activity_logs",
                "appointment_predictions",
                "pending_actions",
                "document_chunks",
                "chat_history",
            ),
        )
        for table_name in DATABASE_VIEWER_TABLES:
            with self.subTest(table=table_name):
                preview = fetch_readonly_table_preview(table_name, db_path=self.db_path)
                self.assertEqual(preview.table_name, table_name)
                self.assertGreaterEqual(preview.row_count, 0)
                self.assertTrue(len(preview.columns) >= 1)

        patients_preview = fetch_readonly_table_preview("patients", db_path=self.db_path)
        self.assertEqual(patients_preview.row_count, 1)
        row = patients_preview.dataframe.iloc[0]
        self.assertIn("***", str(row["phone"]))
        self.assertIn("***", str(row["email"]))
        self.assertIn("***", str(row["emergency_contact"]))

        unmasked_preview = fetch_readonly_table_preview(
            "patients", db_path=self.db_path, mask_contacts=False
        )
        self.assertEqual(
            str(unmasked_preview.dataframe.iloc[0]["email"]),
            "eleanor.vance@example.org",
        )

        with self.assertRaises(ValueError):
            fetch_readonly_table_preview("nonexistent_table", db_path=self.db_path)

    def test_readonly_sqlite_connection_rejects_modifications(self) -> None:
        with closing(_open_readonly_sqlite(self.db_path)) as conn:
            with self.assertRaises(sqlite3.OperationalError):
                conn.execute("DELETE FROM patients")
            with self.assertRaises(sqlite3.OperationalError):
                conn.execute("UPDATE medications SET status = 'inactive'")

    def test_one_login_multiple_family_profiles_and_strict_isolation(self) -> None:
        demo = authenticate_account(
            email=DEMO_ACCOUNT_EMAIL,
            password=DEMO_ACCOUNT_PASSWORD,
            db_path=self.db_path,
        )
        self.assertIsNotNone(demo)
        assert demo is not None
        demo_profiles = fetch_profiles_for_account(int(demo["id"]), db_path=self.db_path)
        self.assertEqual(len(demo_profiles), 1)
        self.assertEqual(demo_profiles[0]["full_name"], "Eleanor Vance")

        # Register a brand-new family account and add two family member profiles
        family = create_account(
            email="sharma@example.com",
            display_name="Sharma Family",
            password="securepassword",
            db_path=self.db_path,
        )
        self.assertIsNone(
            authenticate_account(
                email="sharma@example.com",
                password="wrongpassword",
                db_path=self.db_path,
            )
        )
        authed = authenticate_account(
            email="sharma@example.com",
            password="securepassword",
            db_path=self.db_path,
        )
        self.assertIsNotNone(authed)
        assert authed is not None

        mother = create_patient_profile(
            account_id=int(authed["id"]),
            full_name="Meera Sharma",
            relationship="Mother",
            age=62,
            blood_type="B+",
            allergies="Aspirin",
            db_path=self.db_path,
        )
        child = create_patient_profile(
            account_id=int(authed["id"]),
            full_name="Rohan Sharma",
            relationship="Child",
            age=10,
            blood_type="O+",
            db_path=self.db_path,
        )

        profiles = fetch_profiles_for_account(int(authed["id"]), db_path=self.db_path)
        self.assertEqual([p["full_name"] for p in profiles], ["Meera Sharma", "Rohan Sharma"])

        # Add clinical data strictly to Mother's profile
        insert_medication(
            patient_id=int(mother["id"]),
            medication_name="Atorvastatin",
            dosage="20 mg",
            frequency="Once daily",
            route="Oral",
            status="needs_review",
            db_path=self.db_path,
        )
        insert_appointment(
            patient_id=int(mother["id"]),
            title="Cardiology Review",
            provider_name="Dr. Kapoor",
            specialty="Cardiology",
            location="Wing A",
            scheduled_at="2026-12-10T10:00:00",
            appointment_at="2026-12-28T11:00:00",
            status="scheduled",
            db_path=self.db_path,
        )

        mother_summary = load_home_summary(
            db_path=self.db_path,
            account_id=int(authed["id"]),
            patient_id=int(mother["id"]),
        )
        child_summary = load_home_summary(
            db_path=self.db_path,
            account_id=int(authed["id"]),
            patient_id=int(child["id"]),
        )
        self.assertEqual(mother_summary.total_patients, 2)
        self.assertEqual(mother_summary.total_medications, 1)
        self.assertEqual(mother_summary.total_appointments, 1)
        self.assertEqual(child_summary.total_medications, 0)
        self.assertEqual(child_summary.total_appointments, 0)

        # Notifications reflect ONLY the active profile's items
        mother_notes = load_profile_notifications(int(mother["id"]), db_path=self.db_path)
        child_notes = load_profile_notifications(int(child["id"]), db_path=self.db_path)
        self.assertEqual(len(mother_notes), 2)
        self.assertEqual(len(child_notes), 0)

        # Scoped Database Viewer isolates records by active profile
        mother_meds_preview = fetch_readonly_table_preview(
            "medications",
            db_path=self.db_path,
            patient_id=int(mother["id"]),
            account_id=int(authed["id"]),
            mask_contacts=False,
        )
        child_meds_preview = fetch_readonly_table_preview(
            "medications",
            db_path=self.db_path,
            patient_id=int(child["id"]),
            account_id=int(authed["id"]),
            mask_contacts=False,
        )
        self.assertEqual(mother_meds_preview.row_count, 1)
        self.assertEqual(child_meds_preview.row_count, 0)

        # Cross-account delete guard: Demo account cannot delete Sharma Family profile
        self.assertIsNone(
            delete_family_profile(
                account_id=int(demo["id"]),
                patient_id=int(child["id"]),
                db_path=self.db_path,
            )
        )

        # Owning account deletes Child profile cleanly
        deleted = delete_family_profile(
            account_id=int(authed["id"]),
            patient_id=int(child["id"]),
            db_path=self.db_path,
            health_uploads_dir=Path(self._tmpdir.name) / "health_uploads",
            rx_uploads_dir=Path(self._tmpdir.name) / "rx_uploads",
            vector_dir=Path(self._tmpdir.name) / "vectors",
        )
        self.assertIsNotNone(deleted)
        assert deleted is not None
        self.assertEqual(deleted["full_name"], "Rohan Sharma")
        remaining = fetch_profiles_for_account(int(authed["id"]), db_path=self.db_path)
        self.assertEqual([p["full_name"] for p in remaining], ["Meera Sharma"])

    def test_profile_create_and_delete_ui_workflow(self) -> None:
        from database import create_account

        acct = create_account(
            email="ui_family@example.com",
            display_name="UI Test Family",
            password="testpassword1",
            db_path=self.db_path,
        )
        prof = create_patient_profile(
            account_id=int(acct["id"]),
            full_name="Vikram Rao",
            relationship="Father",
            age=65,
            db_path=self.db_path,
        )
        pid = int(prof["id"])

        script = f"""
from database import fetch_profiles_for_account
from views import render_profiles_page

acct = {acct!r}
profiles = fetch_profiles_for_account(int(acct["id"]), db_path={str(self.db_path)!r})
render_profiles_page(acct, profiles, db_path={str(self.db_path)!r})
"""
        at = AppTest.from_string(script, default_timeout=20)
        at.run()
        self.assertFalse(at.exception)
        self.assertIn("Vikram Rao", " ".join(m.value for m in at.markdown))

        # Click Delete -> Cancel does not delete
        at.button(key=f"profile_delete_{pid}").click().run()
        self.assertFalse(at.exception)
        at.button(key=f"profile_cancel_delete_{pid}").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(fetch_profiles_for_account(int(acct["id"]), db_path=self.db_path)), 1)

        # Click Delete -> Confirm Delete removes the profile
        at.button(key=f"profile_delete_{pid}").click().run()
        at.button(key=f"profile_confirm_delete_{pid}").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(fetch_profiles_for_account(int(acct["id"]), db_path=self.db_path), [])


class SimplifiedNavigationAndViewerUITests(unittest.TestCase):
    def test_login_home_notifications_agent_buttons_and_database_viewer_ui(self) -> None:
        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        expected_summary = load_home_summary(db_path=DEFAULT_DB_PATH, account_id=1, patient_id=1)

        # Initial visit opens Login screen
        at = AppTest.from_file(app_path, default_timeout=20)
        at.run()
        self.assertFalse(at.exception)
        login_html = " ".join(m.value for m in at.markdown)
        self.assertIn("Sign in to manage your family", login_html)

        # Log in with demo family account -> lands on Home with Profile + Notifications + Metrics
        at.button(key="auth_demo_login_btn").click().run()
        self.assertFalse(at.exception)
        rendered_html = " ".join(m.value for m in at.markdown)
        self.assertIn("MediTrack", rendered_html)
        self.assertIn("Your Personal Healthcare Coordination Assistant", rendered_html)
        self.assertIn("Eleanor Vance", rendered_html)
        self.assertIn("Notifications", rendered_html)
        self.assertIn("Total Patients", rendered_html)
        self.assertIn(f">{expected_summary.total_patients}<", rendered_html)
        self.assertIn(f">{expected_summary.total_medications}<", rendered_html)
        self.assertIn(f">{expected_summary.total_appointments}<", rendered_html)
        self.assertIn(f">{expected_summary.total_medical_documents}<", rendered_html)

        # Home agent buttons navigate cleanly across all three agents
        for btn_key, expected_title in (
            ("home_open_rx", "Prescription Intelligence"),
            ("home_open_ag", "Appointment Guardian"),
            ("home_open_phm", "Personal Health Memory"),
        ):
            nav_at = AppTest.from_file(app_path, default_timeout=20)
            nav_at.run()
            nav_at.button(key="auth_demo_login_btn").click().run()
            nav_at.button(key=btn_key).click().run()
            self.assertFalse(nav_at.exception)
            page_html = " ".join(m.value for m in nav_at.markdown)
            self.assertIn(expected_title, page_html)

        # Top View Database button opens MediTrack Database and inspects all 10 tables
        at.button(key="top_view_database_btn").click().run()
        self.assertFalse(at.exception)
        viewer_html = " ".join(m.value for m in at.markdown)
        self.assertIn("MediTrack Database", viewer_html)

        for table_name in DATABASE_VIEWER_TABLES:
            with self.subTest(viewer_table=table_name):
                at.selectbox(key="db_viewer_table_select").select(table_name).run()
                self.assertFalse(at.exception)
                html_text = " ".join(m.value for m in at.markdown)
                self.assertIn(table_name, html_text)

        # Close Viewer returns cleanly to Home
        at.button(key="db_viewer_close_btn").click().run()
        self.assertFalse(at.exception)
        back_html = " ".join(m.value for m in at.markdown)
        self.assertIn("Your Personal Healthcare Coordination Assistant", back_html)

        # Open Family Profiles page cleanly
        at.button(key="home_manage_profiles_btn").click().run()
        self.assertFalse(at.exception)
        prof_html = " ".join(m.value for m in at.markdown)
        self.assertIn("Family Profiles", prof_html)
        self.assertIn("Add Family Member Profile", prof_html)

        # Sign Out returns to Login screen
        at.button(key="auth_logout_btn").click().run()
        self.assertFalse(at.exception)
        logged_out_html = " ".join(m.value for m in at.markdown)
        self.assertIn("Sign in to manage your family", logged_out_html)

    def test_full_app_create_and_delete_profile_no_widget_state_error(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = Path(tmpdir) / "app_profiles.db"
            initialize_database(tmp_db, seed_if_empty=True)

            with mock.patch("database.DEFAULT_DB_PATH", tmp_db):
                app_script = f"""
import database
import app

database.DEFAULT_DB_PATH = {str(tmp_db)!r}
app.DEFAULT_DB_PATH = {str(tmp_db)!r}
app.main()
"""
                at = AppTest.from_string(app_script, default_timeout=20)
                at.run()
                self.assertFalse(at.exception)

                # Log in via Demo Family Account and open Profiles page
                at.button(key="auth_demo_login_btn").click().run()
                at.button(key="nav_manage_profiles_btn").click().run()
                self.assertFalse(at.exception)

                # Fill and submit Add Family Member Profile form inside full app.py
                at.text_input(key="prof_full_name").set_value("Ananya Rao")
                at.selectbox(key="prof_relationship").select("Child")
                form_submit = next(
                    b for b in at.button if b.label == "Create Profile"
                )
                form_submit.click().run()
                self.assertFalse(at.exception, msg=f"Create Profile raised: {at.exception}")
                home_html = " ".join(m.value for m in at.markdown)
                self.assertIn("Ananya Rao", home_html)

                # Switch back to Profiles and delete the newly created active profile
                at.button(key="nav_manage_profiles_btn").click().run()
                created_prof = next(
                    p
                    for p in fetch_profiles_for_account(1, db_path=tmp_db)
                    if p["full_name"] == "Ananya Rao"
                )
                new_pid = int(created_prof["id"])
                at.button(key=f"profile_delete_{new_pid}").click().run()
                at.button(key=f"profile_confirm_delete_{new_pid}").click().run()
                self.assertFalse(at.exception, msg=f"Delete Profile raised: {at.exception}")

    def test_sidebar_and_agent_connect_ollama_buttons_update_status(self) -> None:
        import io
        import json
        from unittest import mock
        import urllib.error

        class _MockResp(io.BytesIO):
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return None

        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        at = AppTest.from_file(app_path, default_timeout=20)

        with mock.patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError(ConnectionRefusedError("refused")),
        ):
            at.run()
            at.button(key="auth_demo_login_btn").click().run()
            self.assertFalse(at.exception)
            connect_btn = at.button(key="sidebar_connect_ollama_btn")
            self.assertEqual(connect_btn.label, "Connect Ollama")

        with (
            mock.patch("shutil.which", return_value="ollama"),
            mock.patch("subprocess.Popen"),
            mock.patch(
                "urllib.request.urlopen",
                side_effect=lambda req, timeout=0: _MockResp(
                    json.dumps({"models": [{"name": "qwen3:4b"}]}).encode("utf-8")
                ),
            ),
        ):
            at.button(key="sidebar_connect_ollama_btn").click().run()
            self.assertFalse(at.exception)
            at.sidebar.radio[0].set_value("Prescription Intelligence").run()
            self.assertFalse(at.exception)
            rendered = " ".join(
                [m.value for m in at.markdown] + [c.value for c in at.caption]
            )
            self.assertIn("Ollama Connected", rendered)
            self.assertIn("Local AI Ready", rendered)


if __name__ == "__main__":
    unittest.main()
