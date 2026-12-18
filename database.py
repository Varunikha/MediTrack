"""SQLite persistence layer and synthetic demonstration seed data for MediTrack."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
from pathlib import Path
import secrets
import sqlite3
from typing import Any, Iterator

from config import DEFAULT_MODEL

DEFAULT_DB_PATH = Path(__file__).resolve().with_name("meditrack.db")
DEMO_ACCOUNT_EMAIL = "demo@meditrack.local"
DEMO_ACCOUNT_PASSWORD = "meditrack123"
DEMO_ACCOUNT_NAME = "Vance Family"

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS accounts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    password_salt TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS patients (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id INTEGER REFERENCES accounts(id) ON DELETE CASCADE,
    relationship TEXT NOT NULL DEFAULT 'Self',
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

CREATE TABLE IF NOT EXISTS medications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL,
    medication_name TEXT NOT NULL,
    dosage TEXT NOT NULL,
    frequency TEXT NOT NULL,
    route TEXT NOT NULL,
    prescriber TEXT NOT NULL,
    indication TEXT NOT NULL,
    start_date TEXT NOT NULL,
    end_date TEXT,
    next_refill_date TEXT,
    adherence_pct REAL NOT NULL DEFAULT 100.0,
    status TEXT NOT NULL DEFAULT 'active',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS appointments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    provider_name TEXT NOT NULL,
    specialty TEXT NOT NULL,
    location TEXT NOT NULL,
    scheduled_at TEXT,
    appointment_at TEXT NOT NULL,
    duration_minutes INTEGER NOT NULL DEFAULT 30,
    appointment_type TEXT NOT NULL DEFAULT 'Follow-up',
    -- 0 indicates SMS delivery is not recorded / unknown for legacy rows; approval never implies delivery.
    sms_received INTEGER NOT NULL DEFAULT 0,
    prep_instructions TEXT NOT NULL DEFAULT '',
    risk_level TEXT NOT NULL DEFAULT 'low',
    status TEXT NOT NULL DEFAULT 'scheduled',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS appointment_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    appointment_id INTEGER NOT NULL,
    patient_id INTEGER NOT NULL,
    no_show_probability REAL NOT NULL,
    risk_level TEXT NOT NULL,
    contributing_factors_json TEXT NOT NULL,
    explanation_text TEXT NOT NULL,
    recommended_action TEXT NOT NULL,
    model_version TEXT NOT NULL,
    predicted_at TEXT NOT NULL,
    FOREIGN KEY (appointment_id) REFERENCES appointments(id) ON DELETE CASCADE,
    FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS pending_actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_id TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    patient_id INTEGER NOT NULL,
    appointment_id INTEGER,
    action_type TEXT NOT NULL,
    proposed_message TEXT NOT NULL,
    rationale TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending_approval',
    approved_by TEXT,
    created_at TEXT NOT NULL,
    reviewed_at TEXT,
    FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE CASCADE,
    FOREIGN KEY (appointment_id) REFERENCES appointments(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS medical_documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    document_type TEXT NOT NULL,
    source_provider TEXT NOT NULL,
    document_date TEXT NOT NULL,
    summary TEXT NOT NULL,
    extracted_tags TEXT NOT NULL DEFAULT '',
    file_ref TEXT NOT NULL DEFAULT '',
    file_hash TEXT,
    page_count INTEGER NOT NULL DEFAULT 1,
    extracted_text TEXT,
    extraction_method TEXT,
    status TEXT NOT NULL DEFAULT 'indexed',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id TEXT PRIMARY KEY,
    vector_id INTEGER UNIQUE NOT NULL,
    document_id INTEGER NOT NULL,
    patient_id INTEGER NOT NULL,
    filename TEXT NOT NULL,
    page_number INTEGER NOT NULL DEFAULT 1,
    section_title TEXT,
    chunk_index INTEGER NOT NULL,
    chunk_text TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (document_id) REFERENCES medical_documents(id) ON DELETE CASCADE,
    FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chat_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL,
    agent_id TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    citations_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS follow_up_tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    category TEXT NOT NULL,
    due_date TEXT NOT NULL,
    priority TEXT NOT NULL DEFAULT 'medium',
    assigned_to TEXT NOT NULL,
    source_context TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS agent_activity_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL,
    agent_id TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    model_name TEXT NOT NULL DEFAULT 'qwen3:4b',
    action TEXT NOT NULL,
    summary TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'completed',
    latency_ms INTEGER,
    structured_payload TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_medications_patient ON medications(patient_id);
CREATE INDEX IF NOT EXISTS idx_appointments_patient ON appointments(patient_id, appointment_at);
CREATE INDEX IF NOT EXISTS idx_documents_patient ON medical_documents(patient_id, document_date);
CREATE INDEX IF NOT EXISTS idx_follow_ups_patient ON follow_up_tasks(patient_id, due_date);
CREATE INDEX IF NOT EXISTS idx_agent_logs_patient ON agent_activity_logs(patient_id, created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_appt ON appointment_predictions(appointment_id, predicted_at);
CREATE INDEX IF NOT EXISTS idx_pending_actions_patient ON pending_actions(patient_id, status);
CREATE INDEX IF NOT EXISTS idx_doc_chunks_patient ON document_chunks(patient_id, document_id);
CREATE INDEX IF NOT EXISTS idx_doc_chunks_vector ON document_chunks(vector_id);
CREATE INDEX IF NOT EXISTS idx_chat_history_patient ON chat_history(patient_id, id);
"""


def _apply_additive_migrations(conn: sqlite3.Connection) -> None:
    """Apply non-destructive schema additions to existing MediTrack SQLite tables."""
    appt_cols = {
        row["name"]
        for row in conn.execute("PRAGMA table_info(appointments)").fetchall()
    }
    if "scheduled_at" not in appt_cols:
        # Leave existing appointments.scheduled_at NULL so unavailable booking times are never fabricated.
        conn.execute("ALTER TABLE appointments ADD COLUMN scheduled_at TEXT;")
    if "sms_received" not in appt_cols:
        # Existing rows default to 0 (unknown / not recorded).
        conn.execute(
            "ALTER TABLE appointments ADD COLUMN sms_received INTEGER NOT NULL DEFAULT 0;"
        )
    if "appointment_type" not in appt_cols:
        conn.execute(
            "ALTER TABLE appointments ADD COLUMN appointment_type TEXT NOT NULL DEFAULT 'Follow-up';"
        )

    doc_cols = {
        row["name"]
        for row in conn.execute("PRAGMA table_info(medical_documents)").fetchall()
    }
    if "file_hash" not in doc_cols:
        conn.execute("ALTER TABLE medical_documents ADD COLUMN file_hash TEXT;")
    if "page_count" not in doc_cols:
        conn.execute(
            "ALTER TABLE medical_documents ADD COLUMN page_count INTEGER NOT NULL DEFAULT 1;"
        )
    if "extracted_text" not in doc_cols:
        conn.execute("ALTER TABLE medical_documents ADD COLUMN extracted_text TEXT;")
    if "extraction_method" not in doc_cols:
        conn.execute("ALTER TABLE medical_documents ADD COLUMN extraction_method TEXT;")

    patient_cols = {
        row["name"]
        for row in conn.execute("PRAGMA table_info(patients)").fetchall()
    }
    if "account_id" not in patient_cols:
        conn.execute(
            "ALTER TABLE patients ADD COLUMN account_id INTEGER REFERENCES accounts(id) ON DELETE CASCADE;"
        )
    if "relationship" not in patient_cols:
        conn.execute(
            "ALTER TABLE patients ADD COLUMN relationship TEXT NOT NULL DEFAULT 'Self';"
        )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_patients_account ON patients(account_id);")


def _hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    """Hash a password with PBKDF2-HMAC-SHA256 and a per-account random salt."""
    active_salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        active_salt.encode("utf-8"),
        120_000,
    ).hex()
    return digest, active_salt


def _verify_password(password: str, expected_hash: str, salt: str) -> bool:
    """Constant-time verification of a password against its PBKDF2-HMAC-SHA256 digest."""
    computed_hash, _ = _hash_password(password, salt=salt)
    return hmac.compare_digest(computed_hash, expected_hash)


def _ensure_demo_account_attached(conn: sqlite3.Connection) -> int | None:
    """Ensure the demo family account exists and owns any legacy unattached patients."""
    unattached = conn.execute(
        "SELECT COUNT(*) FROM patients WHERE account_id IS NULL"
    ).fetchone()[0]
    row = conn.execute(
        "SELECT id FROM accounts WHERE email = ?",
        (DEMO_ACCOUNT_EMAIL,),
    ).fetchone()

    if row is None and unattached == 0:
        total_accounts = conn.execute("SELECT COUNT(*) FROM accounts").fetchone()[0]
        if total_accounts > 0:
            return None

    if row is None:
        now = _utc_now_iso()
        pwd_hash, pwd_salt = _hash_password(DEMO_ACCOUNT_PASSWORD)
        cur = conn.execute(
            """
            INSERT INTO accounts (email, display_name, password_hash, password_salt, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (DEMO_ACCOUNT_EMAIL, DEMO_ACCOUNT_NAME, pwd_hash, pwd_salt, now),
        )
        demo_id = int(cur.lastrowid)
    else:
        demo_id = int(row["id"])

    if unattached > 0:
        conn.execute(
            "UPDATE patients SET account_id = ? WHERE account_id IS NULL",
            (demo_id,),
        )
    return demo_id


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@contextmanager
def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with foreign keys enabled and dict-like row access."""
    path_str = str(db_path)
    if path_str != ":memory:":
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path_str)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialize_database(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    seed_if_empty: bool = True,
) -> None:
    """Create all MediTrack tables, apply additive migrations, and optionally seed once."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        _apply_additive_migrations(conn)
        if seed_if_empty:
            count = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
            if count == 0:
                seed_demo_data(conn)
            _ensure_demo_account_attached(conn)


def seed_demo_data(conn: sqlite3.Connection) -> int:
    """Populate SQLite with synthetic demonstration data for one patient."""
    now = _utc_now_iso()
    cursor = conn.execute(
        """
        INSERT INTO patients (
            mrn, full_name, date_of_birth, age, gender, blood_type,
            primary_physician, phone, email, allergies, chronic_conditions,
            emergency_contact, status, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "MT-2026-0418",
            "Eleanor Vance",
            "1968-05-14",
            58,
            "Female",
            "O+",
            "Dr. Maya Lin, MD (Internal Medicine)",
            "(555) 284-9102",
            "eleanor.vance@example.org",
            "Penicillin (rash), Sulfa drugs (hives)",
            "Type 2 Diabetes Mellitus, Essential Hypertension, Hyperlipidemia",
            "Marcus Vance (Spouse) - (555) 284-9199",
            "active",
            "2026-11-02T09:00:00Z",
            now,
        ),
    )
    patient_id = int(cursor.lastrowid)

    medications = [
        (
            patient_id,
            "Metformin ER",
            "500 mg",
            "Twice daily with meals",
            "Oral",
            "Dr. Maya Lin, MD",
            "Type 2 Diabetes Mellitus",
            "2025-03-10",
            None,
            "2026-12-22",
            94.0,
            "active",
            "Morning and evening doses; monitor renal function annually.",
            "2026-11-02T09:10:00Z",
            now,
        ),
        (
            patient_id,
            "Lisinopril",
            "20 mg",
            "Once daily in the morning",
            "Oral",
            "Dr. Arjun Patel, MD",
            "Essential Hypertension",
            "2024-08-19",
            None,
            "2026-12-28",
            97.5,
            "active",
            "Monitor home blood pressure daily; target <130/80 mmHg.",
            "2026-11-02T09:12:00Z",
            now,
        ),
        (
            patient_id,
            "Atorvastatin",
            "40 mg",
            "Once daily at bedtime",
            "Oral",
            "Dr. Arjun Patel, MD",
            "Hyperlipidemia",
            "2024-08-19",
            None,
            "2027-01-05",
            91.0,
            "active",
            "Check lipid panel prior to next cardiology review.",
            "2026-11-02T09:14:00Z",
            now,
        ),
        (
            patient_id,
            "Empagliflozin",
            "10 mg",
            "Once daily in the morning",
            "Oral",
            "Dr. Elena Rostova, MD",
            "Glycemic & Cardiorenal Protection",
            "2026-09-15",
            None,
            "2026-12-18",
            84.0,
            "needs_review",
            "Refill due in 4 days; confirm hydration guidance and eGFR.",
            "2026-11-02T09:16:00Z",
            now,
        ),
        (
            patient_id,
            "Vitamin D3",
            "2000 IU",
            "Once daily with food",
            "Oral",
            "Dr. Maya Lin, MD",
            "Vitamin D Insufficiency",
            "2026-01-20",
            None,
            "2027-02-01",
            89.0,
            "active",
            "Maintenance supplementation; recheck 25-OH Vitamin D in Q1.",
            "2026-11-02T09:18:00Z",
            now,
        ),
    ]
    conn.executemany(
        """
        INSERT INTO medications (
            patient_id, medication_name, dosage, frequency, route, prescriber,
            indication, start_date, end_date, next_refill_date, adherence_pct,
            status, notes, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        medications,
    )

    appointments = [
        (
            patient_id,
            "Fasting Metabolic & HbA1c Blood Draw",
            "MetroLab Diagnostics",
            "Laboratory",
            "Suite 110, Northgate Medical Plaza",
            "2026-12-16 08:15",
            20,
            "Fast for 10 hours (water allowed). Take morning Lisinopril with water.",
            "medium",
            "confirmed",
            "Required before endocrinology consultation.",
            "2026-11-28T10:00:00Z",
            now,
        ),
        (
            patient_id,
            "Endocrinology Glycemic Review",
            "Dr. Elena Rostova, MD",
            "Endocrinology",
            "Pavilion B, Room 304",
            "2026-12-19 10:30",
            45,
            "Bring 14-day CGM / glucometer summary and current medication list.",
            "medium",
            "scheduled",
            "Evaluate Empagliflozin response and HbA1c trend.",
            "2026-12-01T14:20:00Z",
            now,
        ),
        (
            patient_id,
            "Preventive Cardiology Follow-Up",
            "Dr. Arjun Patel, MD",
            "Cardiology",
            "Heart & Vascular Center, Floor 4",
            "2026-12-29 14:00",
            30,
            "Bring home blood pressure log (past 30 days).",
            "low",
            "scheduled",
            "Routine BP and lipid management check.",
            "2026-12-03T11:05:00Z",
            now,
        ),
        (
            patient_id,
            "Primary Care Annual Wellness Visit",
            "Dr. Maya Lin, MD",
            "Internal Medicine",
            "Primary Care Clinic, Suite 202",
            "2026-11-18 09:00",
            45,
            "Completed routine vitals, immunization check, and care plan review.",
            "low",
            "completed",
            "BP 128/78 mmHg; referred for Q4 metabolic lab panel.",
            "2026-11-05T08:30:00Z",
            now,
        ),
    ]
    conn.executemany(
        """
        INSERT INTO appointments (
            patient_id, title, provider_name, specialty, location,
            appointment_at, duration_minutes, prep_instructions, risk_level,
            status, notes, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        appointments,
    )

    documents = [
        (
            patient_id,
            "Comprehensive Metabolic Panel & Lipid Profile",
            "Lab Report",
            "MetroLab Diagnostics",
            "2026-11-19",
            "Fasting glucose 134 mg/dL, eGFR 74 mL/min/1.73m2, LDL 86 mg/dL, K+ 4.3 mEq/L.",
            "glucose,eGFR,LDL,potassium,metabolic",
            "records/cmp_lipid_2026_11_19.pdf",
            "verified",
            "2026-11-19T16:40:00Z",
            now,
        ),
        (
            patient_id,
            "HbA1c Trend Report (Q4 2026)",
            "Lab Report",
            "MetroLab Diagnostics",
            "2026-11-19",
            "HbA1c improved from 7.6% to 7.1% over 3 months following Empagliflozin initiation.",
            "HbA1c,diabetes,glycemic_control",
            "records/hba1c_2026_11_19.pdf",
            "verified",
            "2026-11-19T16:45:00Z",
            now,
        ),
        (
            patient_id,
            "Internal Medicine Wellness Consult Note",
            "Clinical Note",
            "Dr. Maya Lin, MD",
            "2026-11-18",
            "Stable BP at 128/78 mmHg; ordered December fasting panel and ophthalmology screening.",
            "hypertension,wellness,orders",
            "records/pcp_note_2026_11_18.pdf",
            "indexed",
            "2026-11-18T12:15:00Z",
            now,
        ),
        (
            patient_id,
            "Cardiology Medication & Risk Summary",
            "Clinical Note",
            "Dr. Arjun Patel, MD",
            "2026-10-12",
            "Continued Lisinopril 20 mg and Atorvastatin 40 mg; low short-term ASCVD progression risk.",
            "cardiology,statin,ACE_inhibitor",
            "records/cardio_summary_2026_10_12.pdf",
            "indexed",
            "2026-10-12T15:30:00Z",
            now,
        ),
        (
            patient_id,
            "Transthoracic Echocardiogram Report",
            "Imaging",
            "Heart & Vascular Imaging Center",
            "2026-09-28",
            "Normal LVEF (62%), mild concentric LV remodeling, no significant valvular disease.",
            "echocardiogram,LVEF,imaging",
            "records/echo_2026_09_28.pdf",
            "pending_review",
            "2026-09-28T17:10:00Z",
            now,
        ),
    ]
    conn.executemany(
        """
        INSERT INTO medical_documents (
            patient_id, title, document_type, source_provider, document_date,
            summary, extracted_tags, file_ref, status, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        documents,
    )

    follow_ups = [
        (
            patient_id,
            "Confirm Empagliflozin 10 mg refill authorization",
            "Medication Check",
            "2026-12-15",
            "high",
            "Prescription Intelligence",
            "Refill due 2026-12-18; requires active prescription check.",
            "pending",
            "2026-12-10T09:00:00Z",
            now,
        ),
        (
            patient_id,
            "Complete 10-hour fasting preparation before blood draw",
            "Lab Order",
            "2026-12-16",
            "high",
            "Appointment Guardian",
            "MetroLab Diagnostics fasting draw scheduled for 2026-12-16 08:15.",
            "in_progress",
            "2026-12-11T10:30:00Z",
            now,
        ),
        (
            patient_id,
            "Upload 14-day home blood pressure log",
            "Monitoring",
            "2026-12-18",
            "medium",
            "Care Continuity",
            "Requested by Dr. Patel prior to December cardiology review.",
            "pending",
            "2026-12-08T13:00:00Z",
            now,
        ),
        (
            patient_id,
            "Schedule annual diabetic retinal screening",
            "Referral",
            "2026-12-12",
            "medium",
            "Care Continuity",
            "Ordered during November primary care wellness visit.",
            "overdue",
            "2026-11-20T11:00:00Z",
            now,
        ),
        (
            patient_id,
            "Verify Penicillin & Sulfa allergy flags across records",
            "Medication Check",
            "2026-12-05",
            "low",
            "Personal Health Memory",
            "Cross-checked EHR allergy list against pharmacy profile.",
            "completed",
            "2026-11-25T15:00:00Z",
            now,
        ),
    ]
    conn.executemany(
        """
        INSERT INTO follow_up_tasks (
            patient_id, title, category, due_date, priority, assigned_to,
            source_context, status, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        follow_ups,
    )

    agent_logs = [
        (
            patient_id,
            "agent_1",
            "Prescription Intelligence",
            DEFAULT_MODEL,
            "Medication refill & adherence audit",
            "Flagged Empagliflozin 10 mg refill due on 2026-12-18 with 84.0% adherence.",
            "warning",
            412,
            json.dumps(
                {
                    "medication": "Empagliflozin 10 mg",
                    "next_refill_date": "2026-12-18",
                    "adherence_pct": 84.0,
                    "status": "needs_review",
                }
            ),
            "2026-12-14T08:30:00Z",
        ),
        (
            patient_id,
            "agent_3",
            "Appointment Guardian",
            DEFAULT_MODEL,
            "Pre-visit preparation check",
            "Verified fasting instructions for 2026-12-16 MetroLab blood draw.",
            "completed",
            365,
            json.dumps(
                {
                    "appointment": "Fasting Metabolic & HbA1c Blood Draw",
                    "appointment_at": "2026-12-16 08:15",
                    "fasting_hours": 10,
                }
            ),
            "2026-12-14T09:15:00Z",
        ),
        (
            patient_id,
            "agent_2",
            "Care Continuity",
            DEFAULT_MODEL,
            "Follow-up gap detection",
            "Identified 1 overdue referral task: annual diabetic retinal screening.",
            "warning",
            389,
            json.dumps(
                {
                    "overdue_tasks": 1,
                    "task": "Schedule annual diabetic retinal screening",
                    "due_date": "2026-12-12",
                }
            ),
            "2026-12-14T10:05:00Z",
        ),
        (
            patient_id,
            "agent_4",
            "Personal Health Memory",
            DEFAULT_MODEL,
            "Clinical record indexing",
            "Indexed 5 clinical documents including Q4 HbA1c trend (7.1%).",
            "completed",
            298,
            json.dumps(
                {
                    "indexed_documents": 5,
                    "latest_hba1c": "7.1%",
                    "pending_review": 1,
                }
            ),
            "2026-12-14T11:20:00Z",
        ),
        (
            patient_id,
            "agent_1",
            "Prescription Intelligence",
            DEFAULT_MODEL,
            "Allergy cross-reference",
            "Confirmed zero Penicillin or Sulfa conflicts across 5 active medications.",
            "completed",
            274,
            json.dumps(
                {
                    "allergies_checked": ["Penicillin", "Sulfa drugs"],
                    "conflicts_found": 0,
                }
            ),
            "2026-12-13T16:45:00Z",
        ),
    ]
    conn.executemany(
        """
        INSERT INTO agent_activity_logs (
            patient_id, agent_id, agent_name, model_name, action, summary,
            status, latency_ms, structured_payload, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        agent_logs,
    )
    return patient_id


def _rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(row) for row in rows]


def fetch_primary_patient(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    """Fetch the primary active patient record from SQLite."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM patients ORDER BY id ASC LIMIT 1"
        ).fetchone()
        return dict(row) if row is not None else None


def fetch_medications(
    patient_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch all medications for a patient ordered by status and next refill date."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM medications
            WHERE patient_id = ?
            ORDER BY CASE status WHEN 'needs_review' THEN 0 WHEN 'active' THEN 1 ELSE 2 END,
                     COALESCE(next_refill_date, '9999-12-31') ASC
            """,
            (patient_id,),
        ).fetchall()
        return _rows_to_dicts(rows)


def fetch_appointments(
    patient_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch all appointments for a patient ordered chronologically."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM appointments
            WHERE patient_id = ?
            ORDER BY appointment_at ASC
            """,
            (patient_id,),
        ).fetchall()
        return _rows_to_dicts(rows)


def fetch_medical_documents(
    patient_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch all medical documents for a patient newest first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM medical_documents
            WHERE patient_id = ?
            ORDER BY document_date DESC, id DESC
            """,
            (patient_id,),
        ).fetchall()
        return _rows_to_dicts(rows)


def fetch_follow_up_tasks(
    patient_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch all follow-up tasks for a patient ordered by urgency and due date."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM follow_up_tasks
            WHERE patient_id = ?
            ORDER BY CASE status
                         WHEN 'overdue' THEN 0
                         WHEN 'pending' THEN 1
                         WHEN 'in_progress' THEN 2
                         ELSE 3
                     END,
                     due_date ASC
            """,
            (patient_id,),
        ).fetchall()
        return _rows_to_dicts(rows)


def update_follow_up_status(
    task_id: int,
    status: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Update the status of a follow-up task in SQLite."""
    valid = {"pending", "in_progress", "completed", "overdue"}
    if status not in valid:
        raise ValueError(f"Invalid follow-up status '{status}'. Expected one of {sorted(valid)}.")
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE follow_up_tasks SET status = ?, updated_at = ? WHERE id = ?",
            (status, _utc_now_iso(), task_id),
        )


def fetch_agent_activity_logs(
    patient_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch recent agent activity logs newest first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM agent_activity_logs
            WHERE patient_id = ?
            ORDER BY created_at DESC, id DESC
            """,
            (patient_id,),
        ).fetchall()
        return _rows_to_dicts(rows)


def record_agent_activity(
    *,
    patient_id: int,
    agent_id: str,
    agent_name: str,
    model_name: str,
    action: str,
    summary: str,
    status: str,
    latency_ms: int | None = None,
    structured_payload: dict[str, Any] | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Insert a new agent activity log entry into SQLite."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO agent_activity_logs (
                patient_id, agent_id, agent_name, model_name, action,
                summary, status, latency_ms, structured_payload, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                patient_id,
                agent_id,
                agent_name,
                model_name,
                action,
                summary,
                status,
                latency_ms,
                json.dumps(structured_payload or {}),
                _utc_now_iso(),
            ),
        )
        return int(cursor.lastrowid)


def insert_medication(
    *,
    patient_id: int,
    medication_name: str,
    dosage: str,
    frequency: str,
    route: str,
    prescriber: str = "",
    indication: str = "",
    start_date: str | None = None,
    end_date: str | None = None,
    next_refill_date: str | None = None,
    adherence_pct: float = 100.0,
    status: str = "active",
    notes: str = "",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Insert a verified medication record into SQLite using parameterized SQL."""
    required_values = {
        "medication_name": medication_name,
        "dosage": dosage,
        "frequency": frequency,
        "route": route,
    }
    missing = [name for name, val in required_values.items() if not isinstance(val, str) or not val.strip()]
    if missing:
        raise ValueError(
            f"Cannot save medication without verified field(s): {', '.join(missing)}."
        )

    valid_statuses = {"active", "completed", "paused", "needs_review"}
    if status not in valid_statuses:
        raise ValueError(
            f"Invalid medication status '{status}'. Expected one of {sorted(valid_statuses)}."
        )

    now = _utc_now_iso()
    effective_start = (
        start_date.strip()
        if isinstance(start_date, str) and start_date.strip()
        else now[:10]
    )

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO medications (
                patient_id, medication_name, dosage, frequency, route, prescriber,
                indication, start_date, end_date, next_refill_date, adherence_pct,
                status, notes, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                patient_id,
                medication_name.strip(),
                dosage.strip(),
                frequency.strip(),
                route.strip(),
                prescriber.strip(),
                indication.strip(),
                effective_start,
                end_date.strip() if isinstance(end_date, str) and end_date.strip() else None,
                next_refill_date.strip()
                if isinstance(next_refill_date, str) and next_refill_date.strip()
                else None,
                float(adherence_pct),
                status,
                notes.strip(),
                now,
                now,
            ),
        )
        return int(cursor.lastrowid)


def insert_medical_document(
    *,
    patient_id: int,
    title: str,
    document_type: str,
    source_provider: str = "",
    document_date: str | None = None,
    summary: str = "",
    extracted_tags: str = "",
    file_ref: str = "",
    file_hash: str | None = None,
    page_count: int = 1,
    extracted_text: str | None = None,
    extraction_method: str | None = None,
    status: str = "indexed",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Insert a medical document record into SQLite using parameterized SQL."""
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Medical document 'title' must be non-empty.")
    if not isinstance(document_type, str) or not document_type.strip():
        raise ValueError("Medical document 'document_type' must be non-empty.")

    valid_statuses = {"indexed", "pending_review", "verified"}
    if status not in valid_statuses:
        raise ValueError(
            f"Invalid document status '{status}'. Expected one of {sorted(valid_statuses)}."
        )

    now = _utc_now_iso()
    effective_date = (
        document_date.strip()
        if isinstance(document_date, str) and document_date.strip()
        else now[:10]
    )

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO medical_documents (
                patient_id, title, document_type, source_provider, document_date,
                summary, extracted_tags, file_ref, file_hash, page_count,
                extracted_text, extraction_method, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                patient_id,
                title.strip(),
                document_type.strip(),
                source_provider.strip(),
                effective_date,
                summary.strip(),
                extracted_tags.strip(),
                file_ref.strip(),
                file_hash.strip() if isinstance(file_hash, str) and file_hash.strip() else None,
                int(max(1, page_count)),
                extracted_text,
                extraction_method,
                status,
                now,
                now,
            ),
        )
        return int(cursor.lastrowid)


def fetch_medical_document_by_id(
    document_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Fetch a single medical document row by primary key."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM medical_documents WHERE id = ?",
            (int(document_id),),
        ).fetchone()
        return dict(row) if row is not None else None


def fetch_medical_document_by_hash(
    *,
    patient_id: int,
    file_hash: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Fetch an existing medical document for a specific patient by SHA-256 hash."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT * FROM medical_documents
            WHERE patient_id = ? AND file_hash = ?
            ORDER BY id DESC LIMIT 1
            """,
            (int(patient_id), file_hash),
        ).fetchone()
        return dict(row) if row is not None else None


def get_max_vector_id(db_path: Path | str = DEFAULT_DB_PATH) -> int:
    """Return the highest assigned FAISS vector_id across document_chunks."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT COALESCE(MAX(vector_id), -1) AS max_id FROM document_chunks"
        ).fetchone()
        return int(row["max_id"]) if row is not None else -1


def save_document_chunks(
    chunks: list[dict[str, Any]],
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Persist document chunks and vector IDs into SQLite."""
    if not chunks:
        return
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO document_chunks (
                chunk_id, vector_id, document_id, patient_id, filename,
                page_number, section_title, chunk_index, chunk_text, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    str(c["chunk_id"]),
                    int(c["vector_id"]),
                    int(c["document_id"]),
                    int(c["patient_id"]),
                    str(c["filename"]),
                    int(c.get("page_number", 1)),
                    c.get("section_title"),
                    int(c["chunk_index"]),
                    str(c["chunk_text"]),
                    now,
                )
                for c in chunks
            ],
        )


def fetch_chunks_by_vector_ids(
    vector_ids: list[int],
    *,
    patient_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[int, dict[str, Any]]:
    """Fetch chunk metadata strictly isolated to patient_id."""
    if not vector_ids:
        return {}
    placeholders = ",".join("?" for _ in vector_ids)
    query = f"""
        SELECT * FROM document_chunks
        WHERE patient_id = ? AND vector_id IN ({placeholders})
    """
    params: list[Any] = [int(patient_id), *[int(v) for v in vector_ids]]
    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return {int(row["vector_id"]): dict(row) for row in rows}


def fetch_document_chunks(
    patient_id: int,
    *,
    document_id: int | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch document chunks strictly scoped to patient_id."""
    query = "SELECT * FROM document_chunks WHERE patient_id = ?"
    params: list[Any] = [int(patient_id)]
    if document_id is not None:
        query += " AND document_id = ?"
        params.append(int(document_id))
    query += " ORDER BY page_number ASC, chunk_index ASC"
    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return _rows_to_dicts(rows)


def delete_medical_document(
    *,
    patient_id: int,
    document_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Delete a medical document and its chunks strictly for the owning patient."""
    target_pid = int(patient_id)
    target_doc_id = int(document_id)
    with get_connection(db_path) as conn:
        doc_row = conn.execute(
            "SELECT * FROM medical_documents WHERE id = ? AND patient_id = ?",
            (target_doc_id, target_pid),
        ).fetchone()
        if doc_row is None:
            return None

        chunk_rows = conn.execute(
            "SELECT vector_id FROM document_chunks WHERE document_id = ? AND patient_id = ?",
            (target_doc_id, target_pid),
        ).fetchall()
        vector_ids = [int(r["vector_id"]) for r in chunk_rows]

        conn.execute(
            "DELETE FROM document_chunks WHERE document_id = ? AND patient_id = ?",
            (target_doc_id, target_pid),
        )
        conn.execute(
            "DELETE FROM medical_documents WHERE id = ? AND patient_id = ?",
            (target_doc_id, target_pid),
        )
        return {
            "document": dict(doc_row),
            "deleted_vector_ids": vector_ids,
            "deleted_chunks_count": len(vector_ids),
        }


def save_chat_turn(
    *,
    patient_id: int,
    agent_id: str,
    agent_name: str,
    question: str,
    answer: str,
    citations: list[dict[str, Any]],
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Persist a grounded Personal Health Memory Q&A turn."""
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO chat_history (
                patient_id, agent_id, agent_name, question, answer, citations_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(patient_id),
                agent_id,
                agent_name,
                question,
                answer,
                json.dumps(citations),
                now,
            ),
        )
        return int(cursor.lastrowid)


def fetch_chat_history(
    patient_id: int,
    *,
    limit: int = 20,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch recent Personal Health Memory Q&A history for a single patient."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM chat_history
            WHERE patient_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(patient_id), int(limit)),
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["citations"] = json.loads(item["citations_json"])
            results.append(item)
        return results


def insert_appointment(
    *,
    patient_id: int,
    title: str,
    provider_name: str,
    specialty: str,
    location: str,
    appointment_at: str,
    duration_minutes: int = 30,
    prep_instructions: str = "",
    risk_level: str = "low",
    status: str = "scheduled",
    notes: str = "",
    scheduled_at: str | None = None,
    sms_received: int = 0,
    appointment_type: str = "Follow-up",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Insert an appointment record using parameterized SQL without fabricating scheduled_at."""
    for field_name, val in (
        ("title", title),
        ("provider_name", provider_name),
        ("specialty", specialty),
        ("location", location),
        ("appointment_at", appointment_at),
    ):
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Appointment '{field_name}' must be non-empty.")

    valid_statuses = {"scheduled", "confirmed", "completed", "rescheduled", "no_show", "cancelled"}
    if status not in valid_statuses:
        raise ValueError(
            f"Invalid appointment status '{status}'. Expected one of {sorted(valid_statuses)}."
        )

    valid_risks = {"low", "medium", "high", "unknown"}
    if risk_level not in valid_risks:
        raise ValueError(
            f"Invalid risk_level '{risk_level}'. Expected one of {sorted(valid_risks)}."
        )

    now = _utc_now_iso()
    cleaned_scheduled_at = (
        scheduled_at.strip()
        if isinstance(scheduled_at, str) and scheduled_at.strip()
        else None
    )

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO appointments (
                patient_id, title, provider_name, specialty, location,
                scheduled_at, appointment_at, duration_minutes, appointment_type,
                sms_received, prep_instructions, risk_level, status, notes,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                patient_id,
                title.strip(),
                provider_name.strip(),
                specialty.strip(),
                location.strip(),
                cleaned_scheduled_at,
                appointment_at.strip(),
                int(duration_minutes),
                appointment_type.strip() or "Follow-up",
                int(bool(sms_received)),
                prep_instructions.strip(),
                risk_level,
                status,
                notes.strip(),
                now,
                now,
            ),
        )
        return int(cursor.lastrowid)


def fetch_appointment_by_id(
    appointment_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Fetch a single appointment joined with its patient's full name."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT a.*, p.full_name AS patient_name
            FROM appointments a
            JOIN patients p ON p.id = a.patient_id
            WHERE a.id = ?
            """,
            (int(appointment_id),),
        ).fetchone()
        return dict(row) if row is not None else None


def save_appointment_prediction(
    *,
    appointment_id: int,
    patient_id: int,
    no_show_probability: float,
    risk_level: str,
    contributing_factors: list[dict[str, Any]],
    explanation_text: str,
    recommended_action: str,
    model_version: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Persist an Appointment Guardian risk prediction to appointment_predictions."""
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO appointment_predictions (
                appointment_id, patient_id, no_show_probability, risk_level,
                contributing_factors_json, explanation_text, recommended_action,
                model_version, predicted_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(appointment_id),
                int(patient_id),
                float(no_show_probability),
                risk_level,
                json.dumps(contributing_factors),
                explanation_text,
                recommended_action,
                model_version,
                now,
            ),
        )
        return int(cursor.lastrowid)


def fetch_latest_appointment_prediction(
    appointment_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Fetch the most recent saved risk prediction for an appointment."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT * FROM appointment_predictions
            WHERE appointment_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (int(appointment_id),),
        ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["contributing_factors"] = json.loads(result["contributing_factors_json"])
        return result


def fetch_appointment_predictions(
    patient_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch all saved risk predictions for a patient newest first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT ap.*, a.title AS appointment_title, a.appointment_at, a.specialty
            FROM appointment_predictions ap
            JOIN appointments a ON a.id = ap.appointment_id
            WHERE ap.patient_id = ?
            ORDER BY ap.id DESC
            """,
            (int(patient_id),),
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["contributing_factors"] = json.loads(item["contributing_factors_json"])
            results.append(item)
        return results


def create_pending_action(
    *,
    agent_id: str,
    agent_name: str,
    patient_id: int,
    action_type: str,
    proposed_message: str,
    rationale: str,
    appointment_id: int | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Queue a human-in-the-loop reminder action without sending any message."""
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        if appointment_id is not None:
            existing = conn.execute(
                """
                SELECT id FROM pending_actions
                WHERE appointment_id = ? AND action_type = ? AND status = 'pending_approval'
                """,
                (int(appointment_id), action_type),
            ).fetchone()
            if existing is not None:
                return int(existing["id"])

        cursor = conn.execute(
            """
            INSERT INTO pending_actions (
                agent_id, agent_name, patient_id, appointment_id,
                action_type, proposed_message, rationale, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending_approval', ?)
            """,
            (
                agent_id,
                agent_name,
                int(patient_id),
                int(appointment_id) if appointment_id is not None else None,
                action_type,
                proposed_message,
                rationale,
                now,
            ),
        )
        return int(cursor.lastrowid)


def fetch_pending_actions(
    *,
    patient_id: int | None = None,
    status: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch queued reminder actions joined with patient and appointment context."""
    query = """
        SELECT pa.*, p.full_name AS patient_name, a.appointment_at, a.specialty
        FROM pending_actions pa
        JOIN patients p ON p.id = pa.patient_id
        LEFT JOIN appointments a ON a.id = pa.appointment_id
        WHERE 1 = 1
    """
    params: list[Any] = []
    if patient_id is not None:
        query += " AND pa.patient_id = ?"
        params.append(int(patient_id))
    if status is not None:
        query += " AND pa.status = ?"
        params.append(status)
    query += " ORDER BY pa.id DESC"

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return _rows_to_dicts(rows)


def review_pending_action(
    *,
    action_id: int,
    decision: str,
    approved_by: str = "patient_or_coordinator",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Record explicit approval or rejection; approval never sends SMS or alters sms_received."""
    if decision not in {"approved", "rejected"}:
        raise ValueError("decision must be 'approved' or 'rejected'.")

    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM pending_actions WHERE id = ?",
            (int(action_id),),
        ).fetchone()
        if row is None:
            return None

        conn.execute(
            """
            UPDATE pending_actions
            SET status = ?, approved_by = ?, reviewed_at = ?
            WHERE id = ?
            """,
            (decision, approved_by, now, int(action_id)),
        )
        updated = conn.execute(
            "SELECT * FROM pending_actions WHERE id = ?",
            (int(action_id),),
        ).fetchone()
        return dict(updated) if updated is not None else None


def _sanitize_account_row(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    data = dict(row)
    data.pop("password_hash", None)
    data.pop("password_salt", None)
    return data


def create_account(
    *,
    email: str,
    display_name: str,
    password: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Create a new login account that can manage multiple family profiles."""
    clean_email = (email or "").strip().lower()
    clean_name = (display_name or "").strip()
    if not clean_email or "@" not in clean_email:
        raise ValueError("Please enter a valid email address.")
    if not clean_name:
        raise ValueError("Account or family name is required.")
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")

    pwd_hash, pwd_salt = _hash_password(password)
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT id FROM accounts WHERE email = ?",
            (clean_email,),
        ).fetchone()
        if existing is not None:
            raise ValueError(f"An account for '{clean_email}' already exists.")
        cur = conn.execute(
            """
            INSERT INTO accounts (email, display_name, password_hash, password_salt, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (clean_email, clean_name, pwd_hash, pwd_salt, now),
        )
        created = conn.execute(
            "SELECT * FROM accounts WHERE id = ?",
            (int(cur.lastrowid),),
        ).fetchone()
        assert created is not None
        return _sanitize_account_row(created)


def authenticate_account(
    *,
    email: str,
    password: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Verify login credentials and return the account record without password fields."""
    clean_email = (email or "").strip().lower()
    if not clean_email or not password:
        return None
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM accounts WHERE email = ?",
            (clean_email,),
        ).fetchone()
        if row is None:
            return None
        if not _verify_password(password, str(row["password_hash"]), str(row["password_salt"])):
            return None
        return _sanitize_account_row(row)


def fetch_account_by_email(
    email: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Fetch public account details by email address."""
    clean_email = (email or "").strip().lower()
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM accounts WHERE email = ?",
            (clean_email,),
        ).fetchone()
        return _sanitize_account_row(row) if row is not None else None


def fetch_profiles_for_account(
    account_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch all family member profiles owned by a single login account."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM patients WHERE account_id = ? ORDER BY id ASC",
            (int(account_id),),
        ).fetchall()
        return _rows_to_dicts(rows)


def fetch_patient_profile(
    patient_id: int,
    *,
    account_id: int | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Fetch a single patient profile, optionally enforcing account ownership."""
    with get_connection(db_path) as conn:
        if account_id is not None:
            row = conn.execute(
                "SELECT * FROM patients WHERE id = ? AND account_id = ?",
                (int(patient_id), int(account_id)),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM patients WHERE id = ?",
                (int(patient_id),),
            ).fetchone()
        return dict(row) if row is not None else None


def create_patient_profile(
    *,
    account_id: int,
    full_name: str,
    relationship: str = "Family Member",
    date_of_birth: str = "",
    age: int = 30,
    gender: str = "Unspecified",
    blood_type: str = "Unknown",
    primary_physician: str = "Not specified",
    phone: str = "",
    email: str = "",
    allergies: str = "None known",
    chronic_conditions: str = "None recorded",
    emergency_contact: str = "",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Create a new family member profile under an existing login account."""
    clean_name = (full_name or "").strip()
    if not clean_name:
        raise ValueError("Profile full name is required.")

    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        acct = conn.execute(
            "SELECT id FROM accounts WHERE id = ?",
            (int(account_id),),
        ).fetchone()
        if acct is None:
            raise ValueError(f"Account ID {account_id} does not exist.")

        mrn = ""
        for _ in range(10):
            candidate = f"MT-{datetime.now(timezone.utc).year}-{secrets.token_hex(2).upper()}"
            clash = conn.execute(
                "SELECT 1 FROM patients WHERE mrn = ?",
                (candidate,),
            ).fetchone()
            if clash is None:
                mrn = candidate
                break
        if not mrn:
            mrn = f"MT-{secrets.token_hex(4).upper()}"

        cur = conn.execute(
            """
            INSERT INTO patients (
                account_id, relationship, mrn, full_name, date_of_birth, age, gender,
                blood_type, primary_physician, phone, email, allergies,
                chronic_conditions, emergency_contact, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
            """,
            (
                int(account_id),
                (relationship or "Family Member").strip(),
                mrn,
                clean_name,
                (date_of_birth or "").strip() or "Not recorded",
                max(0, int(age)),
                (gender or "Unspecified").strip(),
                (blood_type or "Unknown").strip(),
                (primary_physician or "Not specified").strip(),
                (phone or "").strip(),
                (email or "").strip(),
                (allergies or "None known").strip(),
                (chronic_conditions or "None recorded").strip(),
                (emergency_contact or "").strip(),
                now,
                now,
            ),
        )
        created = conn.execute(
            "SELECT * FROM patients WHERE id = ?",
            (int(cur.lastrowid),),
        ).fetchone()
        assert created is not None
        return dict(created)


def delete_patient_profile(
    *,
    account_id: int,
    patient_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Delete a family member profile and all cascaded records strictly for its owning account."""
    target_aid = int(account_id)
    target_pid = int(patient_id)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM patients WHERE id = ? AND account_id = ?",
            (target_pid, target_aid),
        ).fetchone()
        if row is None:
            return None

        doc_rows = conn.execute(
            "SELECT file_ref FROM medical_documents WHERE patient_id = ?",
            (target_pid,),
        ).fetchall()
        file_refs = [str(r["file_ref"]) for r in doc_rows if r["file_ref"]]

        conn.execute(
            "DELETE FROM patients WHERE id = ? AND account_id = ?",
            (target_pid, target_aid),
        )
        return {
            "patient_id": target_pid,
            "full_name": str(row["full_name"]),
            "file_refs": file_refs,
        }
