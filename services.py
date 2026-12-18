"""Application service layer connecting SQLite data and the Qwen3:4B Ollama client."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import time
from typing import Any, Sequence
import urllib.error
import urllib.request

import pandas as pd

from agents.appointment_guardian import (
    AppointmentAssessment,
    AppointmentGuidancePlan,
    PredictiveAppointmentGuardian,
)
from agents.personal_health_memory import (
    IngestionResult,
    MemoryAnswer,
    PersonalHealthMemoryAgent,
)
from agents.prescription_agent import (
    PrescriptionAnalysisResult,
    PrescriptionIntelligenceAgent,
    SavePrescriptionResult,
    VerifiedMedicationInput,
)
from config import (
    DEFAULT_TOP_K,
    FAISS_INDEX_DIR,
    HEALTH_MEMORY_UPLOADS_DIR,
    MediTrackConfig,
    load_config,
)
from database import (
    DEFAULT_DB_PATH,
    DEMO_ACCOUNT_EMAIL,
    DEMO_ACCOUNT_PASSWORD,
    authenticate_account,
    create_account,
    create_patient_profile,
    delete_patient_profile,
    fetch_agent_activity_logs,
    fetch_appointment_predictions,
    fetch_appointments,
    fetch_chat_history,
    fetch_document_chunks,
    fetch_follow_up_tasks,
    fetch_latest_appointment_prediction,
    fetch_medical_documents,
    fetch_medications,
    fetch_patient_profile,
    fetch_pending_actions,
    fetch_primary_patient,
    fetch_profiles_for_account,
    initialize_database,
    insert_appointment,
    record_agent_activity,
    update_follow_up_status,
)
from ollama_client import OllamaClient, OllamaError

ALLOWED_PRESCRIPTION_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".png", ".jpg", ".jpeg"})
MAX_PRESCRIPTION_UPLOAD_BYTES: int = 10 * 1024 * 1024  # 10 MB
DEFAULT_UPLOADS_DIR: Path = Path(__file__).resolve().with_name("uploads") / "prescriptions"


class UploadValidationError(ValueError):
    """Raised when an uploaded prescription file fails validation or size checks."""


class DuplicateSubmissionError(ValueError):
    """Raised when saving a medication that duplicates an existing SQLite record."""


@dataclass(frozen=True)
class DashboardSnapshot:
    """All patient and clinical workflow tables loaded from SQLite."""

    patient: dict[str, Any]
    medications: pd.DataFrame
    appointments: pd.DataFrame
    medical_documents: pd.DataFrame
    follow_up_tasks: pd.DataFrame
    agent_activity_logs: pd.DataFrame
    timeline: pd.DataFrame


def _to_dataframe(rows: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows)


def build_healthcare_timeline(
    *,
    medications: list[dict[str, Any]],
    appointments: list[dict[str, Any]],
    medical_documents: list[dict[str, Any]],
    follow_up_tasks: list[dict[str, Any]],
    agent_activity_logs: list[dict[str, Any]],
) -> pd.DataFrame:
    """Combine patient events across SQLite tables into a chronological timeline."""
    events: list[dict[str, Any]] = []

    for appt in appointments:
        events.append(
            {
                "event_date": str(appt["appointment_at"])[:10],
                "event_time": str(appt["appointment_at"]),
                "domain": "Appointment",
                "title": appt["title"],
                "detail": f"{appt['provider_name']} · {appt['specialty']}",
                "status": appt["status"],
            }
        )

    for doc in medical_documents:
        events.append(
            {
                "event_date": str(doc["document_date"])[:10],
                "event_time": str(doc["document_date"]),
                "domain": "Health Record",
                "title": doc["title"],
                "detail": f"{doc['document_type']} · {doc['source_provider']}",
                "status": doc["status"],
            }
        )

    for task in follow_up_tasks:
        events.append(
            {
                "event_date": str(task["due_date"])[:10],
                "event_time": str(task["due_date"]),
                "domain": "Follow-Up",
                "title": task["title"],
                "detail": f"{task['category']} · Priority: {task['priority']}",
                "status": task["status"],
            }
        )

    for med in medications:
        if med.get("next_refill_date"):
            events.append(
                {
                    "event_date": str(med["next_refill_date"])[:10],
                    "event_time": str(med["next_refill_date"]),
                    "domain": "Medication Refill",
                    "title": f"{med['medication_name']} ({med['dosage']})",
                    "detail": f"Refill due · Adherence {med['adherence_pct']:.0f}%",
                    "status": med["status"],
                }
            )

    for log in agent_activity_logs:
        events.append(
            {
                "event_date": str(log["created_at"])[:10],
                "event_time": str(log["created_at"]),
                "domain": "AI Monitor",
                "title": f"{log['agent_name']}: {log['action']}",
                "detail": f"Model {log['model_name']} · {log['summary']}",
                "status": log["status"],
            }
        )

    df = _to_dataframe(
        events,
        ["event_date", "event_time", "domain", "title", "detail", "status"],
    )
    if not df.empty:
        df = df.sort_values(by=["event_date", "event_time"], ascending=[False, False]).reset_index(
            drop=True
        )
    return df


def load_dashboard_snapshot(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    patient_id: int | None = None,
) -> DashboardSnapshot:
    """Initialize SQLite if needed and load MediTrack data for one patient profile."""
    initialize_database(db_path=db_path, seed_if_empty=True)
    if patient_id is not None:
        patient = fetch_patient_profile(int(patient_id), db_path=db_path)
    else:
        patient = fetch_primary_patient(db_path=db_path)
    if patient is None:
        raise RuntimeError("No patient profile found in SQLite database.")

    patient_id = int(patient["id"])
    meds = fetch_medications(patient_id, db_path=db_path)
    appts = fetch_appointments(patient_id, db_path=db_path)
    docs = fetch_medical_documents(patient_id, db_path=db_path)
    tasks = fetch_follow_up_tasks(patient_id, db_path=db_path)
    logs = fetch_agent_activity_logs(patient_id, db_path=db_path)

    timeline = build_healthcare_timeline(
        medications=meds,
        appointments=appts,
        medical_documents=docs,
        follow_up_tasks=tasks,
        agent_activity_logs=logs,
    )

    return DashboardSnapshot(
        patient=patient,
        medications=_to_dataframe(
            meds,
            [
                "id",
                "patient_id",
                "medication_name",
                "dosage",
                "frequency",
                "route",
                "prescriber",
                "indication",
                "start_date",
                "end_date",
                "next_refill_date",
                "adherence_pct",
                "status",
                "notes",
            ],
        ),
        appointments=_to_dataframe(
            appts,
            [
                "id",
                "patient_id",
                "title",
                "provider_name",
                "specialty",
                "location",
                "appointment_at",
                "duration_minutes",
                "prep_instructions",
                "risk_level",
                "status",
                "notes",
            ],
        ),
        medical_documents=_to_dataframe(
            docs,
            [
                "id",
                "patient_id",
                "title",
                "document_type",
                "source_provider",
                "document_date",
                "summary",
                "extracted_tags",
                "file_ref",
                "status",
            ],
        ),
        follow_up_tasks=_to_dataframe(
            tasks,
            [
                "id",
                "patient_id",
                "title",
                "category",
                "due_date",
                "priority",
                "assigned_to",
                "source_context",
                "status",
            ],
        ),
        agent_activity_logs=_to_dataframe(
            logs,
            [
                "id",
                "patient_id",
                "agent_id",
                "agent_name",
                "model_name",
                "action",
                "summary",
                "status",
                "latency_ms",
                "structured_payload",
                "created_at",
            ],
        ),
        timeline=timeline,
    )


def set_follow_up_task_status(
    task_id: int,
    status: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Persist follow-up task status changes to SQLite."""
    update_follow_up_status(task_id, status, db_path=db_path)


def test_qwen_connection(
    *,
    config: MediTrackConfig | None = None,
    agent_name: str | None = None,
    use_backup: bool = False,
    patient_id: int | None = None,
    record_log: bool = False,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Verify communication between the MediTrack app and the existing OllamaClient."""
    cfg = config if config is not None else load_config()
    client = OllamaClient.from_config(
        cfg,
        agent_name=agent_name,
        use_backup=use_backup,
    )
    started = time.perf_counter()
    try:
        response = client.test_connection()
        latency_ms = int((time.perf_counter() - started) * 1000)
        result: dict[str, Any] = {
            "ok": True,
            "runtime": cfg.runtime,
            "endpoint": client.endpoint,
            "requested_model": client.model,
            "responded_model": response.model,
            "used_backup": response.used_backup,
            "latency_ms": latency_ms,
            "parsed_json": response.parsed_json,
        }
        if record_log and patient_id is not None:
            record_agent_activity(
                patient_id=patient_id,
                agent_id=agent_name or "system",
                agent_name="Connectivity Health Check",
                model_name=response.model,
                action="Verify Qwen3:4B endpoint",
                summary=f"Structured JSON health check succeeded at {client.endpoint}.",
                status="completed",
                latency_ms=latency_ms,
                structured_payload=result["parsed_json"]
                if isinstance(result["parsed_json"], dict)
                else {"response": result["parsed_json"]},
                db_path=db_path,
            )
        return result
    except OllamaError as exc:
        latency_ms = int((time.perf_counter() - started) * 1000)
        failure = {
            "ok": False,
            "runtime": cfg.runtime,
            "endpoint": client.endpoint,
            "requested_model": client.model,
            "latency_ms": latency_ms,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        if record_log and patient_id is not None:
            record_agent_activity(
                patient_id=patient_id,
                agent_id=agent_name or "system",
                agent_name="Connectivity Health Check",
                model_name=client.model,
                action="Verify Qwen3:4B endpoint",
                summary=str(exc),
                status="error",
                latency_ms=latency_ms,
                structured_payload={"error_type": type(exc).__name__},
                db_path=db_path,
            )
        return failure


def validate_prescription_upload(
    filename: str,
    data: bytes,
    *,
    max_bytes: int = MAX_PRESCRIPTION_UPLOAD_BYTES,
) -> str:
    """Validate extension, size limit, and file header for uploaded prescriptions."""
    if not filename or not filename.strip():
        raise UploadValidationError("Uploaded file must have a valid filename.")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_PRESCRIPTION_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_PRESCRIPTION_EXTENSIONS))
        raise UploadValidationError(
            f"Unsupported file type '{suffix or '<none>'}'. Allowed types: {allowed}."
        )
    if not data:
        raise UploadValidationError(f"Uploaded file '{filename}' is empty.")
    if len(data) > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise UploadValidationError(
            f"File '{filename}' exceeds the {max_mb:.0f} MB upload limit "
            f"({len(data) / (1024 * 1024):.2f} MB)."
        )

    if suffix == ".pdf" and not data.lstrip().startswith(b"%PDF-"):
        raise UploadValidationError(f"File '{filename}' does not have a valid PDF header.")
    if suffix == ".png" and not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise UploadValidationError(f"File '{filename}' does not have a valid PNG header.")
    if suffix in {".jpg", ".jpeg"} and not data.startswith(b"\xff\xd8\xff"):
        raise UploadValidationError(f"File '{filename}' does not have a valid JPEG header.")

    return suffix


def render_pdf_preview_png(data: bytes, *, max_width_px: int = 1200) -> tuple[bytes, int]:
    """Render the first page of a PDF upload as PNG bytes and return (png_bytes, page_count)."""
    import pymupdf

    doc = pymupdf.open(stream=data, filetype="pdf")
    try:
        page_count = doc.page_count
        if page_count == 0:
            raise UploadValidationError("Uploaded PDF contains 0 pages.")
        page = doc.load_page(0)
        zoom = min(2.0, max(1.0, max_width_px / max(page.rect.width, 1.0)))
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        return pix.tobytes("png"), page_count
    finally:
        doc.close()


def preserve_uploaded_prescription(
    filename: str,
    data: bytes,
    *,
    uploads_dir: Path | str = DEFAULT_UPLOADS_DIR,
) -> str:
    """Persist the original uploaded prescription bytes locally without overwriting."""
    target_dir = Path(uploads_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(data).hexdigest()[:12]
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name).strip("_") or "prescription"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target_path = target_dir / f"{timestamp}_{digest}_{safe_name}"
    if not target_path.exists():
        target_path.write_bytes(data)
    return str(target_path)


def analyze_prescription_upload(
    *,
    patient_id: int,
    filename: str,
    file_bytes: bytes,
    db_path: Path | str = DEFAULT_DB_PATH,
    agent: PrescriptionIntelligenceAgent | None = None,
) -> PrescriptionAnalysisResult:
    """Validate an uploaded file and run Agent 1 OCR + Qwen3:4B analysis."""
    validate_prescription_upload(filename, file_bytes)
    active_agent = (
        agent if agent is not None else PrescriptionIntelligenceAgent(db_path=db_path)
    )
    return active_agent.analyze_document(
        patient_id=patient_id,
        file_bytes=file_bytes,
        filename=filename,
    )


def _medication_signature(name: str, dosage: str, frequency: str) -> tuple[str, str, str]:
    norm = lambda text: re.sub(r"\s+", " ", text.strip().lower())
    return (norm(name), norm(dosage), norm(frequency))


def save_approved_medications_safe(
    *,
    patient_id: int,
    approved_medications: Sequence[VerifiedMedicationInput],
    analysis_result: PrescriptionAnalysisResult | None = None,
    uploaded_filename: str | None = None,
    uploaded_bytes: bytes | None = None,
    uploads_dir: Path | str = DEFAULT_UPLOADS_DIR,
    db_path: Path | str = DEFAULT_DB_PATH,
    agent: PrescriptionIntelligenceAgent | None = None,
) -> SavePrescriptionResult:
    """Save human-approved medications while preventing duplicate SQLite records."""
    if not approved_medications:
        raise ValueError("No approved medications selected to save.")

    existing = fetch_medications(patient_id, db_path=db_path)
    existing_sigs = {
        _medication_signature(
            str(row.get("medication_name", "")),
            str(row.get("dosage", "")),
            str(row.get("frequency", "")),
        )
        for row in existing
    }

    seen_in_batch: set[tuple[str, str, str]] = set()
    duplicates: list[str] = []
    for med in approved_medications:
        sig = _medication_signature(med.medication_name, med.dosage, med.frequency)
        if sig in existing_sigs or sig in seen_in_batch:
            duplicates.append(f"{med.medication_name} ({med.dosage}, {med.frequency})")
        seen_in_batch.add(sig)

    if duplicates:
        raise DuplicateSubmissionError(
            "Duplicate medication entry detected; existing records were not overwritten: "
            + "; ".join(duplicates)
        )

    file_ref = ""
    if uploaded_filename and uploaded_bytes:
        file_ref = preserve_uploaded_prescription(
            uploaded_filename,
            uploaded_bytes,
            uploads_dir=uploads_dir,
        )

    active_agent = (
        agent if agent is not None else PrescriptionIntelligenceAgent(db_path=db_path)
    )
    return active_agent.save_verified_medications(
        patient_id=patient_id,
        verified_medications=approved_medications,
        analysis_result=analysis_result,
        archive_document=bool(analysis_result is not None),
        document_title=f"Uploaded Prescription: {uploaded_filename}"
        if uploaded_filename
        else None,
        file_ref=file_ref,
        verified_by="streamlit_user",
    )


def create_appointment_record(
    *,
    patient_id: int,
    title: str,
    provider_name: str,
    specialty: str,
    location: str,
    scheduled_at: str,
    appointment_at: str,
    duration_minutes: int = 30,
    appointment_type: str = "Follow-up",
    sms_received: int = 0,
    status: str = "scheduled",
    prep_instructions: str = "",
    notes: str = "",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Create a new appointment with explicit booking timestamp (scheduled_at)."""
    return insert_appointment(
        patient_id=patient_id,
        title=title,
        provider_name=provider_name,
        specialty=specialty,
        location=location,
        scheduled_at=scheduled_at,
        appointment_at=appointment_at,
        duration_minutes=duration_minutes,
        appointment_type=appointment_type,
        sms_received=sms_received,
        status=status,
        prep_instructions=prep_instructions,
        notes=notes,
        db_path=db_path,
    )


def assess_single_appointment(
    *,
    appointment_id: int,
    persist_prediction: bool = True,
    log_activity: bool = True,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> AppointmentAssessment:
    """Run Agent 3 Random Forest assessment for a single appointment."""
    guardian = PredictiveAppointmentGuardian(db_path=db_path)
    return guardian.predict_appointment(
        appointment_id,
        persist_prediction=persist_prediction,
        log_activity=log_activity,
    )


def assess_patient_upcoming_appointments(
    *,
    patient_id: int,
    persist_predictions: bool = True,
    log_activity: bool = True,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[AppointmentAssessment]:
    """Run Agent 3 Random Forest assessment across upcoming scheduled/confirmed visits."""
    guardian = PredictiveAppointmentGuardian(db_path=db_path)
    return guardian.assess_upcoming_appointments(
        patient_id=patient_id,
        persist_predictions=persist_predictions,
        log_activity=log_activity,
    )


def queue_appointment_reminder(
    *,
    assessment: AppointmentAssessment,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Queue a human-approval reminder action without dispatching SMS."""
    guardian = PredictiveAppointmentGuardian(db_path=db_path)
    return guardian.queue_reminder_for_approval(assessment, log_activity=True)


def review_appointment_reminder(
    *,
    action_id: int,
    decision: str,
    approved_by: str = "streamlit_user",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Record explicit approval or rejection for a queued reminder action."""
    guardian = PredictiveAppointmentGuardian(db_path=db_path)
    return guardian.review_queued_action(
        action_id,
        decision,
        approved_by=approved_by,
        log_activity=True,
    )


def load_appointment_guardian_records(
    *,
    patient_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Load persisted Agent 3 predictions and pending/reviewed actions for a patient."""
    predictions = fetch_appointment_predictions(patient_id, db_path=db_path)
    latest_by_appt: dict[int, dict[str, Any]] = {}
    for pred in predictions:
        appt_id = int(pred["appointment_id"])
        if appt_id not in latest_by_appt:
            latest_by_appt[appt_id] = pred

    all_actions = fetch_pending_actions(patient_id=patient_id, db_path=db_path)
    pending_actions = [a for a in all_actions if a["status"] == "pending_approval"]
    reviewed_actions = [a for a in all_actions if a["status"] != "pending_approval"]
    return {
        "predictions": predictions,
        "latest_by_appointment": latest_by_appt,
        "pending_actions": pending_actions,
        "reviewed_actions": reviewed_actions,
    }


def extract_appointment_guidance_from_upload(
    *,
    patient_id: int,
    filename: str,
    raw_bytes: bytes,
    use_llm: bool = True,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> AppointmentGuidancePlan:
    """Extract next-appointment booking fields and pre-visit improvement goals from an uploaded file."""
    if not filename or not filename.strip():
        raise UploadValidationError("Uploaded file must have a valid filename.")
    if not raw_bytes:
        raise UploadValidationError(f"Uploaded file '{filename}' is empty.")
    if len(raw_bytes) > MAX_PRESCRIPTION_UPLOAD_BYTES:
        raise UploadValidationError(
            f"File '{filename}' exceeds the 10 MB upload limit."
        )
    guardian = PredictiveAppointmentGuardian(db_path=db_path)
    return guardian.extract_appointment_guidance_from_bytes(
        patient_id=patient_id,
        filename=filename,
        raw_bytes=raw_bytes,
        use_llm=use_llm,
    )


def load_patient_appointment_improvement_plan(
    *,
    patient_id: int,
    use_llm: bool = True,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> AppointmentGuidancePlan:
    """Analyze existing SQLite records to identify next booking window and improvement goals."""
    guardian = PredictiveAppointmentGuardian(db_path=db_path)
    return guardian.analyze_next_appointment_improvements(
        patient_id=patient_id,
        use_llm=use_llm,
    )


def ingest_health_memory_document(
    *,
    patient_id: int,
    filename: str,
    raw_bytes: bytes,
    doc_type: str = "Medical Record",
    db_path: Path | str = DEFAULT_DB_PATH,
    uploads_dir: Path | str = HEALTH_MEMORY_UPLOADS_DIR,
    vector_dir: Path | str = FAISS_INDEX_DIR,
    agent: PersonalHealthMemoryAgent | None = None,
) -> IngestionResult:
    """Validate upload size and index a patient medical document into FAISS + SQLite."""
    if not filename or not filename.strip():
        raise UploadValidationError("Uploaded file must have a valid filename.")
    if not raw_bytes:
        raise UploadValidationError(f"Uploaded file '{filename}' is empty.")
    if len(raw_bytes) > MAX_PRESCRIPTION_UPLOAD_BYTES:
        raise UploadValidationError(
            f"File '{filename}' exceeds the 10 MB upload limit."
        )

    active_agent = (
        agent
        if agent is not None
        else PersonalHealthMemoryAgent(
            db_path=db_path,
            uploads_dir=uploads_dir,
            vector_dir=vector_dir,
        )
    )
    return active_agent.ingest_uploaded_bytes(
        patient_id=patient_id,
        filename=filename,
        raw_bytes=raw_bytes,
        doc_type=doc_type,
    )


def ask_personal_health_memory(
    *,
    patient_id: int,
    question: str,
    top_k: int = DEFAULT_TOP_K,
    save_history: bool = True,
    db_path: Path | str = DEFAULT_DB_PATH,
    uploads_dir: Path | str = HEALTH_MEMORY_UPLOADS_DIR,
    vector_dir: Path | str = FAISS_INDEX_DIR,
    agent: PersonalHealthMemoryAgent | None = None,
) -> MemoryAnswer:
    """Answer a patient question strictly from that patient's isolated documents."""
    active_agent = (
        agent
        if agent is not None
        else PersonalHealthMemoryAgent(
            db_path=db_path,
            uploads_dir=uploads_dir,
            vector_dir=vector_dir,
        )
    )
    return active_agent.ask(
        patient_id=patient_id,
        question=question,
        top_k=top_k,
        save_history=save_history,
    )


def load_personal_health_memory_state(
    *,
    patient_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Load chunk counts and Q&A chat history for a patient from SQLite."""
    chunks = fetch_document_chunks(patient_id, db_path=db_path)
    chunk_counts_by_doc: dict[int, int] = {}
    for ch in chunks:
        doc_id = int(ch["document_id"])
        chunk_counts_by_doc[doc_id] = chunk_counts_by_doc.get(doc_id, 0) + 1
    history = fetch_chat_history(patient_id, limit=15, db_path=db_path)
    return {
        "total_chunks": len(chunks),
        "chunk_counts_by_doc": chunk_counts_by_doc,
        "indexed_document_ids": set(chunk_counts_by_doc.keys()),
        "chat_history": history,
    }


def delete_health_memory_document(
    *,
    patient_id: int,
    document_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
    uploads_dir: Path | str = HEALTH_MEMORY_UPLOADS_DIR,
    vector_dir: Path | str = FAISS_INDEX_DIR,
    agent: PersonalHealthMemoryAgent | None = None,
) -> dict[str, Any] | None:
    """Delete a medical document and its FAISS vectors strictly for the owning patient."""
    active_agent = (
        agent
        if agent is not None
        else PersonalHealthMemoryAgent(
            db_path=db_path,
            uploads_dir=uploads_dir,
            vector_dir=vector_dir,
        )
    )
    return active_agent.delete_document(
        patient_id=patient_id,
        document_id=document_id,
    )


def _ollama_tags_url(chat_endpoint: str) -> str:
    base = chat_endpoint.strip().rstrip("/")
    if base.endswith("/api/chat"):
        base = base[: -len("/api/chat")]
    return f"{base}/api/tags"


def check_ollama_service_status(
    config: MediTrackConfig | None = None,
    *,
    timeout_seconds: float = 1.5,
) -> dict[str, Any]:
    """Quick non-logging probe to check whether local Ollama and primary model are reachable."""
    cfg = config or load_config()
    tags_url = _ollama_tags_url(cfg.chat_endpoint)
    try:
        req = urllib.request.Request(tags_url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = [
            str(m.get("name") or "")
            for m in (payload.get("models") or [])
            if isinstance(m, dict) and m.get("name")
        ]
        has_primary = any(
            m == cfg.default_model or m.startswith(f"{cfg.default_model}:")
            for m in models
        )
        return {
            "running": True,
            "endpoint": cfg.chat_endpoint,
            "default_model": cfg.default_model,
            "has_primary_model": has_primary,
            "models": models,
            "error": None,
        }
    except Exception as exc:
        return {
            "running": False,
            "endpoint": cfg.chat_endpoint,
            "default_model": cfg.default_model,
            "has_primary_model": False,
            "models": [],
            "error": str(exc),
        }


def start_local_ollama_service(config: MediTrackConfig | None = None) -> tuple[bool, str]:
    """Attempt to launch local Ollama on Windows/Linux/macOS when requested by the user."""
    cfg = config or load_config()
    status = check_ollama_service_status(cfg, timeout_seconds=1.2)
    if status["running"]:
        if status["has_primary_model"]:
            return True, f"Ollama is connected and `{cfg.default_model}` is ready."
        return True, f"Ollama is connected (pull `{cfg.default_model}` if missing)."

    # Prefer launching the CLI server (`ollama serve`) directly so port 11434 binds quickly.
    exe_path: str | None = shutil.which("ollama")
    is_desktop_tray = False

    if exe_path is None and os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        cli_candidates = (
            Path(local_app) / "Programs" / "Ollama" / "ollama.exe",
            Path(prog_files) / "Ollama" / "ollama.exe",
        )
        for cand in cli_candidates:
            if cand.is_file():
                exe_path = str(cand)
                break

        if exe_path is None:
            desktop_app = Path(local_app) / "Programs" / "Ollama" / "ollama app.exe"
            if desktop_app.is_file():
                exe_path = str(desktop_app)
                is_desktop_tray = True

    if not exe_path:
        return (
            False,
            "Ollama executable was not found on this machine. Please install Ollama first.",
        )

    args = [exe_path] if is_desktop_tray else [exe_path, "serve"]
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
    else:
        popen_kwargs["start_new_session"] = True

    try:
        subprocess.Popen(args, **popen_kwargs)
    except Exception as exc:
        return False, f"Failed to start Ollama: {exc}"

    for _ in range(16):
        time.sleep(0.5)
        check = check_ollama_service_status(cfg, timeout_seconds=1.0)
        if check["running"]:
            if check["has_primary_model"]:
                return True, f"Ollama connected! Model `{cfg.default_model}` is ready."
            return True, f"Ollama started (run `ollama pull {cfg.default_model}` if missing)."

    return (
        False,
        f"Started Ollama launch command, but {cfg.chat_endpoint} did not respond yet. Click Connect Ollama again in a moment.",
    )


DATABASE_VIEWER_TABLES: tuple[str, ...] = (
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
)

_MASKED_CONTACT_COLUMNS: frozenset[str] = frozenset({"phone", "email", "emergency_contact"})


@dataclass(frozen=True)
class HomeSummary:
    """Dynamic SQLite counts rendered on the simplified Home page."""

    total_patients: int
    total_medications: int
    total_appointments: int
    total_medical_documents: int
    appointments_by_status: pd.DataFrame
    patient_name: str


@dataclass(frozen=True)
class ReadOnlyTablePreview:
    """Read-only inspection result for a single SQLite table."""

    table_name: str
    row_count: int
    columns: tuple[str, ...]
    dataframe: pd.DataFrame
    masked_columns: tuple[str, ...]


def _open_readonly_sqlite(db_path: Path | str) -> sqlite3.Connection:
    """Open an existing SQLite database strictly in read-only mode."""
    resolved = Path(db_path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"SQLite database not found at: {resolved}")
    conn = sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def _mask_phone_numbers(text: str) -> str:
    """Replace leading digits of phone patterns with asterisks, keeping last 4."""
    return re.sub(
        r"(?:\+?\d[\d\s().-]{4,})(\d{4})",
        lambda m: f"***-***-{m.group(1)}",
        text,
    )


def _mask_email(text: str) -> str:
    """Mask local part of an email address while preserving domain context."""
    if "@" not in text:
        return "***"
    local, domain = text.split("@", 1)
    prefix = local[:2] if len(local) >= 2 else local[:1]
    return f"{prefix}***@{domain}"


def _mask_sensitive_field(column: str, value: Any) -> Any:
    """Mask personal contact details before rendering in the read-only viewer."""
    if value is None:
        return value
    raw = str(value).strip()
    if not raw:
        return value
    if column == "email":
        return _mask_email(raw)
    if column == "phone":
        return _mask_phone_numbers(raw)
    if column == "emergency_contact":
        masked = _mask_phone_numbers(raw)
        if "@" in masked:
            masked = re.sub(r"\S+@\S+", lambda m: _mask_email(m.group(0)), masked)
        return masked
    return value


def load_home_summary(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    account_id: int | None = None,
    patient_id: int | None = None,
) -> HomeSummary:
    """Fetch aggregate SQLite counts dynamically, scoped to active account/profile when given."""
    if not Path(db_path).exists():
        initialize_database(db_path, seed_if_empty=True)

    with closing(_open_readonly_sqlite(db_path)) as conn:
        if account_id is not None:
            total_patients = int(
                conn.execute(
                    "SELECT COUNT(*) FROM patients WHERE account_id = ?",
                    (int(account_id),),
                ).fetchone()[0]
            )
        else:
            total_patients = int(conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0])

        if patient_id is not None:
            pid = int(patient_id)
            total_medications = int(
                conn.execute("SELECT COUNT(*) FROM medications WHERE patient_id = ?", (pid,)).fetchone()[0]
            )
            total_appointments = int(
                conn.execute("SELECT COUNT(*) FROM appointments WHERE patient_id = ?", (pid,)).fetchone()[0]
            )
            total_documents = int(
                conn.execute("SELECT COUNT(*) FROM medical_documents WHERE patient_id = ?", (pid,)).fetchone()[0]
            )
            patient_row = conn.execute(
                "SELECT full_name FROM patients WHERE id = ?",
                (pid,),
            ).fetchone()
            status_rows = conn.execute(
                """
                SELECT status, COUNT(*) AS count
                FROM appointments
                WHERE patient_id = ?
                GROUP BY status
                ORDER BY count DESC, status ASC
                """,
                (pid,),
            ).fetchall()
        else:
            total_medications = int(conn.execute("SELECT COUNT(*) FROM medications").fetchone()[0])
            total_appointments = int(conn.execute("SELECT COUNT(*) FROM appointments").fetchone()[0])
            total_documents = int(conn.execute("SELECT COUNT(*) FROM medical_documents").fetchone()[0])
            patient_row = conn.execute(
                "SELECT full_name FROM patients ORDER BY id ASC LIMIT 1"
            ).fetchone()
            status_rows = conn.execute(
                "SELECT status, COUNT(*) AS count FROM appointments GROUP BY status ORDER BY count DESC, status ASC"
            ).fetchall()

    status_df = pd.DataFrame([dict(r) for r in status_rows])
    return HomeSummary(
        total_patients=total_patients,
        total_medications=total_medications,
        total_appointments=total_appointments,
        total_medical_documents=total_documents,
        appointments_by_status=status_df,
        patient_name=str(patient_row["full_name"]) if patient_row else "No Patient",
    )


def load_profile_notifications(
    patient_id: int,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Build actionable SQLite-backed notifications for the active family profile."""
    pid = int(patient_id)
    notifications: list[dict[str, Any]] = []

    with closing(_open_readonly_sqlite(db_path)) as conn:
        follow_ups = conn.execute(
            """
            SELECT id, title, category, due_date, priority, status
            FROM follow_up_tasks
            WHERE patient_id = ? AND status IN ('overdue', 'pending', 'in_progress')
            ORDER BY CASE status WHEN 'overdue' THEN 0 WHEN 'in_progress' THEN 1 ELSE 2 END,
                     due_date ASC
            """,
            (pid,),
        ).fetchall()
        for row in follow_ups:
            status = str(row["status"])
            sev = "high" if status == "overdue" or str(row["priority"]) == "high" else "medium"
            notifications.append(
                {
                    "severity": sev,
                    "category": "Follow-Up Task",
                    "title": str(row["title"]),
                    "detail": f"{row['category']} · Due {row['due_date']} ({status.replace('_', ' ').title()})",
                    "target_page": "Home",
                }
            )

        appts = conn.execute(
            """
            SELECT id, title, provider_name, appointment_at, status
            FROM appointments
            WHERE patient_id = ? AND status IN ('scheduled', 'confirmed')
            ORDER BY appointment_at ASC
            """,
            (pid,),
        ).fetchall()
        for row in appts:
            notifications.append(
                {
                    "severity": "info",
                    "category": "Upcoming Appointment",
                    "title": str(row["title"]),
                    "detail": f"{row['appointment_at']} · {row['provider_name']} ({row['status']})",
                    "target_page": "Appointment Guardian",
                }
            )

        pending_acts = conn.execute(
            """
            SELECT id, action_type, proposed_message, created_at
            FROM pending_actions
            WHERE patient_id = ? AND status = 'pending_approval'
            ORDER BY id DESC
            """,
            (pid,),
        ).fetchall()
        for row in pending_acts:
            notifications.append(
                {
                    "severity": "medium",
                    "category": "Reminder Approval",
                    "title": f"Pending approval: {row['action_type']}",
                    "detail": str(row["proposed_message"]),
                    "target_page": "Appointment Guardian",
                }
            )

        med_reviews = conn.execute(
            """
            SELECT id, medication_name, dosage, next_refill_date
            FROM medications
            WHERE patient_id = ? AND status = 'needs_review'
            ORDER BY COALESCE(next_refill_date, '9999-12-31') ASC
            """,
            (pid,),
        ).fetchall()
        for row in med_reviews:
            refill = row["next_refill_date"] or "Review needed"
            notifications.append(
                {
                    "severity": "medium",
                    "category": "Medication Review",
                    "title": f"{row['medication_name']} ({row['dosage']})",
                    "detail": f"Needs review / refill check ({refill})",
                    "target_page": "Prescription Intelligence",
                }
            )

    order = {"high": 0, "medium": 1, "info": 2}
    notifications.sort(key=lambda item: order.get(str(item["severity"]), 3))
    return notifications


def fetch_readonly_table_preview(
    table_name: str,
    *,
    limit: int = 250,
    db_path: Path | str = DEFAULT_DB_PATH,
    patient_id: int | None = None,
    account_id: int | None = None,
    mask_contacts: bool = True,
) -> ReadOnlyTablePreview:
    """Return a read-only preview of an allowlisted SQLite table with optional profile scoping."""
    if table_name not in DATABASE_VIEWER_TABLES:
        raise ValueError(
            f"Unsupported table '{table_name}'. Allowed tables: {', '.join(DATABASE_VIEWER_TABLES)}"
        )

    safe_limit = max(1, min(int(limit), 1000))
    if not Path(db_path).exists():
        initialize_database(db_path, seed_if_empty=True)

    where_clauses: list[str] = []
    where_params: list[Any] = []
    if table_name == "patients":
        if patient_id is not None:
            where_clauses.append('"id" = ?')
            where_params.append(int(patient_id))
        elif account_id is not None:
            where_clauses.append('"account_id" = ?')
            where_params.append(int(account_id))
    elif patient_id is not None:
        where_clauses.append('"patient_id" = ?')
        where_params.append(int(patient_id))

    where_sql = (" WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    with closing(_open_readonly_sqlite(db_path)) as conn:
        info_rows = conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
        columns = tuple(str(r["name"]) for r in info_rows)
        row_count = int(
            conn.execute(
                f'SELECT COUNT(*) FROM "{table_name}"{where_sql}',
                tuple(where_params),
            ).fetchone()[0]
        )

        order_clause = ' ORDER BY "id" DESC' if "id" in columns else ""
        data_rows = conn.execute(
            f'SELECT * FROM "{table_name}"{where_sql}{order_clause} LIMIT ?',
            (*where_params, safe_limit),
        ).fetchall()

    records: list[dict[str, Any]] = []
    masked_cols_found: set[str] = set()
    for row in data_rows:
        item = dict(row)
        if mask_contacts:
            for col in _MASKED_CONTACT_COLUMNS:
                if col in item and item[col] is not None and str(item[col]).strip():
                    item[col] = _mask_sensitive_field(col, item[col])
                    masked_cols_found.add(col)
        records.append(item)

    df = pd.DataFrame(records, columns=list(columns)) if columns else pd.DataFrame()
    return ReadOnlyTablePreview(
        table_name=table_name,
        row_count=row_count,
        columns=columns,
        dataframe=df,
        masked_columns=tuple(sorted(masked_cols_found)),
    )


def delete_family_profile(
    *,
    account_id: int,
    patient_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
    health_uploads_dir: Path | str = HEALTH_MEMORY_UPLOADS_DIR,
    rx_uploads_dir: Path | str = DEFAULT_UPLOADS_DIR,
    vector_dir: Path | str = FAISS_INDEX_DIR,
) -> dict[str, Any] | None:
    """Delete a family member profile, its SQLite records, FAISS index, and uploaded files."""
    from utils.vector_store import _patient_index_filename

    deleted = delete_patient_profile(
        account_id=account_id,
        patient_id=patient_id,
        db_path=db_path,
    )
    if deleted is None:
        return None

    target_pid = int(deleted["patient_id"])
    faiss_file = Path(vector_dir) / _patient_index_filename(target_pid)
    removed_faiss = False
    if faiss_file.is_file():
        faiss_file.unlink(missing_ok=True)
        removed_faiss = True

    health_root = Path(health_uploads_dir).resolve()
    rx_root = Path(rx_uploads_dir).resolve()

    patient_upload_dir = Path(health_uploads_dir) / f"patient_{target_pid}"
    if patient_upload_dir.is_dir():
        shutil.rmtree(patient_upload_dir, ignore_errors=True)

    for ref in deleted.get("file_refs") or []:
        candidate = Path(ref)
        if candidate.is_file():
            try:
                resolved = candidate.resolve()
                if resolved.is_relative_to(health_root) or resolved.is_relative_to(rx_root):
                    resolved.unlink(missing_ok=True)
            except OSError:
                pass

    deleted["removed_faiss"] = removed_faiss
    return deleted
