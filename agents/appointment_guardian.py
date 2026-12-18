"""Agent 3: Predictive Appointment Guardian adapted for MediTrack's existing core."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
import re
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd

from config import (
    APPOINTMENT_MODEL_PATH,
    RISK_LOW_MAX,
    RISK_MEDIUM_MAX,
    MediTrackConfig,
    load_config,
)
from database import (
    DEFAULT_DB_PATH,
    create_pending_action,
    fetch_appointment_by_id,
    fetch_appointments,
    fetch_follow_up_tasks,
    fetch_medical_documents,
    fetch_medications,
    fetch_patient_profile,
    fetch_primary_patient,
    record_agent_activity,
    review_pending_action,
    save_appointment_prediction,
)
from ollama_client import OllamaClient, OllamaError
from utils.appointment_preprocessing import (
    FEATURE_COLUMNS,
    prepare_single_appointment_features,
)
from utils.document_extractor import extract_document

AGENT_ID = "agent_3"
AGENT_NAME = "Appointment Guardian"

SAFETY_DISCLAIMER = (
    "Estimate only — this prediction reflects statistical attendance patterns in scheduling "
    "data, does not establish causation, and does not provide medical or clinical advice. "
    "Appointments are never automatically cancelled or rescheduled, and reminder approval "
    "records authorization only without sending SMS or claiming delivery."
)


class MissingModelDependencyError(ImportError):
    """Raised when scikit-learn or joblib is not yet installed to load the RF model."""


@dataclass
class ContributingFactor:
    """Explainable factor linked to the Random Forest prediction without causal claims."""

    factor_name: str
    observed_summary: str
    direction: str  # "higher_risk_association" | "lower_risk_association" | "neutral"
    probability_delta: float
    explanation: str


@dataclass
class RecommendedAction:
    """Administrative outreach suggestion gated by mandatory user approval."""

    action_type: str
    label: str
    proposed_message: str
    rationale: str
    requires_user_approval: bool = True


@dataclass
class AppointmentAssessment:
    """Full risk assessment produced by PredictiveAppointmentGuardian."""

    appointment_id: int
    patient_id: int
    patient_name: str
    appointment_at: str
    department: str
    provider_name: str
    sms_received: int
    no_show_probability: float | None
    risk_level: str
    needs_additional_reminder: bool
    booking_timestamp_available: bool = True
    prediction_available: bool = True
    contributing_factors: list[ContributingFactor] = field(default_factory=list)
    explanation_text: str = ""
    recommended_action: RecommendedAction | None = None
    model_version: str = ""
    disclaimer: str = SAFETY_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AppointmentGuidancePlan:
    """Extracted next-appointment booking details and pre-visit improvement goals."""

    patient_id: int
    source_filename: str
    appointment_title: str
    doctor_name: str
    specialty: str
    location: str
    recommended_date: str | None
    recommended_time: str
    book_by_date: str | None
    recommended_timeframe: str
    booking_urgency: str
    prep_instructions: str
    improvement_goals: list[str]
    summary_notes: str
    used_llm: bool
    model_name: str
    extracted_text_preview: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_GUIDANCE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "appointment_title": {"type": "string"},
        "doctor_name": {"type": "string"},
        "specialty": {"type": "string"},
        "location": {"type": "string"},
        "recommended_date": {"type": ["string", "null"]},
        "recommended_time": {"type": ["string", "null"]},
        "book_by_date": {"type": ["string", "null"]},
        "recommended_timeframe": {"type": "string"},
        "booking_urgency": {"type": "string"},
        "prep_instructions": {"type": "string"},
        "improvement_goals": {"type": "array", "items": {"type": "string"}},
        "summary_notes": {"type": "string"},
    },
    "required": [
        "appointment_title",
        "doctor_name",
        "specialty",
        "recommended_timeframe",
        "booking_urgency",
        "improvement_goals",
        "summary_notes",
    ],
}

_SPECIALTY_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("endocrin", "Endocrinology"),
    ("cardio", "Cardiology"),
    ("nephro", "Nephrology"),
    ("neuro", "Neurology"),
    ("dermat", "Dermatology"),
    ("ortho", "Orthopedics"),
    ("ophthal", "Ophthalmology"),
    ("pulmon", "Pulmonology"),
    ("gastro", "Gastroenterology"),
    ("internal medicine", "Internal Medicine"),
    ("primary care", "Primary Care"),
)


class PredictiveAppointmentGuardian:
    """Predicts missed-appointment likelihood and proposes human-approved reminders."""

    AGENT_ID = AGENT_ID
    AGENT_NAME = AGENT_NAME

    def __init__(
        self,
        *,
        db_path: Path | str = DEFAULT_DB_PATH,
        config: MediTrackConfig | None = None,
        model_path: Path | str = APPOINTMENT_MODEL_PATH,
        client: OllamaClient | None = None,
        low_max: float = RISK_LOW_MAX,
        medium_max: float = RISK_MEDIUM_MAX,
    ) -> None:
        self.db_path = db_path
        self.config = config if config is not None else load_config()
        self.model_path = Path(model_path)
        self.client = (
            client
            if client is not None
            else OllamaClient.from_config(
                self.config,
                agent_name=AGENT_ID,
                use_backup=False,
                allow_backup_fallback=False,
            )
        )
        self.low_max = low_max
        self.medium_max = medium_max
        self._bundle: dict[str, Any] | None = None

    def _load_bundle(self) -> dict[str, Any]:
        if self._bundle is None:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Trained appointment model not found at {self.model_path}."
                )
            try:
                import joblib
            except ImportError as exc:
                raise MissingModelDependencyError(
                    "Loading appointment_no_show_model.pkl requires 'joblib' and 'scikit-learn'."
                ) from exc
            try:
                self._bundle = joblib.load(self.model_path)
            except ModuleNotFoundError as exc:
                raise MissingModelDependencyError(
                    f"Missing ML dependency while unpickling {self.model_path.name}: {exc}."
                ) from exc
        return self._bundle

    @property
    def model_metadata(self) -> dict[str, Any]:
        bundle = self._load_bundle()
        return bundle.get("metrics", {})

    def categorize_risk(self, probability: float) -> str:
        """Map predicted probability into low, medium, or high attendance risk."""
        if probability < self.low_max:
            return "low"
        if probability < self.medium_max:
            return "medium"
        return "high"

    def _get_patient_appointment_history(
        self,
        *,
        patient_id: int,
        before_appointment_at: str,
        exclude_appointment_id: int,
    ) -> dict[str, Any]:
        all_appts = fetch_appointments(patient_id, db_path=self.db_path)
        prior_rows = [
            row
            for row in all_appts
            if int(row["id"]) != exclude_appointment_id
            and str(row.get("status", "")).lower() in {"completed", "no_show"}
            and str(row.get("appointment_at", "")) < str(before_appointment_at)
        ]
        prior_rows.sort(key=lambda r: str(r.get("appointment_at", "")))

        total_prior = len(prior_rows)
        prior_no_shows = sum(
            1 for row in prior_rows if str(row.get("status", "")).lower() == "no_show"
        )
        prior_no_show_rate = (prior_no_shows / total_prior) if total_prior > 0 else 0.0

        days_since_last = -1.0
        if total_prior > 0 and before_appointment_at:
            try:
                last_dt = datetime.fromisoformat(
                    str(prior_rows[-1]["appointment_at"]).replace("Z", "+00:00")
                ).replace(tzinfo=None)
                target_dt = datetime.fromisoformat(
                    str(before_appointment_at).replace("Z", "+00:00")
                ).replace(tzinfo=None)
                days_since_last = float(max(0, (target_dt.date() - last_dt.date()).days))
            except ValueError:
                days_since_last = -1.0

        return {
            "prior_appointments": total_prior,
            "prior_no_shows": prior_no_shows,
            "prior_no_show_rate": prior_no_show_rate,
            "days_since_last_appointment": days_since_last,
        }

    def _compute_local_factors(
        self,
        model: Any,
        features_df: pd.DataFrame,
        baseline: dict[str, dict[str, float]],
        base_prob: float,
    ) -> list[ContributingFactor]:
        """Estimate factor-level sensitivity on the trained Random Forest without causal claims."""
        row = features_df.iloc[0]
        factors: list[ContributingFactor] = []

        def delta_against(overrides: dict[str, float]) -> float:
            cf = features_df.copy()
            for col, val in overrides.items():
                if col in cf.columns:
                    cf[col] = val
            cf_prob = float(model.predict_proba(cf[FEATURE_COLUMNS])[0, 1])
            return float(round(base_prob - cf_prob, 4))

        lead_days = int(round(float(row["lead_time_days"])))
        lead_delta = delta_against(
            {
                "lead_time_days": 4.0,
                "log_lead_time_days": float(np.log1p(4.0)),
                "is_same_day_booking": 0,
                "is_long_lead_time": 0,
                "sms_x_lead_time": float(row["sms_received"]) * 4.0,
            }
        )
        if lead_days == 0:
            lead_summary = "Same-day booking (0 days lead time)"
            lead_note = (
                "Same-day bookings are strongly associated with higher attendance in "
                "historical clinic scheduling records."
            )
        elif lead_days >= 14:
            lead_summary = f"{lead_days} days between booking and visit"
            lead_note = (
                f"A {lead_days}-day wait between booking and visit correlates with higher "
                "missed-appointment rates in historical data."
            )
        else:
            lead_summary = f"{lead_days} days between booking and visit"
            lead_note = (
                f"A moderate {lead_days}-day lead time shows moderate association with "
                "historical missed-appointment rates."
            )
        factors.append(
            ContributingFactor(
                factor_name="Booking Lead Time",
                observed_summary=lead_summary,
                direction=(
                    "higher_risk_association"
                    if lead_delta > 0.02
                    else "lower_risk_association"
                    if lead_delta < -0.02
                    else "neutral"
                ),
                probability_delta=lead_delta,
                explanation=lead_note,
            )
        )

        prior_appts = int(row["prior_appointments"])
        prior_ns = int(row["prior_no_shows"])
        prior_rate = float(row["prior_no_show_rate"])
        hist_delta = delta_against(
            {
                "prior_appointments": max(1, prior_appts),
                "prior_completed": max(1, prior_appts),
                "prior_no_shows": 0,
                "prior_no_show_rate": 0.0,
                "is_first_recorded_visit": 0,
            }
        )
        if prior_appts == 0:
            hist_summary = "No prior completed or missed visits recorded"
            hist_note = (
                "No prior appointment history is recorded yet for this patient, so the "
                "estimate relies mainly on scheduling timing and reminder status."
            )
        elif prior_ns > 0:
            hist_summary = f"{prior_ns} missed out of {prior_appts} prior visits ({prior_rate:.0%})"
            hist_note = (
                f"Prior attendance records ({prior_ns} of {prior_appts} missed) correlate "
                "with elevated estimated no-show likelihood."
            )
        else:
            hist_summary = f"0 missed out of {prior_appts} prior visits"
            hist_note = (
                f"A track record of {prior_appts} attended prior visits correlates with "
                "lower estimated miss risk."
            )
        factors.append(
            ContributingFactor(
                factor_name="Prior Attendance Pattern",
                observed_summary=hist_summary,
                direction=(
                    "higher_risk_association"
                    if hist_delta > 0.02
                    else "lower_risk_association"
                    if hist_delta < -0.02
                    else "neutral"
                ),
                probability_delta=hist_delta,
                explanation=hist_note,
            )
        )

        sms_sent = int(row["sms_received"])
        if sms_sent == 0:
            sms_delta = delta_against(
                {
                    "sms_received": 1,
                    "sms_x_lead_time": float(lead_days),
                }
            )
            sms_summary = "No reminder SMS delivery recorded (default 0 / unknown)"
            sms_note = (
                "No SMS delivery is recorded for this visit; reminders are associated with "
                "improved attendance on multi-day advance bookings."
            )
        else:
            sms_delta = delta_against(
                {
                    "sms_received": 0,
                    "sms_x_lead_time": 0.0,
                }
            )
            sms_summary = "SMS reminder recorded"
            sms_note = "An SMS reminder is recorded for this appointment."
        factors.append(
            ContributingFactor(
                factor_name="Reminder Coverage",
                observed_summary=sms_summary,
                direction=(
                    "higher_risk_association"
                    if sms_delta > 0.015
                    else "lower_risk_association"
                    if sms_delta < -0.015
                    else "neutral"
                ),
                probability_delta=sms_delta,
                explanation=sms_note,
            )
        )

        appt_dow = int(row["appointment_day_of_week"])
        sched_hour = int(row["scheduled_hour"])
        dow_names = [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        ]
        timing_delta = delta_against(
            {
                "scheduled_hour": baseline.get("scheduled_hour", {}).get("mean", 11.0),
                "scheduled_day_of_week": baseline.get("scheduled_day_of_week", {}).get("mean", 2.0),
                "appointment_day_of_week": baseline.get("appointment_day_of_week", {}).get("mean", 2.0),
                "is_monday_appointment": 0,
                "is_weekend_appointment": 0,
            }
        )
        factors.append(
            ContributingFactor(
                factor_name="Scheduling Day & Booking Hour",
                observed_summary=f"Booked at {sched_hour:02d}:00 for {dow_names[appt_dow]}",
                direction=(
                    "higher_risk_association"
                    if timing_delta > 0.015
                    else "lower_risk_association"
                    if timing_delta < -0.015
                    else "neutral"
                ),
                probability_delta=timing_delta,
                explanation=(
                    f"Appointment day ({dow_names[appt_dow]}) and booking time ({sched_hour:02d}:00) "
                    "are evaluated against historical clinic scheduling patterns."
                ),
            )
        )

        factors.sort(key=lambda f: abs(f.probability_delta), reverse=True)
        return factors

    def _suggest_action(
        self,
        appointment: dict[str, Any],
        probability: float,
        risk_level: str,
    ) -> RecommendedAction:
        patient_name = str(appointment.get("patient_name") or "Patient")
        appt_date = str(appointment["appointment_at"])[:16].replace("T", " ")
        dept = str(
            appointment.get("department") or appointment.get("specialty") or "Clinic"
        )
        sms_sent = int(bool(appointment.get("sms_received", 0)))

        if risk_level == "high":
            action_type = (
                "send_sms_and_phone_confirmation"
                if not sms_sent
                else "phone_confirmation_call"
            )
            label = "Queue High-Priority Confirmation Outreach (Requires Approval)"
            msg = (
                f"Hello {patient_name}, this is a supportive reminder from MediTrack regarding "
                f"your upcoming {dept} appointment on {appt_date}. Please reply CONFIRM to keep "
                "your slot or let our scheduling team know if you need assistance."
            )
            rationale = (
                f"Estimated no-show risk is high ({probability:.1%}). Suggesting polite "
                "confirmation outreach while preserving the existing appointment."
            )
        elif risk_level == "medium":
            action_type = "send_sms_reminder" if not sms_sent else "send_followup_reminder"
            label = "Queue Additional Reminder Message (Requires Approval)"
            msg = (
                f"Hello {patient_name}, friendly reminder from MediTrack about your {dept} "
                f"visit scheduled for {appt_date}. Reply YES to confirm attendance."
            )
            rationale = (
                f"Estimated no-show risk is moderate ({probability:.1%}). An additional "
                "reminder may help support attendance."
            )
        else:
            action_type = "standard_reminder_only"
            label = "Standard Schedule Monitoring (No Extra Outreach Needed)"
            msg = (
                f"Standard confirmation workflow for {patient_name}'s {dept} visit on {appt_date}."
            )
            rationale = (
                f"Estimated no-show risk is low ({probability:.1%}). Standard scheduling workflow "
                "is sufficient."
            )

        return RecommendedAction(
            action_type=action_type,
            label=label,
            proposed_message=msg,
            rationale=rationale,
            requires_user_approval=True,
        )

    @staticmethod
    def _compose_explanation_text(
        probability: float,
        risk_level: str,
        factors: list[ContributingFactor],
    ) -> str:
        top_lines = [
            f"- {f.factor_name} ({f.observed_summary}): {f.explanation}"
            for f in factors[:3]
        ]
        return (
            f"Estimated missed-appointment likelihood: {probability:.1%} ({risk_level.upper()} risk). "
            "This statistical estimate is based on historical scheduling and attendance patterns "
            "(correlation only, not causation):\n" + "\n".join(top_lines)
        )

    def predict_appointment(
        self,
        appointment_id: int,
        *,
        persist_prediction: bool = True,
        log_activity: bool = True,
    ) -> AppointmentAssessment:
        """Predict missed-appointment likelihood for one appointment from SQLite."""
        appointment = fetch_appointment_by_id(int(appointment_id), db_path=self.db_path)
        if not appointment:
            raise ValueError(f"Appointment not found: {appointment_id}")

        patient_id = int(appointment["patient_id"])
        department = str(
            appointment.get("department") or appointment.get("specialty") or "General Clinic"
        )
        sms_received = int(bool(appointment.get("sms_received") or 0))
        scheduled_at_raw = appointment.get("scheduled_at")

        # Handle unavailable historical booking timestamps honestly without fabricating features.
        if not isinstance(scheduled_at_raw, str) or not scheduled_at_raw.strip():
            explanation = (
                "Attendance risk estimate unavailable: booking timestamp (scheduled_at) "
                "was not recorded for this appointment, so lead-time features cannot be "
                "computed without fabricating values."
            )
            assessment = AppointmentAssessment(
                appointment_id=int(appointment["id"]),
                patient_id=patient_id,
                patient_name=str(appointment.get("patient_name") or "Unknown Patient"),
                appointment_at=str(appointment["appointment_at"]),
                department=department,
                provider_name=str(appointment.get("provider_name") or "Assigned Clinician"),
                sms_received=sms_received,
                no_show_probability=None,
                risk_level="unknown",
                needs_additional_reminder=False,
                booking_timestamp_available=False,
                prediction_available=False,
                contributing_factors=[],
                explanation_text=explanation,
                recommended_action=None,
                model_version="rf-noshow-v1.0",
            )
            if log_activity:
                record_agent_activity(
                    patient_id=patient_id,
                    agent_id=self.AGENT_ID,
                    agent_name=self.AGENT_NAME,
                    model_name=self.client.model,
                    action="Predict appointment no-show risk",
                    summary=(
                        f"Skipped RF prediction for appointment #{appointment['id']} "
                        f"({department}): booking timestamp (scheduled_at) unavailable."
                    ),
                    status="warning",
                    structured_payload={
                        "appointment_id": assessment.appointment_id,
                        "prediction_available": False,
                        "missing_field": "scheduled_at",
                    },
                    db_path=self.db_path,
                )
            return assessment

        bundle = self._load_bundle()
        model = bundle["model"]
        baseline = bundle.get("feature_baseline", {})
        model_version = str(bundle.get("model_version", "rf-noshow-v1.0"))

        history = self._get_patient_appointment_history(
            patient_id=patient_id,
            before_appointment_at=str(appointment["appointment_at"]),
            exclude_appointment_id=int(appointment["id"]),
        )
        feature_input = {
            "scheduled_at": scheduled_at_raw.strip(),
            "appointment_at": str(appointment["appointment_at"]),
            "sms_received": sms_received,
        }
        features_df = prepare_single_appointment_features(feature_input, history)

        prob = float(model.predict_proba(features_df[FEATURE_COLUMNS])[0, 1])
        prob = max(0.0, min(1.0, prob))
        risk_level = self.categorize_risk(prob)
        needs_reminder = risk_level in {"medium", "high"} or (
            prob >= 0.25 and not sms_received
        )

        factors = self._compute_local_factors(model, features_df, baseline, prob)
        explanation_text = self._compose_explanation_text(prob, risk_level, factors)
        recommended_action = self._suggest_action(appointment, prob, risk_level)

        if persist_prediction:
            save_appointment_prediction(
                appointment_id=int(appointment["id"]),
                patient_id=patient_id,
                no_show_probability=prob,
                risk_level=risk_level,
                contributing_factors=[asdict(f) for f in factors],
                explanation_text=explanation_text,
                recommended_action=recommended_action.label,
                model_version=model_version,
                db_path=self.db_path,
            )

        assessment = AppointmentAssessment(
            appointment_id=int(appointment["id"]),
            patient_id=patient_id,
            patient_name=str(appointment.get("patient_name") or "Unknown Patient"),
            appointment_at=str(appointment["appointment_at"]),
            department=department,
            provider_name=str(appointment.get("provider_name") or "Assigned Clinician"),
            sms_received=sms_received,
            no_show_probability=round(prob, 4),
            risk_level=risk_level,
            needs_additional_reminder=needs_reminder,
            booking_timestamp_available=True,
            prediction_available=True,
            contributing_factors=factors,
            explanation_text=explanation_text,
            recommended_action=recommended_action,
            model_version=model_version,
        )

        if log_activity:
            record_agent_activity(
                patient_id=patient_id,
                agent_id=self.AGENT_ID,
                agent_name=self.AGENT_NAME,
                model_name=self.client.model,
                action="Predict appointment no-show risk",
                summary=(
                    f"Assessed appointment #{appointment['id']} ({department}): "
                    f"{assessment.no_show_probability:.1%} ({risk_level} risk)."
                ),
                status="warning" if risk_level in {"medium", "high"} else "completed",
                structured_payload={
                    "appointment_id": assessment.appointment_id,
                    "no_show_probability": assessment.no_show_probability,
                    "risk_level": assessment.risk_level,
                    "rf_model_version": model_version,
                },
                db_path=self.db_path,
            )

        return assessment

    def assess_upcoming_appointments(
        self,
        patient_id: int | None = None,
        *,
        persist_predictions: bool = True,
        log_activity: bool = True,
    ) -> list[AppointmentAssessment]:
        """Evaluate all upcoming (scheduled or confirmed) appointments from SQLite."""
        resolved_patient_id = patient_id
        if resolved_patient_id is None:
            primary = fetch_primary_patient(db_path=self.db_path)
            if primary is None:
                return []
            resolved_patient_id = int(primary["id"])

        appointments = fetch_appointments(resolved_patient_id, db_path=self.db_path)
        upcoming = [
            appt
            for appt in appointments
            if str(appt.get("status", "")).lower() in {"scheduled", "confirmed"}
        ]
        assessments = [
            self.predict_appointment(
                int(appt["id"]),
                persist_prediction=persist_predictions,
                log_activity=log_activity,
            )
            for appt in upcoming
        ]
        assessments.sort(
            key=lambda a: (
                a.no_show_probability is not None,
                a.no_show_probability if a.no_show_probability is not None else -1.0,
            ),
            reverse=True,
        )
        return assessments

    def queue_reminder_for_approval(
        self,
        assessment: AppointmentAssessment,
        *,
        log_activity: bool = True,
    ) -> int:
        """Create a pending human-approval action without sending any message."""
        if not assessment.prediction_available or not assessment.recommended_action:
            raise ValueError(
                "Assessment has no recommended_action (prediction may be unavailable)."
            )
        action = assessment.recommended_action
        action_id = create_pending_action(
            agent_id=self.AGENT_ID,
            agent_name=self.AGENT_NAME,
            patient_id=assessment.patient_id,
            appointment_id=assessment.appointment_id,
            action_type=action.action_type,
            proposed_message=action.proposed_message,
            rationale=action.rationale,
            db_path=self.db_path,
        )
        if log_activity:
            record_agent_activity(
                patient_id=assessment.patient_id,
                agent_id=self.AGENT_ID,
                agent_name=self.AGENT_NAME,
                model_name=self.client.model,
                action="Queue reminder action for approval",
                summary=(
                    f"Queued reminder action #{action_id} ({action.action_type}) for "
                    f"appointment #{assessment.appointment_id}; awaiting user approval."
                ),
                status="pending",
                structured_payload={
                    "action_id": action_id,
                    "appointment_id": assessment.appointment_id,
                    "action_type": action.action_type,
                    "requires_user_approval": True,
                },
                db_path=self.db_path,
            )
        return action_id

    def review_queued_action(
        self,
        action_id: int,
        decision: str,
        approved_by: str = "patient_or_coordinator",
        *,
        log_activity: bool = True,
    ) -> dict[str, Any] | None:
        """Record explicit user approval or rejection without sending SMS or claiming delivery."""
        updated = review_pending_action(
            action_id=action_id,
            decision=decision,
            approved_by=approved_by,
            db_path=self.db_path,
        )
        if updated is not None and log_activity:
            record_agent_activity(
                patient_id=int(updated["patient_id"]),
                agent_id=self.AGENT_ID,
                agent_name=self.AGENT_NAME,
                model_name=self.client.model,
                action="Review queued reminder action",
                summary=(
                    f"Recorded '{decision}' for pending action #{action_id} by {approved_by} "
                    "(authorization recorded only; no SMS dispatched)."
                ),
                status="completed",
                structured_payload={
                    "action_id": action_id,
                    "appointment_id": updated.get("appointment_id"),
                    "decision": decision,
                    "approved_by": approved_by,
                    "sms_dispatched": False,
                },
                db_path=self.db_path,
            )
        return updated

    @staticmethod
    def _coerce_iso_date(raw: Any) -> str | None:
        if not raw or not isinstance(raw, str):
            return None
        cleaned = raw.strip()
        match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", cleaned)
        if match:
            try:
                date.fromisoformat(match.group(1))
                return match.group(1)
            except ValueError:
                return None
        for fmt in ("%d %B %Y", "%B %d, %Y", "%b %d, %Y", "%d %b %Y", "%m/%d/%Y"):
            try:
                return datetime.strptime(cleaned, fmt).date().isoformat()
            except ValueError:
                continue
        return None

    @staticmethod
    def _coerce_hhmm(raw: Any) -> str:
        if not raw or not isinstance(raw, str):
            return "09:30"
        match = re.search(r"\b(\d{1,2}):(\d{2})(?:\s*([AaPp][Mm]))?\b", raw.strip())
        if not match:
            return "09:30"
        hour = int(match.group(1))
        minute = int(match.group(2))
        ampm = (match.group(3) or "").lower()
        if ampm == "pm" and hour < 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            return f"{hour:02d}:{minute:02d}"
        return "09:30"

    @classmethod
    def _heuristic_extract_from_text(
        cls,
        *,
        patient_id: int,
        filename: str,
        text: str,
        patient_record: dict[str, Any] | None = None,
        used_llm: bool = False,
        model_name: str = "qwen3:4b",
    ) -> AppointmentGuidancePlan:
        """Deterministic extraction fallback when local Ollama is offline."""
        today = date.today()
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

        # Doctor name
        doc_match = re.search(r"\bDr\.?\s+[A-Z][a-zA-Z.\-]+(?:\s+[A-Z][a-zA-Z.\-]+){0,2}", text)
        doctor_name = (
            doc_match.group(0).strip()
            if doc_match
            else str((patient_record or {}).get("primary_physician") or "Assigned Clinician").split("(")[0].strip()
        )

        # Specialty
        lower_text = text.lower()
        specialty = "Follow-Up Clinic"
        for kw, label in _SPECIALTY_KEYWORDS:
            if kw in lower_text:
                specialty = label
                break

        # Recommended date & timeframe
        rec_date: str | None = None
        timeframe = "Next recommended follow-up"
        urgency = "Routine"

        rel_match = re.search(
            r"\b(?:in|within|after|follow[- ]?up\s+(?:in|within)?)\s+(\d+)\s+(day|days|week|weeks|month|months)\b",
            lower_text,
        )
        if rel_match:
            qty = int(rel_match.group(1))
            unit = rel_match.group(2)
            days_offset = qty * (30 if unit.startswith("month") else (7 if unit.startswith("week") else 1))
            rec_date = (today + timedelta(days=days_offset)).isoformat()
            timeframe = f"In {qty} {unit}"
            if days_offset <= 7:
                urgency = "Priority"
            elif days_offset <= 21:
                urgency = "Soon"
        else:
            date_match = re.search(
                r"\b(\d{4}-\d{2}-\d{2}|\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4})\b",
                text,
            )
            if date_match:
                parsed = cls._coerce_iso_date(date_match.group(1))
                if parsed:
                    rec_date = parsed
                    timeframe = f"Scheduled/recommended for {parsed}"
                    delta = (date.fromisoformat(parsed) - today).days
                    if delta <= 7:
                        urgency = "Priority"
                    elif delta <= 21:
                        urgency = "Soon"

        if rec_date is None:
            rec_date = (today + timedelta(days=14)).isoformat()
            timeframe = "Recommended in 2 weeks (default follow-up window — verify exact date)"

        rec_dt_obj = date.fromisoformat(rec_date)
        book_by_dt = max(today, rec_dt_obj - timedelta(days=7))
        book_by_str = book_by_dt.isoformat()

        # Appointment title
        if specialty != "Follow-Up Clinic":
            appt_title = f"{specialty} Follow-Up"
        elif "lab" in lower_text or "hba1c" in lower_text or "blood test" in lower_text:
            appt_title = "Lab Review & Follow-Up"
        else:
            appt_title = "Doctor Follow-Up Visit"

        # Improvement goals & prep instructions extracted from clinical action/goal lines
        goal_keywords = (
            "hba1c",
            "glucose",
            "sugar",
            "blood pressure",
            "bp",
            "cholesterol",
            "lipid",
            "fasting",
            "bring",
            "repeat",
            "test",
            "report",
            "log",
            "monitor",
            "exercise",
            "diet",
            "medication list",
            "follow-up",
            "follow up",
            "improve",
            "target",
            "reduce",
            "check",
        )
        goals: list[str] = []
        for ln in lines:
            clean_ln = re.sub(r"^[-*•\d.)\s]+", "", ln).strip()
            if len(clean_ln) < 10:
                continue
            if any(k in clean_ln.lower() for k in goal_keywords):
                if clean_ln not in goals:
                    goals.append(clean_ln[:180])
                if len(goals) >= 5:
                    break

        if not goals:
            goals = [
                "Bring your current medication list and any recent lab or blood pressure logs.",
                "Note any new symptoms or questions to discuss at the next visit.",
            ]

        prep_text = "; ".join(goals[:3])
        summary_notes = (
            f"Extracted from '{filename}'. Target window: {timeframe}. "
            f"Recommended to book slot by {book_by_str}."
        )
        return AppointmentGuidancePlan(
            patient_id=int(patient_id),
            source_filename=filename,
            appointment_title=appt_title,
            doctor_name=doctor_name,
            specialty=specialty,
            location="Main Clinic",
            recommended_date=rec_date,
            recommended_time="09:30",
            book_by_date=book_by_str,
            recommended_timeframe=timeframe,
            booking_urgency=urgency,
            prep_instructions=prep_text,
            improvement_goals=goals,
            summary_notes=summary_notes,
            used_llm=used_llm,
            model_name=model_name,
            extracted_text_preview=text[:1500].strip(),
        )

    def extract_appointment_guidance_from_bytes(
        self,
        *,
        patient_id: int,
        filename: str,
        raw_bytes: bytes,
        use_llm: bool = True,
    ) -> AppointmentGuidancePlan:
        """Extract next-appointment booking info and pre-visit improvement goals from an uploaded file."""
        if not raw_bytes:
            raise ValueError(f"Uploaded file '{filename}' is empty.")

        patient = fetch_patient_profile(int(patient_id), db_path=self.db_path)
        if patient is None:
            patient = fetch_primary_patient(db_path=self.db_path)
        if patient is None:
            raise ValueError(f"Patient profile {patient_id} not found.")

        suffix = Path(filename).suffix or ".txt"
        started = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / f"upload{suffix}"
            tmp_path.write_bytes(raw_bytes)
            extracted = extract_document(tmp_path)

        text = (extracted.full_text or "").strip()
        if not text:
            raise ValueError(f"Could not extract readable text from '{filename}'.")

        fallback = self._heuristic_extract_from_text(
            patient_id=int(patient_id),
            filename=filename,
            text=text,
            patient_record=patient,
            model_name=self.client.model,
        )

        if not use_llm:
            return fallback

        today_str = date.today().isoformat()
        prompt = (
            f"Today's Date: {today_str}\n"
            f"Patient: {patient['full_name']} (Chronic Conditions: {patient.get('chronic_conditions') or 'None'})\n"
            f"Document Name: {filename}\n\n"
            f"<medical_document>\n{text[:4500]}\n</medical_document>\n\n"
            "Extract the next recommended appointment booking details and what the patient should "
            "improve, track, or prepare before that next visit.\n"
            "Rules:\n"
            "1. Use ONLY information grounded in the document and patient profile.\n"
            "2. Do NOT diagnose conditions or recommend changing prescription dosages.\n"
            "3. Convert relative timeframes like 'in 2 weeks' or 'in 3 months' into YYYY-MM-DD using Today's Date.\n"
            "4. Set book_by_date to an appropriate YYYY-MM-DD date to call/book ahead of the visit.\n"
            "5. List 2 to 5 clear, practical items in improvement_goals (e.g., repeat labs, track glucose/BP, bring reports).\n"
            "6. Return JSON with keys: appointment_title, doctor_name, specialty, location, recommended_date, "
            "recommended_time, book_by_date, recommended_timeframe, booking_urgency, prep_instructions, improvement_goals, summary_notes."
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are MediTrack's Appointment Guardian Assistant. Output valid JSON strictly. "
                    "Never invent facts not supported by the text."
                ),
            },
            {"role": "user", "content": prompt},
        ]

        plan = fallback
        original_timeout = self.client.timeout
        try:
            self.client.timeout = max(self.client.timeout, 180.0)
            resp = self.client.chat(
                messages,
                response_format="json",
                options={"temperature": 0.1, "num_predict": 700},
                think=False,
                use_backup=False,
            )
            data = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}
            rec_date = self._coerce_iso_date(data.get("recommended_date")) or fallback.recommended_date
            book_by = self._coerce_iso_date(data.get("book_by_date")) or fallback.book_by_date
            goals = [str(g).strip() for g in (data.get("improvement_goals") or []) if str(g).strip()]
            if not goals:
                goals = fallback.improvement_goals

            urgency_raw = str(data.get("booking_urgency") or fallback.booking_urgency).strip().title()
            urgency = urgency_raw if urgency_raw in {"Priority", "Soon", "Routine"} else fallback.booking_urgency

            plan = AppointmentGuidancePlan(
                patient_id=int(patient_id),
                source_filename=filename,
                appointment_title=str(data.get("appointment_title") or "").strip() or fallback.appointment_title,
                doctor_name=str(data.get("doctor_name") or "").strip() or fallback.doctor_name,
                specialty=str(data.get("specialty") or "").strip() or fallback.specialty,
                location=str(data.get("location") or "").strip() or fallback.location,
                recommended_date=rec_date,
                recommended_time=self._coerce_hhmm(data.get("recommended_time")),
                book_by_date=book_by,
                recommended_timeframe=str(data.get("recommended_timeframe") or "").strip() or fallback.recommended_timeframe,
                booking_urgency=urgency,
                prep_instructions=str(data.get("prep_instructions") or "").strip() or "; ".join(goals[:3]),
                improvement_goals=goals[:5],
                summary_notes=str(data.get("summary_notes") or "").strip() or fallback.summary_notes,
                used_llm=True,
                model_name=resp.model,
                extracted_text_preview=text[:1500],
            )
        except (OllamaError, Exception):
            plan = fallback
        finally:
            self.client.timeout = original_timeout

        latency_ms = int((time.perf_counter() - started) * 1000)
        record_agent_activity(
            patient_id=int(patient_id),
            agent_id=self.AGENT_ID,
            agent_name=self.AGENT_NAME,
            model_name=plan.model_name,
            action="Extract next appointment & improvement goals",
            summary=(
                f"Prepared booking plan '{plan.appointment_title}' ({plan.recommended_timeframe}) "
                f"with {len(plan.improvement_goals)} improvement goal(s) from '{filename}'."
            ),
            status="completed",
            latency_ms=latency_ms,
            structured_payload={
                "source_filename": filename,
                "recommended_date": plan.recommended_date,
                "book_by_date": plan.book_by_date,
                "used_llm": plan.used_llm,
            },
            db_path=self.db_path,
        )
        return plan

    def analyze_next_appointment_improvements(
        self,
        patient_id: int,
        *,
        use_llm: bool = True,
    ) -> AppointmentGuidancePlan:
        """Analyze a profile's SQLite appointments, follow-ups, meds, and docs for next-visit goals."""
        target_pid = int(patient_id)
        patient = fetch_patient_profile(target_pid, db_path=self.db_path)
        if patient is None:
            raise ValueError(f"Patient profile {target_pid} not found.")

        appts = fetch_appointments(target_pid, db_path=self.db_path)
        tasks = fetch_follow_up_tasks(target_pid, db_path=self.db_path)
        docs = fetch_medical_documents(target_pid, db_path=self.db_path)
        meds = fetch_medications(target_pid, db_path=self.db_path)

        upcoming = [a for a in appts if a.get("status") in {"scheduled", "confirmed"}]
        next_appt = upcoming[0] if upcoming else (appts[-1] if appts else None)

        today = date.today()
        if next_appt and next_appt.get("status") in {"scheduled", "confirmed"}:
            rec_date = str(next_appt["appointment_at"])[:10]
            rec_time = str(next_appt["appointment_at"])[11:16] or "09:30"
            title = str(next_appt["title"])
            doctor = str(next_appt["provider_name"])
            specialty = str(next_appt["specialty"])
            location = str(next_appt["location"])
            timeframe = f"Already scheduled on {rec_date}"
        else:
            rec_date = (today + timedelta(days=14)).isoformat()
            rec_time = "09:30"
            title = "Routine Care Follow-Up"
            doctor = str(patient.get("primary_physician") or "Primary Physician").split("(")[0].strip()
            specialty = "Primary Care"
            location = "Main Clinic"
            timeframe = "Recommended to book within 2 weeks"

        open_tasks = [t for t in tasks if t.get("status") in {"overdue", "pending", "in_progress"}]
        review_meds = [m for m in meds if m.get("status") == "needs_review"]

        fallback_goals: list[str] = []
        for task in open_tasks[:3]:
            fallback_goals.append(
                f"{task['title']} ({task['category']}, due {task['due_date']}, status: {task['status']})"
            )
        for med in review_meds[:2]:
            fallback_goals.append(
                f"Review medication {med['medication_name']} ({med['dosage']}) — check refill/adherence"
            )
        if next_appt and next_appt.get("prep_instructions"):
            fallback_goals.append(f"Visit preparation: {next_appt['prep_instructions']}")
        if not fallback_goals:
            fallback_goals = [
                "Bring an updated list of active medications and any recent home measurements.",
                "Upload any new lab reports so your care summary stays current.",
            ]

        urgency = "Priority" if any(t.get("status") == "overdue" for t in open_tasks) else (
            "Soon" if open_tasks or review_meds else "Routine"
        )
        book_by = max(today, date.fromisoformat(rec_date) - timedelta(days=7)).isoformat()

        fallback = AppointmentGuidancePlan(
            patient_id=target_pid,
            source_filename="Patient SQLite Records",
            appointment_title=title,
            doctor_name=doctor,
            specialty=specialty,
            location=location,
            recommended_date=rec_date,
            recommended_time=rec_time,
            book_by_date=book_by,
            recommended_timeframe=timeframe,
            booking_urgency=urgency,
            prep_instructions="; ".join(fallback_goals[:3]),
            improvement_goals=fallback_goals,
            summary_notes=(
                f"Based on {len(open_tasks)} open follow-up task(s), {len(upcoming)} upcoming visit(s), "
                f"and {len(docs)} stored document(s) for {patient['full_name']}."
            ),
            used_llm=False,
            model_name=self.client.model,
        )

        if not use_llm:
            return fallback

        context_lines = [
            f"Patient: {patient['full_name']} (Conditions: {patient.get('chronic_conditions') or 'None'})",
            f"Upcoming Appointments: {[(a['title'], a['appointment_at'], a['prep_instructions']) for a in upcoming[:3]]}",
            f"Open Follow-Up Tasks: {[(t['title'], t['due_date'], t['status']) for t in open_tasks[:5]]}",
            f"Medications Needing Review: {[(m['medication_name'], m['dosage'], m['next_refill_date']) for m in review_meds[:3]]}",
            f"Recent Medical Documents: {[(d['title'], d['document_date'], d['summary'][:200]) for d in docs[:3]]}",
        ]
        prompt = (
            f"Today's Date: {today.isoformat()}\n\n"
            + "\n".join(context_lines)
            + "\n\nSummarize when the patient should book/prepare for their next appointment and "
            "list concrete improvement/preparation goals they should aim for before that visit. "
            "Return JSON with keys: appointment_title, doctor_name, specialty, location, recommended_date, "
            "recommended_time, book_by_date, recommended_timeframe, booking_urgency, prep_instructions, "
            "improvement_goals, summary_notes. Do not diagnose or suggest dosage changes."
        )
        original_timeout = self.client.timeout
        try:
            self.client.timeout = max(self.client.timeout, 180.0)
            resp = self.client.chat(
                [
                    {
                        "role": "system",
                        "content": "You are MediTrack's Appointment Guardian Assistant. Return valid JSON.",
                    },
                    {"role": "user", "content": prompt},
                ],
                response_format="json",
                options={"temperature": 0.1, "num_predict": 700},
                think=False,
                use_backup=False,
            )
            data = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}
            goals = [str(g).strip() for g in (data.get("improvement_goals") or []) if str(g).strip()] or fallback.improvement_goals
            return AppointmentGuidancePlan(
                patient_id=target_pid,
                source_filename="Patient SQLite Records",
                appointment_title=str(data.get("appointment_title") or "").strip() or fallback.appointment_title,
                doctor_name=str(data.get("doctor_name") or "").strip() or fallback.doctor_name,
                specialty=str(data.get("specialty") or "").strip() or fallback.specialty,
                location=str(data.get("location") or "").strip() or fallback.location,
                recommended_date=self._coerce_iso_date(data.get("recommended_date")) or fallback.recommended_date,
                recommended_time=self._coerce_hhmm(data.get("recommended_time")) if data.get("recommended_time") else fallback.recommended_time,
                book_by_date=self._coerce_iso_date(data.get("book_by_date")) or fallback.book_by_date,
                recommended_timeframe=str(data.get("recommended_timeframe") or "").strip() or fallback.recommended_timeframe,
                booking_urgency=str(data.get("booking_urgency") or fallback.booking_urgency).strip().title(),
                prep_instructions=str(data.get("prep_instructions") or "").strip() or fallback.prep_instructions,
                improvement_goals=goals[:5],
                summary_notes=str(data.get("summary_notes") or "").strip() or fallback.summary_notes,
                used_llm=True,
                model_name=resp.model,
            )
        except (OllamaError, Exception):
            return fallback
        finally:
            self.client.timeout = original_timeout
