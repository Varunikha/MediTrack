"""Shared data cleaning and feature engineering pipeline for Appointment Guardian."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd


# Strictly operational and longitudinal engagement features:
# Excludes Gender, Scholarship (socioeconomic aid), Neighbourhood, and medical diagnoses
# to avoid discriminatory or clinical decision-making.
FEATURE_COLUMNS: list[str] = [
    "lead_time_days",
    "log_lead_time_days",
    "is_same_day_booking",
    "is_long_lead_time",
    "scheduled_hour",
    "scheduled_day_of_week",
    "appointment_day_of_week",
    "is_monday_appointment",
    "is_weekend_appointment",
    "sms_received",
    "sms_x_lead_time",
    "prior_appointments",
    "prior_completed",
    "prior_no_shows",
    "prior_no_show_rate",
    "days_since_last_appointment",
    "is_first_recorded_visit",
]

FEATURE_LABELS: dict[str, str] = {
    "lead_time_days": "Booking lead time (days)",
    "log_lead_time_days": "Log-scaled lead time",
    "is_same_day_booking": "Same-day booking indicator",
    "is_long_lead_time": "Extended lead time (>= 14 days)",
    "scheduled_hour": "Hour appointment was booked",
    "scheduled_day_of_week": "Day of week booked",
    "appointment_day_of_week": "Appointment day of week",
    "is_monday_appointment": "Monday appointment indicator",
    "is_weekend_appointment": "Weekend appointment indicator",
    "sms_received": "Reminder SMS sent",
    "sms_x_lead_time": "Reminder status x lead time interaction",
    "prior_appointments": "Prior recorded visits",
    "prior_completed": "Prior completed visits",
    "prior_no_shows": "Prior missed appointments",
    "prior_no_show_rate": "Historical missed-appointment ratio",
    "days_since_last_appointment": "Days since previous visit",
    "is_first_recorded_visit": "First recorded visit indicator",
}

EXCLUDED_SENSITIVE_COLUMNS = [
    "Gender",
    "Scholarship",
    "Neighbourhood",
    "Hipertension",
    "Diabetes",
    "Alcoholism",
    "Handcap",
]


@dataclass
class CleaningReport:
    """Audit summary of records cleaned during Kaggle preprocessing."""

    raw_rows: int
    dropped_missing_core: int
    dropped_invalid_age: int
    dropped_negative_lead_time: int
    dropped_duplicates: int
    retained_rows: int
    excluded_columns: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_datetime_series(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    return parsed.dt.tz_convert(None)


def clean_kaggle_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Validate, clean, and sanitize the raw Kaggle No-Show Appointments dataframe."""
    raw_rows = len(df)
    work = df.copy()

    # Drop duplicate AppointmentIDs if present
    before_dedup = len(work)
    if "AppointmentID" in work.columns:
        work = work.drop_duplicates(subset=["AppointmentID"])
    dropped_duplicates = before_dedup - len(work)

    # Parse timestamps and drop rows missing core identifiers/dates/target
    work["scheduled_dt"] = _parse_datetime_series(work["ScheduledDay"])
    work["appointment_dt"] = _parse_datetime_series(work["AppointmentDay"])
    before_missing = len(work)
    work = work.dropna(
        subset=["PatientId", "scheduled_dt", "appointment_dt", "No-show", "SMS_received"]
    )
    dropped_missing_core = before_missing - len(work)

    # Clean invalid Age entries recorded in raw CSV (e.g., Age == -1 or > 105)
    before_age = len(work)
    if "Age" in work.columns:
        work["Age"] = pd.to_numeric(work["Age"], errors="coerce")
        work = work[work["Age"].notna() & (work["Age"] >= 0) & (work["Age"] <= 105)]
    dropped_invalid_age = before_age - len(work)

    # Compute calendar lead time and remove impossible negative lead-time rows
    work["lead_time_days"] = (
        work["appointment_dt"].dt.normalize() - work["scheduled_dt"].dt.normalize()
    ).dt.days
    before_lead = len(work)
    work = work[work["lead_time_days"] >= 0]
    dropped_negative_lead_time = before_lead - len(work)

    work["target"] = (
        work["No-show"].astype(str).str.strip().str.lower() == "yes"
    ).astype(int)
    work["sms_received"] = pd.to_numeric(work["SMS_received"], errors="coerce").fillna(0).clip(0, 1).astype(int)

    # Drop sensitive demographic, socioeconomic, and medical diagnosis columns
    cols_to_drop = [c for c in EXCLUDED_SENSITIVE_COLUMNS if c in work.columns]
    work = work.drop(columns=cols_to_drop)

    report = CleaningReport(
        raw_rows=raw_rows,
        dropped_missing_core=dropped_missing_core,
        dropped_invalid_age=dropped_invalid_age,
        dropped_negative_lead_time=dropped_negative_lead_time,
        dropped_duplicates=dropped_duplicates,
        retained_rows=len(work),
        excluded_columns=cols_to_drop,
    )
    return work, report


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the deterministic feature matrix used for both training and live inference."""
    work = df.copy()

    lead_days = pd.to_numeric(work["lead_time_days"], errors="coerce").fillna(0).clip(lower=0)
    sched_dt = work["scheduled_dt"]
    appt_dt = work["appointment_dt"]
    sms = pd.to_numeric(work["sms_received"], errors="coerce").fillna(0).clip(0, 1).astype(int)
    prior_appts = pd.to_numeric(work["prior_appointments"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    prior_ns = pd.to_numeric(work["prior_no_shows"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    prior_ns = np.minimum(prior_ns, prior_appts)
    days_since_last = pd.to_numeric(
        work["days_since_last_appointment"], errors="coerce"
    ).fillna(-1.0)

    features = pd.DataFrame(index=work.index)
    features["lead_time_days"] = lead_days.astype(float)
    features["log_lead_time_days"] = np.log1p(lead_days)
    features["is_same_day_booking"] = (lead_days == 0).astype(int)
    features["is_long_lead_time"] = (lead_days >= 14).astype(int)
    features["scheduled_hour"] = sched_dt.dt.hour.astype(int)
    features["scheduled_day_of_week"] = sched_dt.dt.day_of_week.astype(int)
    features["appointment_day_of_week"] = appt_dt.dt.day_of_week.astype(int)
    features["is_monday_appointment"] = (features["appointment_day_of_week"] == 0).astype(int)
    features["is_weekend_appointment"] = (features["appointment_day_of_week"] >= 5).astype(int)
    features["sms_received"] = sms
    features["sms_x_lead_time"] = sms * lead_days
    features["prior_appointments"] = prior_appts
    features["prior_completed"] = (prior_appts - prior_ns).astype(int)
    features["prior_no_shows"] = prior_ns
    features["prior_no_show_rate"] = np.where(
        prior_appts > 0, prior_ns / np.maximum(prior_appts, 1), 0.0
    )
    features["days_since_last_appointment"] = days_since_last.astype(float)
    features["is_first_recorded_visit"] = (prior_appts == 0).astype(int)

    return features[FEATURE_COLUMNS]


def build_kaggle_training_frame(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, CleaningReport]:
    """Clean Kaggle data and compute leak-free chronological history features."""
    cleaned, report = clean_kaggle_dataset(df)

    # Sort chronologically per patient so historical counts reflect strictly past visits
    sort_cols = ["PatientId", "appointment_dt", "scheduled_dt"]
    if "AppointmentID" in cleaned.columns:
        sort_cols.append("AppointmentID")
    cleaned = cleaned.sort_values(sort_cols).reset_index(drop=True)

    grouped = cleaned.groupby("PatientId", sort=False)
    cleaned["prior_appointments"] = grouped.cumcount()
    cleaned["prior_no_shows"] = grouped["target"].cumsum() - cleaned["target"]
    cleaned["days_since_last_appointment"] = (
        grouped["appointment_dt"].diff().dt.days.fillna(-1.0)
    )

    X = engineer_features(cleaned)
    y = cleaned["target"].astype(int)
    return X, y, report


def _parse_iso_naive(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        dt = value
    else:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return dt.replace(tzinfo=None) if dt.tzinfo else dt


def prepare_single_appointment_features(
    appointment: dict[str, Any],
    history: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Convert a MediTrack appointment dictionary + history into a 1-row feature DataFrame."""
    sched_dt = _parse_iso_naive(appointment["scheduled_at"])
    appt_dt = _parse_iso_naive(appointment["appointment_at"])
    lead_days = max(0, (appt_dt.date() - sched_dt.date()).days)

    hist = history or {}
    prior_appts = int(hist.get("prior_appointments", 0))
    prior_ns = int(hist.get("prior_no_shows", 0))
    days_since_last = float(hist.get("days_since_last_appointment", -1.0))

    raw = pd.DataFrame(
        [
            {
                "scheduled_dt": pd.Timestamp(sched_dt),
                "appointment_dt": pd.Timestamp(appt_dt),
                "lead_time_days": lead_days,
                "sms_received": int(bool(appointment.get("sms_received", 0))),
                "prior_appointments": prior_appts,
                "prior_no_shows": prior_ns,
                "days_since_last_appointment": days_since_last,
            }
        ]
    )
    return engineer_features(raw)
