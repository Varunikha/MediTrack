"""Agent 1: Prescription Intelligence Agent for MediTrack."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
import time
from typing import Any, Sequence

from config import MediTrackConfig, load_config
from database import (
    DEFAULT_DB_PATH,
    fetch_medications,
    fetch_primary_patient,
    get_connection,
    insert_medical_document,
    insert_medication,
    record_agent_activity,
)
from ollama_client import OllamaClient, OllamaError
from utils.ocr_processor import LocalOCRProcessor, OCRError, OCRResult
from utils.prescription_parser import (
    ExtractedMedication,
    ParsedPrescription,
    PrescriptionParseError,
    PrescriptionParser,
)

AGENT_ID = "agent_1"
AGENT_NAME = "Prescription Intelligence"
CLINICAL_DISCLAIMER = (
    "Informational extraction and safety review only. MediTrack does not diagnose, "
    "prescribe, recommend dosages, or alter prescriptions."
)

_ALLERGY_CLASS_SYNONYMS: dict[str, tuple[str, ...]] = {
    "penicillin": (
        "penicillin",
        "amoxicillin",
        "ampicillin",
        "piperacillin",
        "oxacillin",
        "nafcillin",
        "dicloxacillin",
        "augmentin",
    ),
    "sulfa": (
        "sulfa",
        "sulfamethoxazole",
        "sulfasalazine",
        "sulfadiazine",
        "bactrim",
        "septra",
        "trimethoprim-sulfamethoxazole",
    ),
    "aspirin": ("aspirin", "acetylsalicylic"),
    "nsaid": ("ibuprofen", "naproxen", "diclofenac", "ketorolac", "meloxicam", "celecoxib"),
}

_FORMULATION_SUFFIX_RE = re.compile(
    r"\b(er|xr|sr|cr|dr|ir|hcl|sodium|potassium|tablet|tablets|capsule|capsules|mg|mcg|iu|ml)\b",
    re.IGNORECASE,
)


class PrescriptionVerificationError(Exception):
    """Raised when unverified or incomplete medication data is submitted for persistence."""


@dataclass(frozen=True)
class ReviewWarning:
    """Non-autonomous review warning flagged for clinician or patient verification."""

    warning_type: str  # "allergy" | "duplicate" | "missing_field" | "ambiguity"
    severity: str  # "high" | "medium" | "low"
    medication_name: str | None
    matched_against: str | None
    message: str


@dataclass(frozen=True)
class PrescriptionAnalysisResult:
    """Complete Agent 1 analysis output awaiting human verification before DB save."""

    patient_id: int
    patient_name: str
    raw_ocr_text: str
    ocr_source_type: str
    ocr_engine: str
    ocr_confidence: float | None
    llm_confidence: float | None
    model_used: str
    used_backup: bool
    latency_ms: int
    medications: tuple[ExtractedMedication, ...]
    document_date: str | None
    source_provider: str | None
    warnings: tuple[ReviewWarning, ...]
    global_ambiguities: tuple[str, ...]
    ocr_warnings: tuple[str, ...]
    requires_human_verification: bool = True
    clinical_disclaimer: str = CLINICAL_DISCLAIMER
    activity_log_id: int | None = None


@dataclass(frozen=True)
class VerifiedMedicationInput:
    """Human-verified medication payload approved for persistence in SQLite."""

    medication_name: str
    dosage: str
    frequency: str
    route: str
    verified: bool = False
    prescriber: str = ""
    indication: str = ""
    start_date: str | None = None
    end_date: str | None = None
    next_refill_date: str | None = None
    adherence_pct: float = 100.0
    status: str = "active"
    notes: str = ""


@dataclass(frozen=True)
class SavePrescriptionResult:
    """Result returned after saving human-verified medications to SQLite."""

    patient_id: int
    saved_medication_ids: tuple[int, ...]
    saved_document_id: int | None
    activity_log_id: int


def _normalize_med_name(name: str) -> str:
    cleaned = _FORMULATION_SUFFIX_RE.sub(" ", name.lower())
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned).strip()
    return cleaned


def _extract_allergy_terms(allergies_text: str) -> list[str]:
    if not allergies_text.strip():
        return []
    parts = re.split(r"[,;\n]+", allergies_text)
    terms: list[str] = []
    for part in parts:
        cleaned = re.sub(r"\([^)]*\)", "", part).strip().lower()
        cleaned = re.sub(r"\bdrugs?\b", "", cleaned).strip()
        if cleaned and cleaned not in {"none", "nkda", "no known drug allergies"}:
            terms.append(cleaned)
    return terms


def check_allergy_and_duplicate_warnings(
    extracted: Sequence[ExtractedMedication],
    *,
    patient_allergies: str,
    existing_medications: Sequence[dict[str, Any]],
) -> tuple[ReviewWarning, ...]:
    """Generate review warnings for potential allergy or duplicate medication matches."""
    warnings: list[ReviewWarning] = []
    allergy_terms = _extract_allergy_terms(patient_allergies)
    existing_by_norm = {
        _normalize_med_name(str(item.get("medication_name", ""))): str(
            item.get("medication_name", "")
        )
        for item in existing_medications
        if str(item.get("medication_name", "")).strip()
    }

    for med in extracted:
        med_label = med.medication_name or "<unnamed medication>"
        if med.missing_fields:
            warnings.append(
                ReviewWarning(
                    warning_type="missing_field",
                    severity="medium",
                    medication_name=med.medication_name,
                    matched_against=None,
                    message=(
                        f"Missing field(s) for '{med_label}': "
                        f"{', '.join(med.missing_fields)}. Human verification required."
                    ),
                )
            )
        for amb in med.ambiguities:
            warnings.append(
                ReviewWarning(
                    warning_type="ambiguity",
                    severity="medium",
                    medication_name=med.medication_name,
                    matched_against=None,
                    message=f"Ambiguity noted for '{med_label}': {amb}",
                )
            )

        if not med.medication_name:
            continue

        med_lower = med.medication_name.lower()
        med_norm = _normalize_med_name(med.medication_name)

        for allergy_term in allergy_terms:
            related_tokens = [allergy_term]
            for class_key, synonyms in _ALLERGY_CLASS_SYNONYMS.items():
                if class_key in allergy_term or allergy_term in synonyms:
                    related_tokens.extend(synonyms)

            if any(token in med_lower or token in med_norm for token in related_tokens):
                warnings.append(
                    ReviewWarning(
                        warning_type="allergy",
                        severity="high",
                        medication_name=med.medication_name,
                        matched_against=allergy_term,
                        message=(
                            f"Review warning: '{med.medication_name}' may conflict with recorded "
                            f"allergy '{allergy_term}'. Verify with a clinician before use."
                        ),
                    )
                )

        if med_norm and med_norm in existing_by_norm:
            existing_name = existing_by_norm[med_norm]
            warnings.append(
                ReviewWarning(
                    warning_type="duplicate",
                    severity="medium",
                    medication_name=med.medication_name,
                    matched_against=existing_name,
                    message=(
                        f"Review warning: '{med.medication_name}' matches existing medication "
                        f"'{existing_name}' in SQLite. Verify if renewal, update, or duplicate."
                    ),
                )
            )

    return tuple(warnings)


class PrescriptionIntelligenceAgent:
    """Backend workflow for Agent 1 (OCR, Qwen3:4B parsing, safety warnings, human verification)."""

    def __init__(
        self,
        *,
        db_path: Path | str = DEFAULT_DB_PATH,
        config: MediTrackConfig | None = None,
        client: OllamaClient | None = None,
        ocr_processor: LocalOCRProcessor | None = None,
        parser: PrescriptionParser | None = None,
    ) -> None:
        self.db_path = db_path
        self.config = config if config is not None else load_config()
        if client is not None:
            self.client = client
        else:
            self.client = OllamaClient.from_config(
                self.config,
                agent_name=AGENT_ID,
                use_backup=False,
                allow_backup_fallback=False,
            )
            if self.client.timeout < 180.0:
                self.client.timeout = 180.0
        self.ocr_processor = (
            ocr_processor if ocr_processor is not None else LocalOCRProcessor()
        )
        self.parser = (
            parser
            if parser is not None
            else PrescriptionParser(client=self.client, config=self.config)
        )

    def _resolve_patient(self, patient_id: int | None) -> dict[str, Any]:
        if patient_id is None:
            patient = fetch_primary_patient(db_path=self.db_path)
            if patient is None:
                raise ValueError("No patient record found in SQLite database.")
            return patient

        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM patients WHERE id = ?",
                (patient_id,),
            ).fetchone()
        if row is None:
            raise ValueError(f"Patient id={patient_id} not found in SQLite database.")
        return dict(row)

    def analyze_document(
        self,
        *,
        patient_id: int | None = None,
        file_path: Path | str | None = None,
        file_bytes: bytes | None = None,
        filename: str | None = None,
        raw_text: str | None = None,
    ) -> PrescriptionAnalysisResult:
        """Extract text locally, parse via Qwen3:4B, run safety checks, and log activity."""
        patient = self._resolve_patient(patient_id)
        resolved_patient_id = int(patient["id"])
        started = time.perf_counter()

        try:
            ocr_result = self._extract_ocr_result(
                file_path=file_path,
                file_bytes=file_bytes,
                filename=filename,
                raw_text=raw_text,
            )
            parsed: ParsedPrescription = self.parser.parse(ocr_result.raw_text)
        except (OCRError, OllamaError, PrescriptionParseError) as exc:
            latency_ms = int((time.perf_counter() - started) * 1000)
            record_agent_activity(
                patient_id=resolved_patient_id,
                agent_id=AGENT_ID,
                agent_name=AGENT_NAME,
                model_name=self.client.model,
                action="Analyze prescription document",
                summary=f"Prescription analysis failed: {exc}",
                status="error",
                latency_ms=latency_ms,
                structured_payload={"error_type": type(exc).__name__},
                db_path=self.db_path,
            )
            raise

        existing_meds = fetch_medications(resolved_patient_id, db_path=self.db_path)
        warnings = check_allergy_and_duplicate_warnings(
            parsed.medications,
            patient_allergies=str(patient.get("allergies", "")),
            existing_medications=existing_meds,
        )
        latency_ms = int((time.perf_counter() - started) * 1000)

        has_warnings = bool(warnings or parsed.global_ambiguities or ocr_result.warnings)
        log_status = "warning" if has_warnings else "completed"
        summary = (
            f"Extracted {len(parsed.medications)} medication candidate(s) with "
            f"{len(warnings)} review warning(s); awaiting human verification."
        )
        payload = {
            "ocr_source_type": ocr_result.source_type,
            "ocr_engine": ocr_result.engine,
            "ocr_confidence": ocr_result.ocr_confidence,
            "llm_confidence": parsed.llm_confidence,
            "raw_ocr_text": ocr_result.raw_text,
            "extracted_medications": [asdict(m) for m in parsed.medications],
            "warnings": [asdict(w) for w in warnings],
            "global_ambiguities": list(parsed.global_ambiguities),
            "requires_human_verification": True,
        }
        log_id = record_agent_activity(
            patient_id=resolved_patient_id,
            agent_id=AGENT_ID,
            agent_name=AGENT_NAME,
            model_name=parsed.model_used,
            action="Analyze prescription document",
            summary=summary,
            status=log_status,
            latency_ms=latency_ms,
            structured_payload=payload,
            db_path=self.db_path,
        )

        return PrescriptionAnalysisResult(
            patient_id=resolved_patient_id,
            patient_name=str(patient["full_name"]),
            raw_ocr_text=ocr_result.raw_text,
            ocr_source_type=ocr_result.source_type,
            ocr_engine=ocr_result.engine,
            ocr_confidence=ocr_result.ocr_confidence,
            llm_confidence=parsed.llm_confidence,
            model_used=parsed.model_used,
            used_backup=parsed.used_backup,
            latency_ms=latency_ms,
            medications=parsed.medications,
            document_date=parsed.document_date,
            source_provider=parsed.source_provider,
            warnings=warnings,
            global_ambiguities=parsed.global_ambiguities,
            ocr_warnings=ocr_result.warnings,
            requires_human_verification=True,
            clinical_disclaimer=CLINICAL_DISCLAIMER,
            activity_log_id=log_id,
        )

    def save_verified_medications(
        self,
        *,
        patient_id: int,
        verified_medications: Sequence[VerifiedMedicationInput],
        analysis_result: PrescriptionAnalysisResult | None = None,
        archive_document: bool = False,
        document_title: str | None = None,
        file_ref: str = "",
        verified_by: str = "human_reviewer",
    ) -> SavePrescriptionResult:
        """Persist only explicitly human-verified medications into SQLite."""
        self._resolve_patient(patient_id)
        if not verified_medications:
            raise PrescriptionVerificationError(
                "At least one verified medication must be provided before saving."
            )

        for idx, med in enumerate(verified_medications):
            if not med.verified:
                raise PrescriptionVerificationError(
                    f"Medication at index {idx} ('{med.medication_name}') is not marked verified."
                )
            missing_required = [
                field_name
                for field_name, val in (
                    ("medication_name", med.medication_name),
                    ("dosage", med.dosage),
                    ("frequency", med.frequency),
                    ("route", med.route),
                )
                if not isinstance(val, str) or not val.strip()
            ]
            if missing_required:
                raise PrescriptionVerificationError(
                    f"Verified medication at index {idx} is missing required field(s): "
                    f"{', '.join(missing_required)}."
                )

        saved_ids: list[int] = []
        for med in verified_medications:
            med_id = insert_medication(
                patient_id=patient_id,
                medication_name=med.medication_name,
                dosage=med.dosage,
                frequency=med.frequency,
                route=med.route,
                prescriber=med.prescriber,
                indication=med.indication,
                start_date=med.start_date,
                end_date=med.end_date,
                next_refill_date=med.next_refill_date,
                adherence_pct=med.adherence_pct,
                status=med.status,
                notes=med.notes,
                db_path=self.db_path,
            )
            saved_ids.append(med_id)

        saved_doc_id: int | None = None
        if archive_document and analysis_result is not None:
            med_names = ", ".join(m.medication_name.strip() for m in verified_medications)
            title = document_title or f"Verified Prescription ({med_names})"
            saved_doc_id = insert_medical_document(
                patient_id=patient_id,
                title=title,
                document_type="Prescription",
                source_provider=analysis_result.source_provider or "",
                document_date=analysis_result.document_date,
                summary=analysis_result.raw_ocr_text[:1000],
                extracted_tags=f"prescription,{','.join(m.medication_name.strip().lower() for m in verified_medications)}",
                file_ref=file_ref,
                status="verified",
                db_path=self.db_path,
            )

        model_name = (
            analysis_result.model_used if analysis_result is not None else self.client.model
        )
        log_id = record_agent_activity(
            patient_id=patient_id,
            agent_id=AGENT_ID,
            agent_name=AGENT_NAME,
            model_name=model_name,
            action="Save verified medications",
            summary=(
                f"Saved {len(saved_ids)} human-verified medication record(s) to SQLite "
                f"(verified by {verified_by})."
            ),
            status="completed",
            latency_ms=None,
            structured_payload={
                "saved_medication_ids": saved_ids,
                "saved_document_id": saved_doc_id,
                "verified_by": verified_by,
                "raw_ocr_text_preserved": analysis_result.raw_ocr_text
                if analysis_result is not None
                else None,
            },
            db_path=self.db_path,
        )

        return SavePrescriptionResult(
            patient_id=patient_id,
            saved_medication_ids=tuple(saved_ids),
            saved_document_id=saved_doc_id,
            activity_log_id=log_id,
        )

    def _extract_ocr_result(
        self,
        *,
        file_path: Path | str | None,
        file_bytes: bytes | None,
        filename: str | None,
        raw_text: str | None,
    ) -> OCRResult:
        if file_path is not None:
            return self.ocr_processor.process_file(file_path)
        if file_bytes is not None:
            if not filename:
                raise ValueError("filename must be provided when file_bytes is supplied.")
            return self.ocr_processor.process_bytes(file_bytes, filename=filename)
        if raw_text is not None:
            return self.ocr_processor.process_text(raw_text)
        raise ValueError(
            "One of file_path, (file_bytes + filename), or raw_text must be provided."
        )
