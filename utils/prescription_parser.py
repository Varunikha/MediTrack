"""Structured prescription extraction using the existing Qwen3:4B OllamaClient."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Mapping, Sequence

from config import MediTrackConfig
from ollama_client import OllamaClient, parse_structured_json

CORE_VERIFICATION_FIELDS: tuple[str, ...] = (
    "medication_name",
    "dosage",
    "frequency",
    "route",
    "prescriber",
    "start_date",
)

PRESCRIPTION_EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "medications": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "medication_name": {"type": ["string", "null"]},
                    "dosage": {"type": ["string", "null"]},
                    "frequency": {"type": ["string", "null"]},
                    "route": {"type": ["string", "null"]},
                    "prescriber": {"type": ["string", "null"]},
                    "indication": {"type": ["string", "null"]},
                    "start_date": {"type": ["string", "null"]},
                    "end_date": {"type": ["string", "null"]},
                    "next_refill_date": {"type": ["string", "null"]},
                    "notes": {"type": ["string", "null"]},
                    "ambiguities": {"type": "array", "items": {"type": "string"}},
                    "confidence": {"type": ["number", "null"]},
                },
                "required": [
                    "medication_name",
                    "dosage",
                    "frequency",
                    "route",
                    "prescriber",
                    "indication",
                    "start_date",
                    "end_date",
                    "next_refill_date",
                    "notes",
                    "ambiguities",
                    "confidence",
                ],
            },
        },
        "document_date": {"type": ["string", "null"]},
        "source_provider": {"type": ["string", "null"]},
        "global_ambiguities": {"type": "array", "items": {"type": "string"}},
        "llm_confidence": {"type": ["number", "null"]},
    },
    "required": [
        "medications",
        "document_date",
        "source_provider",
        "global_ambiguities",
        "llm_confidence",
    ],
}

_EXTRACTION_SYSTEM_PROMPT = (
    "You are MediTrack's Prescription Extraction Assistant. "
    "Extract ONLY facts explicitly written in the provided prescription text. "
    "STRICT SAFETY RULES: "
    "1. Never invent, guess, or fill in missing medication names, dosages, frequencies, routes, dates, or prescribers. "
    "2. If a field is missing, illegible, or uncertain, set that field to null and explain the uncertainty in 'ambiguities'. "
    "3. Never diagnose conditions, prescribe medications, recommend dosage changes, or give medical advice. "
    "4. Output strictly valid JSON with keys: medications (list of objects with keys medication_name, dosage, "
    "frequency, route, prescriber, indication, start_date, end_date, next_refill_date, notes, ambiguities, confidence), "
    "document_date, source_provider, global_ambiguities, llm_confidence."
)


class PrescriptionParseError(Exception):
    """Raised when prescription text is invalid or structured parsing fails."""


@dataclass(frozen=True)
class ExtractedMedication:
    """Single extracted medication entry with explicit missing-field and ambiguity flags."""

    medication_name: str | None
    dosage: str | None
    frequency: str | None
    route: str | None
    prescriber: str | None
    indication: str | None
    start_date: str | None
    end_date: str | None
    next_refill_date: str | None
    notes: str | None
    missing_fields: tuple[str, ...] = field(default_factory=tuple)
    ambiguities: tuple[str, ...] = field(default_factory=tuple)
    llm_confidence: float | None = None
    requires_verification: bool = True


@dataclass(frozen=True)
class ParsedPrescription:
    """Structured prescription payload extracted by Qwen3:4B."""

    medications: tuple[ExtractedMedication, ...]
    document_date: str | None
    source_provider: str | None
    global_ambiguities: tuple[str, ...]
    llm_confidence: float | None
    raw_llm_json: dict[str, Any]
    model_used: str
    used_backup: bool = False


def _clean_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"null", "none", "n/a", "unknown"}:
        return None
    return text


def _clean_confidence(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if numeric > 1.0 and numeric <= 100.0:
        numeric = numeric / 100.0
    return round(max(0.0, min(1.0, numeric)), 4)


def _clean_string_list(value: Any) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return ()
    items = [str(item).strip() for item in value if str(item).strip()]
    return tuple(items)


def normalize_extracted_medication(raw: Mapping[str, Any]) -> ExtractedMedication:
    """Normalize a single medication dict and flag all missing or ambiguous fields."""
    fields = {
        "medication_name": _clean_optional_str(raw.get("medication_name")),
        "dosage": _clean_optional_str(raw.get("dosage")),
        "frequency": _clean_optional_str(raw.get("frequency")),
        "route": _clean_optional_str(raw.get("route")),
        "prescriber": _clean_optional_str(raw.get("prescriber")),
        "indication": _clean_optional_str(raw.get("indication")),
        "start_date": _clean_optional_str(raw.get("start_date")),
        "end_date": _clean_optional_str(raw.get("end_date")),
        "next_refill_date": _clean_optional_str(raw.get("next_refill_date")),
        "notes": _clean_optional_str(raw.get("notes")),
    }
    missing = tuple(
        field_name for field_name in CORE_VERIFICATION_FIELDS if fields[field_name] is None
    )
    ambiguities = _clean_string_list(raw.get("ambiguities"))
    confidence = _clean_confidence(raw.get("confidence"))

    return ExtractedMedication(
        medication_name=fields["medication_name"],
        dosage=fields["dosage"],
        frequency=fields["frequency"],
        route=fields["route"],
        prescriber=fields["prescriber"],
        indication=fields["indication"],
        start_date=fields["start_date"],
        end_date=fields["end_date"],
        next_refill_date=fields["next_refill_date"],
        notes=fields["notes"],
        missing_fields=missing,
        ambiguities=ambiguities,
        llm_confidence=confidence,
        requires_verification=True,
    )


class PrescriptionParser:
    """Parses raw prescription text into structured fields via ``OllamaClient``."""

    def __init__(
        self,
        *,
        client: OllamaClient | None = None,
        config: MediTrackConfig | None = None,
    ) -> None:
        if client is not None:
            self.client = client
        else:
            self.client = OllamaClient.from_config(
                config,
                agent_name="agent_1",
                use_backup=False,
                allow_backup_fallback=False,
            )
            # Multi-field prescription extraction on CPU can exceed 60s.
            if self.client.timeout < 180.0:
                self.client.timeout = 180.0

    def parse(self, raw_text: str) -> ParsedPrescription:
        """Extract structured medications and ambiguity flags from raw prescription text."""
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise PrescriptionParseError("Prescription text must be non-empty.")

        messages = [
            {"role": "system", "content": _EXTRACTION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Extract all prescription medication entries from the text below. "
                    "Use null for any missing field and list ambiguities explicitly.\n\n"
                    f"PRESCRIPTION TEXT:\n{raw_text}"
                ),
            },
        ]

        # Use Ollama JSON mode + Python schema validation to avoid slow GBNF grammar stalls on CPU.
        response = self.client.chat(
            messages,
            response_format="json",
            options={"temperature": 0.1, "num_predict": 800},
            think=False,
            use_backup=False,
        )
        raw_parsed = response.parsed_json
        if not isinstance(raw_parsed, dict):
            raw_parsed = parse_structured_json(response.content)

        if not isinstance(raw_parsed, dict):
            raise PrescriptionParseError(
                f"Expected JSON object from prescription parser, got {type(raw_parsed).__name__}."
            )

        raw_parsed.setdefault("document_date", None)
        raw_parsed.setdefault("source_provider", None)
        raw_parsed.setdefault("global_ambiguities", [])
        raw_parsed.setdefault("llm_confidence", None)
        if not isinstance(raw_parsed.get("medications"), list):
            raise PrescriptionParseError("Structured response 'medications' must be a list.")

        for item in raw_parsed["medications"]:
            if isinstance(item, dict):
                for key in (
                    "medication_name",
                    "dosage",
                    "frequency",
                    "route",
                    "prescriber",
                    "indication",
                    "start_date",
                    "end_date",
                    "next_refill_date",
                    "notes",
                    "confidence",
                ):
                    item.setdefault(key, None)
                item.setdefault("ambiguities", [])

        parsed = parse_structured_json(
            json.dumps(raw_parsed),
            schema=PRESCRIPTION_EXTRACTION_SCHEMA,
        )

        raw_meds = parsed.get("medications")
        if not isinstance(raw_meds, list):
            raise PrescriptionParseError("Structured response 'medications' must be a list.")

        medications = tuple(
            normalize_extracted_medication(item)
            for item in raw_meds
            if isinstance(item, Mapping)
        )
        global_ambiguities = list(_clean_string_list(parsed.get("global_ambiguities")))
        if not medications:
            global_ambiguities.append(
                "No medication entries could be extracted; manual review required."
            )

        return ParsedPrescription(
            medications=medications,
            document_date=_clean_optional_str(parsed.get("document_date")),
            source_provider=_clean_optional_str(parsed.get("source_provider")),
            global_ambiguities=tuple(global_ambiguities),
            llm_confidence=_clean_confidence(parsed.get("llm_confidence")),
            raw_llm_json=parsed,
            model_used=response.model,
            used_backup=response.used_backup,
        )
