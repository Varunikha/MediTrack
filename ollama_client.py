"""Reusable Ollama local chat client for MediTrack."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import re
import socket
import sys
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

from config import (
    BACKUP_MODEL,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    OLLAMA_CHAT_URL,
    AgentConfig,
    MediTrackConfig,
    load_config,
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE
)


class OllamaError(Exception):
    """Base exception for all Ollama client failures."""


class OllamaConnectionError(OllamaError):
    """Raised when the client cannot establish a connection to Ollama."""


class OllamaTimeoutError(OllamaConnectionError):
    """Raised when a request to Ollama exceeds the configured timeout."""


class OllamaHTTPError(OllamaError):
    """Raised when Ollama returns a non-success HTTP status code."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        model: str | None = None,
        response_body: str = "",
    ) -> None:
        self.status_code = status_code
        self.model = model
        self.response_body = response_body
        super().__init__(message)


class OllamaResponseError(OllamaError):
    """Raised when Ollama returns malformed or invalid structured JSON data."""

    def __init__(self, message: str, *, raw_content: str = "") -> None:
        self.raw_content = raw_content
        super().__init__(message)


@dataclass(frozen=True)
class ChatResponse:
    """Normalized response returned by ``OllamaClient.chat``."""

    model: str
    content: str
    raw_response: dict[str, Any]
    parsed_json: Any = None
    used_backup: bool = False
    done: bool = True


def _validate_endpoint(endpoint: str) -> str:
    """Validate that the configured endpoint is a valid HTTP(S) URL."""
    parsed = urllib.parse.urlparse(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"Invalid Ollama endpoint '{endpoint}'. Expected an HTTP(S) URL such as '{OLLAMA_CHAT_URL}'."
        )
    return endpoint


def _normalize_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate and copy chat messages into Ollama's expected format."""
    if not messages:
        raise ValueError("messages must contain at least one chat message.")

    normalized: list[dict[str, Any]] = []
    for index, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            raise TypeError(f"Message at index {index} must be a mapping.")
        role = msg.get("role")
        content = msg.get("content")
        if not isinstance(role, str) or not role.strip():
            raise ValueError(f"Message at index {index} is missing a non-empty 'role'.")
        if not isinstance(content, str):
            raise ValueError(f"Message at index {index} must have string 'content'.")
        item = dict(msg)
        item["role"] = role.strip()
        normalized.append(item)
    return normalized


def parse_structured_json(
    raw_content: str,
    *,
    schema: Mapping[str, Any] | None = None,
) -> Any:
    """Extract, parse, and optionally validate structured JSON from model text."""
    if not isinstance(raw_content, str) or not raw_content.strip():
        raise OllamaResponseError(
            "Model returned empty content when structured JSON was expected.",
            raw_content=raw_content if isinstance(raw_content, str) else "",
        )

    cleaned = _THINK_BLOCK_RE.sub("", raw_content).strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise OllamaResponseError(
            f"Failed to parse structured JSON from model output: {exc.msg}",
            raw_content=raw_content,
        ) from exc

    if schema is not None:
        _validate_against_schema(parsed, schema, raw_content=raw_content)

    return parsed


def _validate_against_schema(
    data: Any,
    schema: Mapping[str, Any],
    *,
    raw_content: str,
) -> None:
    """Validate basic JSON Schema expectations (type, required keys, property types)."""
    expected_type = schema.get("type")
    type_map: dict[str, tuple[type[Any], ...]] = {
        "object": (dict,),
        "array": (list,),
        "string": (str,),
        "boolean": (bool,),
        "integer": (int,),
        "number": (int, float),
    }

    if isinstance(expected_type, str) and expected_type in type_map:
        expected_python_types = type_map[expected_type]
        is_valid = isinstance(data, expected_python_types)
        if expected_type == "integer" and isinstance(data, bool):
            is_valid = False
        if expected_type == "number" and isinstance(data, bool):
            is_valid = False
        if not is_valid:
            raise OllamaResponseError(
                f"Structured JSON output expected type '{expected_type}', got '{type(data).__name__}'.",
                raw_content=raw_content,
            )

    if isinstance(data, dict):
        required = schema.get("required")
        if isinstance(required, Sequence) and not isinstance(required, (str, bytes)):
            missing = [key for key in required if key not in data]
            if missing:
                raise OllamaResponseError(
                    f"Structured JSON output missing required field(s): {', '.join(map(str, missing))}.",
                    raw_content=raw_content,
                )

        properties = schema.get("properties")
        if isinstance(properties, Mapping):
            for key, prop_schema in properties.items():
                if key in data and isinstance(prop_schema, Mapping):
                    _validate_against_schema(
                        data[key], prop_schema, raw_content=raw_content
                    )


class OllamaClient:
    """Client for interacting with local Ollama models via ``/api/chat``."""

    def __init__(
        self,
        *,
        endpoint: str = OLLAMA_CHAT_URL,
        model: str | None = None,
        backup_model: str = BACKUP_MODEL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        use_backup: bool = False,
        allow_backup_fallback: bool = False,
        default_options: Mapping[str, Any] | None = None,
    ) -> None:
        self.endpoint = _validate_endpoint(endpoint)
        self.backup_model = backup_model
        if model is not None:
            self.model = model
        elif use_backup:
            self.model = backup_model
        else:
            self.model = DEFAULT_MODEL

        if timeout <= 0:
            raise ValueError("timeout must be a positive number of seconds.")
        self.timeout = float(timeout)
        self.allow_backup_fallback = bool(allow_backup_fallback)
        self.default_options = dict(default_options) if default_options else None

    @classmethod
    def from_config(
        cls,
        config: MediTrackConfig | None = None,
        *,
        agent_name: str | None = None,
        use_backup: bool = False,
        allow_backup_fallback: bool | None = None,
    ) -> OllamaClient:
        """Construct an ``OllamaClient`` from ``MediTrackConfig`` or a named agent."""
        cfg = config if config is not None else load_config()
        fallback = (
            cfg.allow_backup_fallback
            if allow_backup_fallback is None
            else allow_backup_fallback
        )

        if agent_name is not None:
            agent: AgentConfig = cfg.get_agent(agent_name, use_backup=use_backup)
            return cls(
                endpoint=agent.chat_endpoint,
                model=agent.model,
                backup_model=agent.backup_model,
                timeout=cfg.timeout_seconds,
                allow_backup_fallback=fallback,
                default_options={"temperature": agent.temperature},
            )

        return cls(
            endpoint=cfg.chat_endpoint,
            model=cfg.backup_model if use_backup else cfg.default_model,
            backup_model=cfg.backup_model,
            timeout=cfg.timeout_seconds,
            allow_backup_fallback=fallback,
        )

    def resolve_model(
        self,
        *,
        model: str | None = None,
        use_backup: bool = False,
    ) -> str:
        """Resolve which model tag to use for a request."""
        if model is not None:
            return model
        if use_backup:
            return self.backup_model
        return self.model

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str | None = None,
        response_format: str | Mapping[str, Any] | None = None,
        options: Mapping[str, Any] | None = None,
        think: bool | None = None,
        use_backup: bool = False,
    ) -> ChatResponse:
        """Send a chat request to Ollama ``/api/chat`` and return a ``ChatResponse``."""
        normalized_messages = _normalize_messages(messages)
        target_model = self.resolve_model(model=model, use_backup=use_backup)
        merged_options = self._merge_options(options)

        try:
            return self._send_chat(
                model=target_model,
                messages=normalized_messages,
                response_format=response_format,
                options=merged_options,
                think=think,
                used_backup=(target_model == self.backup_model and target_model != DEFAULT_MODEL),
            )
        except (OllamaConnectionError, OllamaHTTPError):
            should_fallback = (
                self.allow_backup_fallback
                and not use_backup
                and model is None
                and self.backup_model
                and target_model != self.backup_model
            )
            if not should_fallback:
                raise
            return self._send_chat(
                model=self.backup_model,
                messages=normalized_messages,
                response_format=response_format,
                options=merged_options,
                think=think,
                used_backup=True,
            )

    def chat_json(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        schema: Mapping[str, Any] | None = None,
        model: str | None = None,
        options: Mapping[str, Any] | None = None,
        think: bool | None = False,
        use_backup: bool = False,
    ) -> Any:
        """Send a chat request expecting structured JSON output and return parsed JSON."""
        response_format: str | Mapping[str, Any] = (
            schema if schema is not None else "json"
        )
        response = self.chat(
            messages,
            model=model,
            response_format=response_format,
            options=options,
            think=think,
            use_backup=use_backup,
        )
        return response.parsed_json

    def test_connection(
        self,
        *,
        model: str | None = None,
        use_backup: bool = False,
    ) -> ChatResponse:
        """Verify live connectivity and structured JSON output via ``/api/chat``."""
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "status": {"type": "string"},
                "service": {"type": "string"},
            },
            "required": ["status", "service"],
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a connectivity health check. Respond only with a JSON "
                    'object containing {"status": "ok", "service": "meditrack"}.'
                ),
            },
            {
                "role": "user",
                "content": "Confirm readiness as JSON.",
            },
        ]
        return self.chat(
            messages,
            model=model,
            response_format=schema,
            options={"temperature": 0.0},
            think=False,
            use_backup=use_backup,
        )

    def _merge_options(
        self, options: Mapping[str, Any] | None
    ) -> dict[str, Any] | None:
        if not self.default_options and not options:
            return None
        merged = dict(self.default_options or {})
        if options:
            merged.update(options)
        return merged

    def _send_chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        response_format: str | Mapping[str, Any] | None,
        options: dict[str, Any] | None,
        think: bool | None,
        used_backup: bool,
    ) -> ChatResponse:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if response_format is not None:
            payload["format"] = (
                dict(response_format)
                if isinstance(response_format, Mapping)
                else response_format
            )
        if options:
            payload["options"] = options
        if think is not None:
            payload["think"] = think

        raw_response = self._post_json(payload, model=model)
        message_obj = raw_response.get("message")
        if not isinstance(message_obj, dict) or "content" not in message_obj:
            raise OllamaResponseError(
                "Ollama response did not contain a valid 'message.content' field.",
                raw_content=json.dumps(raw_response),
            )

        content = str(message_obj.get("content") or "")
        parsed_json = None
        if response_format is not None:
            schema = response_format if isinstance(response_format, Mapping) else None
            parsed_json = parse_structured_json(content, schema=schema)

        return ChatResponse(
            model=str(raw_response.get("model") or model),
            content=content,
            raw_response=raw_response,
            parsed_json=parsed_json,
            used_backup=used_backup,
            done=bool(raw_response.get("done", True)),
        )

    def _post_json(self, payload: dict[str, Any], *, model: str) -> dict[str, Any]:
        encoded = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=encoded,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body_bytes = response.read()
        except urllib.error.HTTPError as exc:
            body_text = _safe_read_error_body(exc)
            detail = _extract_ollama_error_message(body_text) or exc.reason
            raise OllamaHTTPError(
                exc.code,
                f"Ollama HTTP {exc.code} error for model '{model}' at {self.endpoint}: {detail}",
                model=model,
                response_body=body_text,
            ) from exc
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, (TimeoutError, socket.timeout)):
                raise OllamaTimeoutError(
                    f"Request to Ollama at {self.endpoint} timed out after {self.timeout:.1f}s."
                ) from exc
            raise OllamaConnectionError(
                f"Could not connect to Ollama at {self.endpoint} (model '{model}'): {reason}. "
                "Ensure Ollama is running locally (e.g., `ollama serve`)."
            ) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise OllamaTimeoutError(
                f"Request to Ollama at {self.endpoint} timed out after {self.timeout:.1f}s."
            ) from exc
        except OSError as exc:
            raise OllamaConnectionError(
                f"Network error connecting to Ollama at {self.endpoint}: {exc}"
            ) from exc

        try:
            decoded = body_bytes.decode("utf-8")
            parsed = json.loads(decoded)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OllamaResponseError(
                f"Invalid JSON payload received from Ollama at {self.endpoint}: {exc}"
            ) from exc

        if not isinstance(parsed, dict):
            raise OllamaResponseError(
                f"Expected JSON object from Ollama, got {type(parsed).__name__}."
            )
        if "error" in parsed:
            raise OllamaResponseError(f"Ollama returned error: {parsed['error']}")
        return parsed


def _safe_read_error_body(exc: urllib.error.HTTPError) -> str:
    try:
        return exc.read().decode("utf-8", errors="replace")
    except Exception:
        return ""


def _extract_ollama_error_message(body_text: str) -> str:
    if not body_text:
        return ""
    try:
        data = json.loads(body_text)
        if isinstance(data, dict) and data.get("error"):
            return str(data["error"])
    except json.JSONDecodeError:
        pass
    return body_text.strip()


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify MediTrack local Ollama connection and structured JSON output."
    )
    parser.add_argument(
        "--agent",
        default=None,
        help="Optional MediTrack agent name from config (e.g. agent_1).",
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="Use optional backup model (llama3.2:3b) instead of default (qwen3:4b).",
    )
    args = parser.parse_args(argv)

    client = OllamaClient.from_config(agent_name=args.agent, use_backup=args.backup)
    try:
        response = client.test_connection()
    except OllamaError as exc:
        print(f"Connection check failed: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "endpoint": client.endpoint,
                "requested_model": client.model,
                "responded_model": response.model,
                "used_backup": response.used_backup,
                "parsed_json": response.parsed_json,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
