"""Unit tests for MediTrack configuration and reusable OllamaClient."""

from __future__ import annotations

import io
import json
import unittest
from unittest import mock
import urllib.error

from config import (
    AGENT_IDS,
    BACKUP_MODEL,
    DEFAULT_MODEL,
    MODEL_RUNTIME,
    OLLAMA_CHAT_URL,
    load_config,
)
from ollama_client import (
    OllamaClient,
    OllamaConnectionError,
    OllamaHTTPError,
    OllamaResponseError,
    OllamaTimeoutError,
    parse_structured_json,
)


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class ConfigTests(unittest.TestCase):
    def test_defaults_and_three_agents_use_qwen3_4b(self) -> None:
        cfg = load_config()
        self.assertEqual(cfg.runtime, MODEL_RUNTIME)
        self.assertEqual(cfg.runtime, "ollama")
        self.assertEqual(cfg.chat_endpoint, OLLAMA_CHAT_URL)
        self.assertEqual(cfg.chat_endpoint, "http://localhost:11434/api/chat")
        self.assertEqual(cfg.default_model, DEFAULT_MODEL)
        self.assertEqual(cfg.default_model, "qwen3:4b")
        self.assertEqual(cfg.backup_model, BACKUP_MODEL)
        self.assertEqual(cfg.backup_model, "llama3.2:3b")
        self.assertFalse(cfg.allow_backup_fallback)

        self.assertEqual(len(cfg.agents), 3)
        self.assertEqual(tuple(cfg.agents.keys()), ("agent_1", "agent_3", "agent_4"))
        for agent_id in AGENT_IDS:
            agent = cfg.get_agent(agent_id)
            self.assertEqual(agent.runtime, "ollama")
            self.assertEqual(agent.model, "qwen3:4b")
            self.assertEqual(agent.backup_model, "llama3.2:3b")
            self.assertEqual(agent.chat_endpoint, "http://localhost:11434/api/chat")

    def test_optional_backup_is_not_default(self) -> None:
        cfg = load_config()
        default_agent = cfg.get_agent("agent_1")
        backup_agent = cfg.get_agent("agent_1", use_backup=True)

        self.assertEqual(default_agent.model, "qwen3:4b")
        self.assertEqual(backup_agent.model, "llama3.2:3b")


class StructuredJsonTests(unittest.TestCase):
    def test_parse_plain_fenced_and_think_wrapped_json(self) -> None:
        self.assertEqual(parse_structured_json('{"status": "ok"}'), {"status": "ok"})
        self.assertEqual(
            parse_structured_json('```json\n{"status": "ok"}\n```'),
            {"status": "ok"},
        )
        self.assertEqual(
            parse_structured_json('<think>reasoning</think>\n{"status": "ok"}'),
            {"status": "ok"},
        )

    def test_schema_validation_passes_and_rejects_missing_required(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "status": {"type": "string"},
                "count": {"type": "integer"},
            },
            "required": ["status", "count"],
        }
        parsed = parse_structured_json('{"status": "ok", "count": 2}', schema=schema)
        self.assertEqual(parsed, {"status": "ok", "count": 2})

        with self.assertRaises(OllamaResponseError):
            parse_structured_json('{"status": "ok"}', schema=schema)

        with self.assertRaises(OllamaResponseError):
            parse_structured_json("not valid json", schema=schema)


class OllamaClientTests(unittest.TestCase):
    def test_chat_json_uses_default_qwen3_4b_and_localhost_endpoint(self) -> None:
        captured: dict[str, object] = {}

        def fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
            captured["url"] = req.full_url
            captured["timeout"] = timeout
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeHTTPResponse(
                {
                    "model": "qwen3:4b",
                    "done": True,
                    "message": {
                        "role": "assistant",
                        "content": '{"status": "ok", "service": "meditrack"}',
                    },
                }
            )

        client = OllamaClient.from_config(agent_name="agent_3")
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = client.chat_json(
                [{"role": "user", "content": "Health check"}],
                schema={
                    "type": "object",
                    "properties": {"status": {"type": "string"}},
                    "required": ["status"],
                },
            )

        self.assertEqual(captured["url"], "http://localhost:11434/api/chat")
        body = captured["body"]
        assert isinstance(body, dict)
        self.assertEqual(body["model"], "qwen3:4b")
        self.assertIs(body["stream"], False)
        self.assertIs(body["think"], False)
        self.assertEqual(result, {"status": "ok", "service": "meditrack"})

    def test_connection_failure_raises_ollama_connection_error(self) -> None:
        client = OllamaClient()
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError(ConnectionRefusedError("Connection refused")),
        ):
            with self.assertRaises(OllamaConnectionError) as ctx:
                client.chat([{"role": "user", "content": "hi"}])
        self.assertIn("http://localhost:11434/api/chat", str(ctx.exception))

    def test_timeout_raises_ollama_timeout_error(self) -> None:
        client = OllamaClient(timeout=5.0)
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError(TimeoutError("timed out")),
        ):
            with self.assertRaises(OllamaTimeoutError):
                client.chat([{"role": "user", "content": "hi"}])

    def test_http_error_extracts_ollama_error_message(self) -> None:
        client = OllamaClient()
        err_stream = io.BytesIO(b'{"error": "model \'qwen3:4b\' not found"}')
        http_err = urllib.error.HTTPError(
            url=OLLAMA_CHAT_URL,
            code=404,
            msg="Not Found",
            hdrs=None,  # type: ignore[arg-type]
            fp=err_stream,
        )
        with mock.patch("urllib.request.urlopen", side_effect=http_err):
            with self.assertRaises(OllamaHTTPError) as ctx:
                client.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(ctx.exception.status_code, 404)
        self.assertIn("not found", str(ctx.exception))

    def test_optional_backup_fallback_when_explicitly_enabled(self) -> None:
        calls: list[str] = []

        def fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
            body = json.loads(req.data.decode("utf-8"))
            calls.append(body["model"])
            if body["model"] == "qwen3:4b":
                raise urllib.error.URLError(ConnectionRefusedError("primary unavailable"))
            return _FakeHTTPResponse(
                {
                    "model": "llama3.2:3b",
                    "done": True,
                    "message": {"role": "assistant", "content": '{"status": "ok"}'},
                }
            )

        client = OllamaClient(allow_backup_fallback=True)
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            response = client.chat(
                [{"role": "user", "content": "hi"}],
                response_format="json",
            )

        self.assertEqual(calls, ["qwen3:4b", "llama3.2:3b"])
        self.assertTrue(response.used_backup)
        self.assertEqual(response.model, "llama3.2:3b")
        self.assertEqual(response.parsed_json, {"status": "ok"})


if __name__ == "__main__":
    unittest.main()
