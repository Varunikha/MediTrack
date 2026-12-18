"""MediTrack project configuration for local Ollama AI models."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any

MODEL_RUNTIME = "ollama"
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "qwen3:4b"
BACKUP_MODEL = "llama3.2:3b"
DEFAULT_TIMEOUT_SECONDS = 60.0
AGENT_IDS: tuple[str, ...] = ("agent_1", "agent_2", "agent_3", "agent_4")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"
FAISS_INDEX_DIR = Path(
    os.getenv("MEDITRACK_VECTOR_DIR", str(VECTOR_STORE_DIR))
)
HEALTH_MEMORY_UPLOADS_DIR = BASE_DIR / "uploads" / "health_memory"

APPOINTMENT_MODEL_PATH = Path(
    os.getenv("MEDITRACK_MODEL_PATH", str(MODELS_DIR / "appointment_no_show_model.pkl"))
)
APPOINTMENT_METRICS_PATH = MODELS_DIR / "appointment_model_metrics.json"
RISK_LOW_MAX = 0.25
RISK_MEDIUM_MAX = 0.45

# Local embeddings & RAG configuration (Agent 4)
EMBEDDING_MODEL_NAME = os.getenv(
    "MEDITRACK_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
CHUNK_SIZE_CHARS = 700
CHUNK_OVERLAP_CHARS = 120
DEFAULT_TOP_K = 5
MIN_SIMILARITY_THRESHOLD = 0.25

DEFAULT_CONFIG_PATH = BASE_DIR / "meditrack_config.json"


@dataclass(frozen=True)
class AgentConfig:
    """Model runtime configuration for an individual MediTrack AI agent."""

    name: str
    runtime: str = MODEL_RUNTIME
    model: str = DEFAULT_MODEL
    backup_model: str = BACKUP_MODEL
    chat_endpoint: str = OLLAMA_CHAT_URL
    structured_output: bool = True
    temperature: float = 0.2


@dataclass(frozen=True)
class MediTrackConfig:
    """Top-level AI runtime and agent configuration for MediTrack."""

    runtime: str = MODEL_RUNTIME
    chat_endpoint: str = OLLAMA_CHAT_URL
    default_model: str = DEFAULT_MODEL
    backup_model: str = BACKUP_MODEL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    allow_backup_fallback: bool = False
    agents: dict[str, AgentConfig] = field(default_factory=dict)

    def get_agent(self, agent_name: str, *, use_backup: bool = False) -> AgentConfig:
        """Return the configuration for a named MediTrack agent.

        By default all four MediTrack agents use ``qwen3:4b``. Pass
        ``use_backup=True`` to explicitly select the optional backup model.
        """
        if agent_name not in self.agents:
            available = ", ".join(sorted(self.agents))
            raise KeyError(
                f"Unknown MediTrack agent '{agent_name}'. Available agents: {available}"
            )
        agent = self.agents[agent_name]
        if not use_backup:
            return agent
        return AgentConfig(
            name=agent.name,
            runtime=agent.runtime,
            model=agent.backup_model,
            backup_model=agent.backup_model,
            chat_endpoint=agent.chat_endpoint,
            structured_output=agent.structured_output,
            temperature=agent.temperature,
        )


def _build_default_agents(
    *,
    runtime: str,
    chat_endpoint: str,
    default_model: str,
    backup_model: str,
    raw_agents: dict[str, Any] | None = None,
) -> dict[str, AgentConfig]:
    """Build configurations for all four MediTrack AI agents."""
    raw_agents = raw_agents or {}
    agent_names = list(AGENT_IDS)
    for key in raw_agents:
        if key not in agent_names:
            agent_names.append(key)

    agents: dict[str, AgentConfig] = {}
    for name in agent_names:
        entry = raw_agents.get(name, {})
        if not isinstance(entry, dict):
            entry = {}
        agents[name] = AgentConfig(
            name=name,
            runtime=str(entry.get("runtime", runtime)),
            model=str(entry.get("model", default_model)),
            backup_model=str(entry.get("backup_model", backup_model)),
            chat_endpoint=str(entry.get("chat_endpoint", chat_endpoint)),
            structured_output=bool(entry.get("structured_output", True)),
            temperature=float(entry.get("temperature", 0.2)),
        )
    return agents


def load_config(config_path: Path | str | None = None) -> MediTrackConfig:
    """Load MediTrack AI configuration from JSON and environment overrides."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    ai_section: dict[str, Any] = {}

    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            section = data.get("ai", data)
            if isinstance(section, dict):
                ai_section = section

    runtime = os.getenv("MEDITRACK_MODEL_RUNTIME") or str(
        ai_section.get("runtime", MODEL_RUNTIME)
    )
    chat_endpoint = os.getenv("MEDITRACK_OLLAMA_CHAT_URL") or str(
        ai_section.get("chat_endpoint", OLLAMA_CHAT_URL)
    )
    default_model = os.getenv("MEDITRACK_DEFAULT_MODEL") or str(
        ai_section.get("default_model", DEFAULT_MODEL)
    )
    backup_model = os.getenv("MEDITRACK_BACKUP_MODEL") or str(
        ai_section.get("backup_model", BACKUP_MODEL)
    )

    env_timeout = os.getenv("MEDITRACK_TIMEOUT_SECONDS")
    timeout_seconds = (
        float(env_timeout)
        if env_timeout is not None
        else float(ai_section.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS))
    )
    allow_backup_fallback = bool(ai_section.get("allow_backup_fallback", False))

    raw_agents = ai_section.get("agents")
    agents = _build_default_agents(
        runtime=runtime,
        chat_endpoint=chat_endpoint,
        default_model=default_model,
        backup_model=backup_model,
        raw_agents=raw_agents if isinstance(raw_agents, dict) else None,
    )

    return MediTrackConfig(
        runtime=runtime,
        chat_endpoint=chat_endpoint,
        default_model=default_model,
        backup_model=backup_model,
        timeout_seconds=timeout_seconds,
        allow_backup_fallback=allow_backup_fallback,
        agents=agents,
    )
