"""Environment configuration for the single-process platform runtime."""

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")


def _enabled(value: str) -> bool:
    if value.lower() in {"1", "true", "yes"}:
        return True
    if value.lower() in {"0", "false", "no", ""}:
        return False
    raise ValueError("Boolean settings must be true or false.")


def _tokens() -> dict[str, str]:
    try:
        scopes = json.loads(os.getenv("EAI_WORKSPACE_TOKENS") or "{}")
    except json.JSONDecodeError:
        raise ValueError("EAI_WORKSPACE_TOKENS must be a JSON object.") from None
    if not isinstance(scopes, dict):
        raise ValueError("EAI_WORKSPACE_TOKENS must be a JSON object.")
    default = os.getenv("EAI_API_TOKEN")
    if default:
        if "demo" in scopes:
            raise ValueError("Configure the demo token through exactly one setting.")
        scopes["demo"] = default
    return scopes


@dataclass(frozen=True)
class Settings:
    data_dir: Path = ROOT / ".eai-data"
    evaluation_dir: Path = ROOT / "evaluation"
    max_upload_bytes: int = 10 * 1024 * 1024
    chunk_size: int = 220
    chunk_overlap: int = 35
    candidate_k: int = 30
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    model_local_only: bool = False
    qdrant_url: str | None = None
    qdrant_api_key: str | None = field(default=None, repr=False)
    ollama_url: str | None = None
    ollama_model: str | None = None
    workspace_tokens: dict[str, str] = field(default_factory=dict, repr=False)
    allowed_hosts: tuple[str, ...] = ("localhost", "127.0.0.1", "[::1]")
    approval_ttl_seconds: int = 900

    def __post_init__(self) -> None:
        tokens = self.workspace_tokens
        if any(
            WORKSPACE_ID.fullmatch(workspace) is None
            or not isinstance(token, str)
            or len(token) < 24
            or not token.isascii()
            or any(character.isspace() for character in token)
            for workspace, token in tokens.items()
        ):
            raise ValueError("Workspace tokens need valid names and at least 24 ASCII characters.")
        if len(set(tokens.values())) != len(tokens):
            raise ValueError("Each workspace must have a distinct token.")
        if not tokens and any(
            host not in {"localhost", "127.0.0.1", "[::1]", "testserver"}
            for host in self.allowed_hosts
        ):
            raise ValueError("External HTTP hosts require workspace authentication.")
        if self.max_upload_bytes < 1 or self.approval_ttl_seconds < 1:
            raise ValueError("Upload size and approval lifetime must be positive.")
        if not self.allowed_hosts:
            raise ValueError("Configure at least one allowed HTTP host.")
        if bool(self.ollama_url) != bool(self.ollama_model):
            raise ValueError("Configure both the Ollama URL and its model.")

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            data_dir=Path(os.getenv("EAI_DATA_DIR", str(ROOT / ".eai-data"))),
            evaluation_dir=Path(os.getenv("EAI_EVALUATION_DIR", str(ROOT / "evaluation"))),
            max_upload_bytes=int(os.getenv("EAI_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024))),
            chunk_size=int(os.getenv("EAI_CHUNK_SIZE", "220")),
            chunk_overlap=int(os.getenv("EAI_CHUNK_OVERLAP", "35")),
            candidate_k=int(os.getenv("EAI_CANDIDATE_K", "30")),
            embedding_model=os.getenv("EAI_EMBEDDING_MODEL", cls.embedding_model),
            reranker_model=os.getenv("EAI_RERANKER_MODEL", cls.reranker_model),
            model_local_only=_enabled(os.getenv("EAI_MODEL_LOCAL_ONLY", "false")),
            qdrant_url=os.getenv("EAI_QDRANT_URL") or None,
            qdrant_api_key=os.getenv("EAI_QDRANT_API_KEY") or None,
            ollama_url=os.getenv("EAI_OLLAMA_URL") or None,
            ollama_model=os.getenv("EAI_OLLAMA_MODEL") or None,
            workspace_tokens=_tokens(),
            allowed_hosts=tuple(
                host.strip()
                for host in os.getenv("EAI_ALLOWED_HOSTS", "localhost,127.0.0.1,[::1]").split(",")
                if host.strip()
            ),
            approval_ttl_seconds=int(os.getenv("EAI_APPROVAL_TTL_SECONDS", "900")),
        )
