"""Settings: service URLs come from the environment, tuning values from config.yaml."""

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    qdrant_url: str
    embed_url: str
    chat_url: str
    chat_model: str
    allowed_hosts: frozenset[str]
    embed_model: str
    embed_dim: int
    embed_batch: int
    max_chunk_chars: int
    overlap_chars: int
    max_upload_bytes: int

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"

    @property
    def files_dir(self) -> Path:
        return self.data_dir / "files"


def _allowed_hosts() -> frozenset[str]:
    """Host names the UI answers to: this machine, BIND_IP and ALLOWED_HOSTS.

    An empty set means any host, only with an explicit ALLOWED_HOSTS=*.
    """
    bind = os.environ.get("BIND_IP", "").strip().lower()
    extra = {h.strip().lower() for h in os.environ.get("ALLOWED_HOSTS", "").split(",") if h.strip()}
    if "*" in extra:
        return frozenset()
    return frozenset({"localhost", "127.0.0.1", "::1", bind, *extra} - {"", "0.0.0.0", "::"})


def load_settings() -> Settings:
    cfg_path = Path(os.environ.get("CONFIG_FILE", ROOT / "config.yaml"))
    cfg = yaml.safe_load(cfg_path.read_text()) or {}
    chunking = cfg.get("chunking", {})
    embedding = cfg.get("embedding", {})
    upload = cfg.get("upload", {})
    cpt = int(chunking.get("chars_per_token", 4))
    max_chars = int(chunking.get("max_tokens", 500)) * cpt
    overlap = int(chunking.get("overlap_tokens", 50)) * cpt
    if not 0 <= overlap < max_chars // 2:
        raise ValueError("chunking.overlap_tokens must be less than half of max_tokens")
    return Settings(
        data_dir=Path(os.environ.get("DATA_DIR", ROOT / "data")),
        qdrant_url=os.environ.get("QDRANT_URL", "http://localhost:6333"),
        embed_url=os.environ.get("EMBED_URL", "http://localhost:11434"),
        chat_url=os.environ.get("CHAT_OLLAMA_URL", "http://localhost:11434"),
        chat_model=os.environ.get("CHAT_MODEL", "").strip(),
        allowed_hosts=_allowed_hosts(),
        # No default model: each user picks one (.env). Missing values are shown on the library page.
        embed_model=os.environ.get("EMBED_MODEL", "").strip(),
        embed_dim=int(os.environ.get("EMBED_DIM", "").strip() or 0),
        embed_batch=int(embedding.get("batch_size", 16)),
        max_chunk_chars=max_chars,
        overlap_chars=overlap,
        max_upload_bytes=int(upload.get("max_mb", 50)) * 1024 * 1024,
    )
