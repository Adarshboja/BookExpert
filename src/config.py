from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DB_DIR = ROOT_DIR / "db"
LOG_DIR = ROOT_DIR / "logs"


@dataclass(frozen=True)
class AppConfig:
    app_name: str = "BookExpert"
    collection_name: str = "document_knowledge_base"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5
    relevance_threshold: float = 0.82
    data_dir: Path = DATA_DIR
    db_dir: Path = DB_DIR
    embedding_model: str = "models/gemini-embedding-001"
    generation_model: str = "gemini-2.5-flash"
    gemini_api_key: str = ""

    @classmethod
    def load(cls) -> "AppConfig":
        load_dotenv(ROOT_DIR / ".env")
        secrets = _load_streamlit_secrets()
        return cls(
            embedding_model=_setting("GEMINI_EMBEDDING_MODEL", cls.embedding_model, secrets),
            generation_model=_setting("GEMINI_GENERATION_MODEL", cls.generation_model, secrets),
            gemini_api_key=_setting("GEMINI_API_KEY", "", secrets),
        )

    @property
    def has_api_key(self) -> bool:
        return bool(self.gemini_api_key.strip())


def ensure_directories() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DB_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def configure_logging() -> None:
    ensure_directories()
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    try:
        handlers.insert(0, logging.FileHandler(LOG_DIR / "bookexpert.log", encoding="utf-8"))
    except OSError:
        pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
    )


def _load_streamlit_secrets() -> dict[str, Any]:
    try:
        import streamlit as st

        return dict(st.secrets)
    except Exception:
        return {}


def _setting(name: str, default: str, secrets: dict[str, Any]) -> str:
    value = os.getenv(name) or secrets.get(name) or default
    return str(value).strip()
