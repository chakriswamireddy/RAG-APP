from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from google import genai
from google.genai import types


DEFAULT_DB_DIR = Path(".rag/lancedb")
DEFAULT_TOP_K = 8
MAX_TOP_K = 12
MAX_QUESTION_LENGTH = 2_000


@dataclass(frozen=True)
class Settings:
    db_dir: Path
    gemini_api_key: str = field(repr=False)
    embedding_model: str = "gemini-embedding-2"
    embedding_dimensions: int = 1_536
    generation_model: str = "gemini-3.5-flash-lite"

    @classmethod
    def from_env(cls) -> Settings:
        raw_db_dir = os.environ.get("RAG_DB_DIR", str(DEFAULT_DB_DIR)).strip()
        if not raw_db_dir:
            raise ValueError("RAG_DB_DIR must name a directory.")
        db_dir = Path(raw_db_dir).expanduser().resolve()
        if db_dir.exists() and not db_dir.is_dir():
            raise ValueError(f"RAG_DB_DIR must be a directory: {db_dir}")
        return cls(db_dir=db_dir, gemini_api_key=os.environ.get("GEMINI_API_KEY", "").strip())

    def create_gemini_client(self) -> genai.Client:
        if not self.gemini_api_key:
            raise ValueError("Set GEMINI_API_KEY before using Gemini.")
        return genai.Client(
            enterprise=False,
            api_key=self.gemini_api_key,
            http_options=types.HttpOptions(
                timeout=20_000,
                retry_options=types.HttpRetryOptions(attempts=3),
            ),
        )


def validate_top_k(value: int) -> int:
    if not 1 <= value <= MAX_TOP_K:
        raise ValueError(f"--top-k must be between 1 and {MAX_TOP_K}.")
    return value


def validate_question(value: str) -> str:
    question = value.strip()
    if not question or len(question) > MAX_QUESTION_LENGTH:
        raise ValueError(f"Question must contain 1 to {MAX_QUESTION_LENGTH:,} characters.")
    return question
