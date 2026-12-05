"""Validated application settings loaded from environment variables."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT_DATABASE_PATH = ROOT_DIR / "research_checkpoints.sqlite3"
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    groq_model: str
    tavily_api_key: str
    max_iterations: int = 2
    max_sources: int = 8
    max_downloads: int = 2
    max_tool_calls: int = 6
    max_execution_seconds: int = 600
    max_tokens_per_call: int = 512


def get_settings(require_llm: bool = True) -> Settings:
    """Read settings and fail clearly when required credentials are absent."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv("GROQ_MODEL", "").strip()
    if require_llm and (not api_key or not model):
        missing = [
            name
            for name, value in (
                ("GROQ_API_KEY", api_key),
                ("GROQ_MODEL", model),
            )
            if not value
        ]
        raise ValueError(
            "Missing required environment setting(s): "
            + ", ".join(missing)
            + ". Copy .env.example to .env and configure them."
        )
    return Settings(
        groq_api_key=api_key,
        groq_model=model,
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        max_iterations=_positive_int("MAX_RESEARCH_ITERATIONS", 2),
        max_sources=_positive_int("MAX_RESEARCH_SOURCES", 8),
        max_downloads=_positive_int("MAX_RESEARCH_DOWNLOADS", 2),
        max_tool_calls=_positive_int("MAX_RESEARCH_TOOL_CALLS", 6),
        max_execution_seconds=_positive_int("MAX_RESEARCH_SECONDS", 600),
        max_tokens_per_call=_positive_int("MAX_GROQ_TOKENS_PER_CALL", 512),
    )


def _positive_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if parsed < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return parsed
