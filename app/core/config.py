"""Application configuration loaded from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent.parent


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("EVALGUARD_APP_NAME", "EvalGuard")
    app_version: str = "1.0.0"
    environment: str = os.getenv("EVALGUARD_ENV", "development")
    database_path: str = os.getenv(
        "EVALGUARD_DB_PATH", str(BASE_DIR / "data" / "evalguard.db")
    )
    api_key: str = os.getenv("EVALGUARD_API_KEY", "")
    rate_limit_per_minute: int = int(os.getenv("EVALGUARD_RATE_LIMIT_RPM", "120"))
    max_text_length: int = int(os.getenv("EVALGUARD_MAX_TEXT_LENGTH", "15000"))
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    cors_origins: str = os.getenv("EVALGUARD_CORS_ORIGINS", "*")


def get_settings() -> Settings:
    """Return current settings instance (re-reads env for testability)."""
    return Settings(
        app_name=os.getenv("EVALGUARD_APP_NAME", "EvalGuard"),
        environment=os.getenv("EVALGUARD_ENV", "development"),
        database_path=os.getenv(
            "EVALGUARD_DB_PATH", str(BASE_DIR / "data" / "evalguard.db")
        ),
        api_key=os.getenv("EVALGUARD_API_KEY", ""),
        rate_limit_per_minute=int(os.getenv("EVALGUARD_RATE_LIMIT_RPM", "120")),
        max_text_length=int(os.getenv("EVALGUARD_MAX_TEXT_LENGTH", "15000")),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
        cors_origins=os.getenv("EVALGUARD_CORS_ORIGINS", "*"),
    )
