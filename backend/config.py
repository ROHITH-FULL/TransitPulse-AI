"""
TransitPulse AI - Backend Configuration
Handles environment variables, security keys, database URLs, and application constants.
"""

import os


class Settings:
    """Central configuration with environment variable defaults."""

    PROJECT_NAME: str = "TransitPulse AI"
    VERSION: str = "2.0.0"
    API_V1_PREFIX: str = "/api"

    # Environment & Deployment Mode
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")
    DEMO_MODE: bool = os.getenv("DEMO_MODE", "true").lower() in ("true", "1", "yes")

    # Security & JWT
    SECRET_KEY: str = os.getenv("SECRET_KEY", "transitpulse-secret-key-development-secure-token-2026")
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))  # 24 hours

    # Database
    # Supports PostgreSQL (Neon / Render) with automatic SQLite fallback
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        "sqlite:///./transitpulse.db"
    )

    # CORS - Explicit safe origins configured via environment variable or local dev defaults
    _raw_origins = os.getenv("ALLOWED_ORIGINS", "")
    ALLOWED_ORIGINS: list = (
        [o.strip() for o in _raw_origins.split(",") if o.strip()]
        if _raw_origins
        else [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "http://localhost:8501",
            "http://127.0.0.1:8501",
        ]
    )
    # Production does not trust wildcard third-party subdomains by default
    ALLOWED_ORIGIN_REGEX: str | None = os.getenv("ALLOWED_ORIGIN_REGEX", None)

    # Model & Artifacts
    ARTIFACTS_DIR: str = os.getenv("ARTIFACTS_DIR", "artifacts")
    DATA_DIR: str = os.getenv("DATA_DIR", "data")


settings = Settings()
