"""
TransitPulse AI - Backend Configuration
Handles environment variables, security keys, database URLs, and application constants.
"""

import os


INSECURE_SECRET_PATTERNS = {
    "transitpulse-secret-key-development-secure-token-2026",
    "production-jwt-secret-key-transitpulse-2026",
    "generate-a-strong-random-hex-string-for-production-usage-2026",
    "replace-with-a-secure-random-hex-string-minimum-32-chars",
    "secret",
    "secretkey",
    "jwt_secret",
    "changeme",
    "password",
    "admin",
    "default",
}


def validate_security_configuration(environment: str, secret_key: str) -> None:
    """
    Validates JWT secret key safety against environment mode.
    Rejects missing, short (<32 chars), or placeholder keys when running in production mode.
    """
    env_clean = (environment or "development").strip().lower()
    if env_clean in ("production", "prod", "staging"):
        if not secret_key or not secret_key.strip():
            raise ValueError(
                "CRITICAL SECURITY CONFIGURATION ERROR: SECRET_KEY must be set in production mode."
            )
        clean_key = secret_key.strip().lower()
        if len(secret_key) < 32:
            raise ValueError(
                f"CRITICAL SECURITY CONFIGURATION ERROR: SECRET_KEY in production mode must be at least 32 characters "
                f"long (current length: {len(secret_key)}). Generate a secure key via "
                f"'python -c \"import secrets; print(secrets.token_hex(32))\"'."
            )
        if clean_key in INSECURE_SECRET_PATTERNS or any(
            p in clean_key for p in ["placeholder", "replace-with", "generate-a-strong", "changeme", "default-key"]
        ):
            raise ValueError(
                "CRITICAL SECURITY CONFIGURATION ERROR: Insecure or default placeholder SECRET_KEY detected in production mode. "
                "You must configure a strong, random, unique secret key (e.g. via 'python -c \"import secrets; print(secrets.token_hex(32))\"')."
            )


class Settings:
    """Central configuration with environment variable defaults."""

    PROJECT_NAME: str = "TransitPulse AI"
    VERSION: str = "2.1.0"
    API_V1_PREFIX: str = "/api"

    # Environment & Deployment Mode
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")
    DEMO_MODE: bool = os.getenv("DEMO_MODE", "true").lower() in ("true", "1", "yes")

    # Security & JWT
    SECRET_KEY: str = os.getenv("SECRET_KEY", "transitpulse-secret-key-development-secure-token-2026")
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))  # 24 hours

    def __init__(self):
        # Validate security configuration immediately upon initialization
        validate_security_configuration(self.ENVIRONMENT, self.SECRET_KEY)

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
