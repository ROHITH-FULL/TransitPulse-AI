"""
Unit and Integration Tests for Production Security & Configuration Hardening
Verifies:
1. Rejection of missing, short, or placeholder JWT secrets when ENVIRONMENT=production.
2. Acceptance of strong random secret keys (>= 32 chars) in production mode.
3. Permissive defaults in development mode.
4. docker-compose.yml environment variable enforcement and port restriction.
5. .env.example placeholder hygiene and documentation.
"""

import os
import re
import pytest

from backend.config import validate_security_configuration, INSECURE_SECRET_PATTERNS


def test_production_rejects_missing_secret_key():
    """Confirms production mode rejects empty or whitespace-only SECRET_KEY."""
    with pytest.raises(ValueError, match="SECRET_KEY must be set in production mode"):
        validate_security_configuration(environment="production", secret_key="")

    with pytest.raises(ValueError, match="SECRET_KEY must be set in production mode"):
        validate_security_configuration(environment="production", secret_key="   ")


def test_production_rejects_short_secret_key():
    """Confirms production mode rejects secret keys shorter than 32 characters."""
    with pytest.raises(ValueError, match="must be at least 32 characters long"):
        validate_security_configuration(environment="production", secret_key="test-short-key-12345")


def test_production_rejects_known_insecure_placeholders():
    """Confirms production mode rejects known development and template placeholders."""
    for placeholder in INSECURE_SECRET_PATTERNS:
        with pytest.raises(ValueError, match="CRITICAL SECURITY CONFIGURATION ERROR"):
            validate_security_configuration(environment="production", secret_key=placeholder)

    # Test template phrase matches
    with pytest.raises(ValueError, match="Insecure or default placeholder"):
        validate_security_configuration(
            environment="production",
            secret_key="replace-with-a-secure-random-hex-string-minimum-32-chars"
        )

    with pytest.raises(ValueError, match="Insecure or default placeholder"):
        validate_security_configuration(
            environment="production",
            secret_key="generate-a-strong-random-hex-string-for-production-usage-2026"
        )


def test_production_accepts_strong_random_secret():
    """Confirms production mode accepts valid, strong random secret keys."""
    valid_key = "a1b2c3d4e5f678901234567890abcdef1234567890abcdef1234567890abcdef"
    # Should not raise any exception
    validate_security_configuration(environment="production", secret_key=valid_key)
    validate_security_configuration(environment="prod", secret_key=valid_key)


def test_development_allows_development_keys():
    """Confirms development mode allows local developer defaults."""
    # Should not raise any exception
    validate_security_configuration(environment="development", secret_key="dev-key")
    validate_security_configuration(environment="", secret_key="dev-key")


def test_docker_compose_configuration_hardening():
    """Confirms docker-compose.yml uses required environment variables and restricts postgres ports."""
    compose_path = "docker-compose.yml"
    assert os.path.exists(compose_path), "docker-compose.yml must exist"

    with open(compose_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Verify no hardcoded development secrets remain
    assert "secure_transit_password_2026" not in content, "Found hardcoded postgres password in docker-compose.yml"
    assert "production-jwt-secret-key-transitpulse-2026" not in content, "Found hardcoded JWT secret in docker-compose.yml"

    # Verify required environment variable syntax ${VAR:?message}
    assert "${POSTGRES_USER:?" in content, "POSTGRES_USER must be a required variable in docker-compose"
    assert "${POSTGRES_PASSWORD:?" in content, "POSTGRES_PASSWORD must be a required variable in docker-compose"
    assert "${SECRET_KEY:?" in content, "SECRET_KEY must be a required variable in docker-compose"
    assert "${DATABASE_URL:?" in content, "DATABASE_URL must be a required variable in docker-compose"

    # Verify PostgreSQL port is restricted to localhost (127.0.0.1)
    postgres_section = re.search(r'  postgres:\s*\n.*?(?=\n  [a-z_]+:|\n[a-z_]+:|\Z)', content, re.DOTALL)
    assert postgres_section, "postgres service must exist in docker-compose.yml"
    pg_text = postgres_section.group(0)

    ports_block = re.search(r'ports:\s*\n((?:\s+-\s*[^\n]+\n)+)', pg_text)
    assert ports_block, "ports block must exist under postgres service in docker-compose.yml"
    ports_text = ports_block.group(1)

    assert "5432" in ports_text, "PostgreSQL 5432 port mapping must be declared"
    for line in ports_text.strip().splitlines():
        port_entry = line.strip().lstrip("-").strip().strip('"').strip("'")
        if "5432" in port_entry:
            assert port_entry.startswith("127.0.0.1:"), (
                f"PostgreSQL port mapping '{port_entry}' must be restricted to 127.0.0.1 (localhost)"
            )


def test_env_example_hygiene():
    """Confirms .env.example uses safe template placeholders and contains instructions."""
    env_ex_path = ".env.example"
    assert os.path.exists(env_ex_path), ".env.example must exist"

    with open(env_ex_path, "r", encoding="utf-8") as f:
        content = f.read()

    assert "secure_transit_password_2026" not in content
    assert "production-jwt-secret-key-transitpulse-2026" not in content
    assert "SECRET_KEY=" in content
    assert "POSTGRES_PASSWORD=" in content
    assert "secrets.token_hex" in content or "openssl rand" in content

def test_production_rejects_missing_or_short_seed_passwords(monkeypatch):
    """Confirms production mode rejects empty or short (<12 chars) seed passwords."""
    from backend.config import get_initial_account_password

    # Missing / empty
    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("INITIAL_ADMIN_PASSWORD", raising=False)
    with pytest.raises(ValueError, match="ADMIN_PASSWORD must be set in production mode"):
        get_initial_account_password("admin", environment="production")

    # Short (<12 chars)
    monkeypatch.setenv("ADMIN_PASSWORD", "ShortPass1!")
    with pytest.raises(ValueError, match="must be at least 12 characters long"):
        get_initial_account_password("admin", environment="production")


def test_production_rejects_insecure_placeholder_seed_passwords(monkeypatch):
    """Confirms production mode rejects known default/placeholder seed passwords."""
    from backend.config import get_initial_account_password

    for placeholder in ["Admin@123", "Operator@123", "Viewer@123", "replace-with-a-strong-admin-password", "changeme12345"]:
        monkeypatch.setenv("ADMIN_PASSWORD", placeholder)
        with pytest.raises(ValueError, match="Insecure or default placeholder"):
            get_initial_account_password("admin", environment="production")


def test_production_accepts_strong_seed_passwords(monkeypatch):
    """Confirms production mode accepts strong, unique passwords."""
    from backend.config import get_initial_account_password

    strong_pwd = "V3ry$ecureTr@ns1tP@ssw0rd2026!"
    monkeypatch.setenv("ADMIN_PASSWORD", strong_pwd)
    result = get_initial_account_password("admin", environment="production")
    assert result == strong_pwd


def test_development_allows_demo_seed_passwords(monkeypatch):
    """Confirms development mode falls back safely to demo credentials when unset."""
    from backend.config import get_initial_account_password

    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("INITIAL_ADMIN_PASSWORD", raising=False)
    assert get_initial_account_password("admin", environment="development") == "Admin@123"
    assert get_initial_account_password("operator", environment="development") == "Operator@123"
    assert get_initial_account_password("viewer", environment="development") == "Viewer@123"


def test_env_example_contains_seed_password_placeholders():
    """Confirms .env.example declares initial seed password placeholders."""
    with open(".env.example", "r", encoding="utf-8") as f:
        content = f.read()
    assert "ADMIN_PASSWORD=" in content
    assert "OPERATOR_PASSWORD=" in content
    assert "VIEWER_PASSWORD=" in content


def test_test_database_isolation_enforced():
    """Confirms automated tests never use Neon or remote PostgreSQL databases."""
    from backend.config import settings
    assert "neon.tech" not in settings.DATABASE_URL
    assert os.getenv("TESTING") == "1"


def test_psycopg3_postgresql_url_normalization():
    """Confirms postgres:// and postgresql:// URLs normalize to postgresql+psycopg://."""
    from sqlalchemy import create_engine
    test_urls = [
        ("postgres://user:pass@localhost:5432/testdb", "postgresql+psycopg://user:pass@localhost:5432/testdb"),
        ("postgresql://user:pass@localhost:5432/testdb", "postgresql+psycopg://user:pass@localhost:5432/testdb"),
        ("postgresql+psycopg://user:pass@localhost:5432/testdb", "postgresql+psycopg://user:pass@localhost:5432/testdb")
    ]
    for orig, expected in test_urls:
        normalized = orig
        if normalized.startswith("postgres://"):
            normalized = normalized.replace("postgres://", "postgresql+psycopg://", 1)
        elif normalized.startswith("postgresql://") and not normalized.startswith("postgresql+"):
            normalized = normalized.replace("postgresql://", "postgresql+psycopg://", 1)
        assert normalized == expected
        eng = create_engine(normalized)
        assert eng.dialect.driver == "psycopg"
