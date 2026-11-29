"""
TransitPulse AI - Global Test Configuration & Test Database Isolation
Guarantees automated test suites ALWAYS use an isolated test database and NEVER
connect to or mutate production/cloud databases (e.g., Neon serverless PostgreSQL).
"""

import os
import pytest

# Enforce testing environment flags before backend modules are imported
os.environ["TESTING"] = "1"
os.environ["ENVIRONMENT"] = "development"
os.environ["DEMO_MODE"] = "true"

# Safeguard DATABASE_URL: If user has a production Neon or remote PostgreSQL URL configured,
# redirect test runs strictly to an isolated local SQLite database
_current_db_url = os.getenv("DATABASE_URL", "")
if "neon.tech" in _current_db_url or ("postgresql" in _current_db_url and "localhost" not in _current_db_url and "127.0.0.1" not in _current_db_url):
    os.environ["DATABASE_URL"] = "sqlite:///./test_isolated.db"
elif not _current_db_url:
    os.environ["DATABASE_URL"] = "sqlite:///./test_isolated.db"


@pytest.fixture(scope="session", autouse=True)
def enforce_test_database_isolation():
    """
    Session-wide invariant check and schema initializer:
    1. Asserts that tests NEVER execute against a live Neon or remote production PostgreSQL database.
    2. Initializes schema and seed fixtures inside the isolated test database.
    """
    from backend.config import settings
    assert "neon.tech" not in settings.DATABASE_URL, (
        "CRITICAL TEST ISOLATION FAILURE: Automated tests are configured with a Neon database URL! "
        "Tests must NEVER execute against production databases."
    )

    from backend.database import Base, engine
    from scripts.seed_db import init_db

    # Initialize schema and seed baseline metadata for test suite
    Base.metadata.create_all(bind=engine)
    init_db()

    yield

    # Cleanup temporary test database file after test session
    test_db_file = "test_isolated.db"
    if os.path.exists(test_db_file):
        try:
            os.remove(test_db_file)
        except Exception:
            pass