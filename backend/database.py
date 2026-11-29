"""
TransitPulse AI - Database Engine & Session Management
Supports production PostgreSQL (Neon/Render) with SQLite local fallback,
connection pooling, and declarative session lifecycle.
"""

import os
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from backend.config import settings

db_url = settings.DATABASE_URL

# Test database isolation guard: Never connect to external/Neon databases during test execution
if os.getenv("TESTING") == "1" or os.getenv("PYTEST_CURRENT_TEST"):
    if "neon.tech" in db_url or ("postgresql" in db_url and "localhost" not in db_url and "127.0.0.1" not in db_url):
        db_url = "sqlite:///./test_isolated.db"

# PostgreSQL URL normalization for psycopg 3.3.9 driver
if db_url.startswith("postgres://"):
    db_url = db_url.replace("postgres://", "postgresql+psycopg://", 1)
elif db_url.startswith("postgresql://") and not db_url.startswith("postgresql+"):
    db_url = db_url.replace("postgresql://", "postgresql+psycopg://", 1)

# Connection engine parameters based on dialect
if db_url.startswith("sqlite"):
    engine = create_engine(
        db_url,
        connect_args={"check_same_thread": False}
    )
else:
    # Optimized connection pool for Render free-tier (512 MB RAM, 0.1 CPU) and Neon serverless
    engine = create_engine(
        db_url,
        pool_size=3,
        max_overflow=5,
        pool_timeout=30,
        pool_recycle=1800,
        pool_pre_ping=True
    )

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """FastAPI database session dependency."""
    db: Session = SessionLocal()
    try:
        yield db
    finally:
        db.close()
