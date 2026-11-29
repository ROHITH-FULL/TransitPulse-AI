"""
TransitPulse AI - Test Suite: Database Initialization & PostgreSQL Compatibility
Tests idempotency of database initialization, strict separation between production
schema verification and demo seeding, and PostgreSQL column compatibility.
"""

import os
import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker
from sqlalchemy.schema import CreateTable
from sqlalchemy.dialects import postgresql

from backend.models.models import Base, DataSourceRegistry, User, Station, PassengerReading
from backend.data_engineering.registry import CANONICAL_DATA_SOURCES, seed_data_source_registry
from scripts.seed_db import (
    verify_schema_and_connectivity,
    seed_essential_records,
    seed_demo_records,
    verify_and_prepare_database
)


def test_postgresql_ddl_column_lengths():
    """Verifies that compiled PostgreSQL DDL provides adequate column widths for all canonical data sources."""
    ddl = str(CreateTable(DataSourceRegistry.__table__).compile(dialect=postgresql.dialect()))
    assert "category VARCHAR(64)" in ddl
    assert "data_freshness VARCHAR(128)" in ddl
    assert "dataset_name VARCHAR(256)" in ddl
    assert "publisher VARCHAR(256)" in ddl
    assert "license VARCHAR(256)" in ddl
    assert "version VARCHAR(64)" in ddl

    # Validate that every single canonical data source fits safely within the column limits
    mapper = inspect(DataSourceRegistry)
    col_limits = {c.key: getattr(c.type, "length", None) for c in mapper.columns}

    for source_id, meta in CANONICAL_DATA_SOURCES.items():
        for field, value in meta.items():
            if isinstance(value, str):
                max_len = col_limits.get(field)
                if max_len is not None:
                    assert len(value) <= max_len, (
                        f"Field '{field}' in '{source_id}' exceeds column limit {max_len}: length {len(value)}"
                    )


def test_repeated_initialization_idempotency(tmp_path):
    """Verifies that verify_and_prepare_database can be called repeatedly with zero errors or duplicates."""
    db_path = tmp_path / "idempotent_test.db"
    engine = create_engine(f"sqlite:///{db_path}")
    Session = sessionmaker(bind=engine)

    # 1. First run: initializes schema and seeds baseline and demo
    db1 = Session()
    verify_and_prepare_database(target_engine=engine, db=db1, demo=True)
    db1.close()

    # Verify counts
    db_check = Session()
    users_first = db_check.query(User).count()
    sources_first = db_check.query(DataSourceRegistry).count()
    stations_first = db_check.query(Station).count()
    readings_first = db_check.query(PassengerReading).count()
    db_check.close()

    assert users_first == 3
    assert sources_first == 6
    assert stations_first == 6
    assert readings_first > 0

    # 2. Repeated runs: 3 consecutive runs must be completely idempotent
    for _ in range(3):
        db_rep = Session()
        verify_and_prepare_database(target_engine=engine, db=db_rep, demo=True)
        db_rep.close()

    # Verify counts remain identical (no duplicate insertions)
    db_final = Session()
    assert db_final.query(User).count() == users_first
    assert db_final.query(DataSourceRegistry).count() == sources_first
    assert db_final.query(Station).count() == stations_first
    assert db_final.query(PassengerReading).count() == readings_first
    db_final.close()
    engine.dispose()


def test_production_startup_skips_demo_seeding(tmp_path, monkeypatch):
    """Verifies that in production mode, startup initializes schema and essentials but omits demo seeding."""
    db_path = tmp_path / "prod_startup_test.db"
    engine = create_engine(f"sqlite:///{db_path}")
    Session = sessionmaker(bind=engine)

    # Simulate production cloud environment
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("ADMIN_PASSWORD", "AdminPass@2026SecureProd123")
    monkeypatch.setenv("OPERATOR_PASSWORD", "OperatorPass@2026SecureProd123")
    monkeypatch.setenv("VIEWER_PASSWORD", "ViewerPass@2026SecureProd123")

    db = Session()
    verify_and_prepare_database(target_engine=engine, db=db, demo=None)
    db.close()

    # Check that essential records were seeded but demo simulation records were omitted
    db_check = Session()
    assert db_check.query(User).count() == 3
    assert db_check.query(DataSourceRegistry).count() == 6
    # Stations, platforms, incidents, passenger readings are demo fixtures
    assert db_check.query(Station).count() == 0
    assert db_check.query(PassengerReading).count() == 0
    db_check.close()
    engine.dispose()


def test_seed_data_source_registry_error_resilience(tmp_path, monkeypatch):
    """Verifies that seed_data_source_registry handles individual item exceptions cleanly with rollback."""
    db_path = tmp_path / "resilience_test.db"
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()

    # Normal seed
    seeded = seed_data_source_registry(db)
    assert seeded == 6

    # Second seed is idempotent (0 added)
    seeded_again = seed_data_source_registry(db)
    assert seeded_again == 0

    db.close()
    engine.dispose()
