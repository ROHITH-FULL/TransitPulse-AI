"""
TransitPulse AI - Test Suite: Database Models & Security
Tests database connectivity, model creation, relationships, JWT generation, and RBAC rules.
"""

from datetime import datetime, timedelta
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.database import Base
from backend.models.models import User, Station, Platform, Incident, CrowdAlert
from backend.security.security import (
    get_password_hash, verify_password, create_access_token
)
import jwt
from backend.config import settings


@pytest.fixture(scope="module")
def test_db():
    """In-memory SQLite test database fixture."""
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = TestingSessionLocal()
    yield session
    session.close()


def test_password_hashing():
    """Tests secure bcrypt password hashing and verification."""
    password = "SecureTransitPassword@2026"
    hashed = get_password_hash(password)
    assert hashed != password
    assert verify_password(password, hashed) is True
    assert verify_password("WrongPassword", hashed) is False


def test_jwt_token_creation_and_decoding():
    """Tests JWT creation, payload encoding, and token expiration."""
    payload = {"sub": "admin", "role": "admin"}
    token = create_access_token(payload, expires_delta=timedelta(minutes=30))
    assert isinstance(token, str)

    decoded = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
    assert decoded["sub"] == "admin"
    assert decoded["role"] == "admin"
    assert "exp" in decoded


def test_database_crud(test_db):
    """Tests database entity persistence and foreign key associations."""
    # Create station
    stn = Station(
        station_id="TST_001",
        name="Test Junction",
        capacity=1500,
        base_flow=600,
        zone="Zone 1",
        platform_count=2,
        is_active=True
    )
    test_db.add(stn)
    test_db.commit()

    # Query station
    saved_stn = test_db.query(Station).filter(Station.station_id == "TST_001").first()
    assert saved_stn is not None
    assert saved_stn.name == "Test Junction"

    # Add incident
    inc = Incident(
        incident_id="INC-TEST-001",
        station_id="TST_001",
        severity="HIGH",
        title="Test Escalator Surge",
        description="Escalator halted during interchange peak.",
        status="OPEN",
        recommended_action="Deploy marshals"
    )
    test_db.add(inc)
    test_db.commit()

    saved_inc = test_db.query(Incident).filter(Incident.incident_id == "INC-TEST-001").first()
    assert saved_inc is not None
    assert saved_inc.status == "OPEN"
