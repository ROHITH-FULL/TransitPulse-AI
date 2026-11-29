"""
TransitPulse AI - Targeted Health Endpoint Tests
Verifies database connectivity checks via SELECT 1, HTTP 503 error handling,
accurate ML/vision subsystem reporting, and prevention of heavy model loading.
"""

import sys
import importlib.util
from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from backend.main import app
from backend.database import engine
from backend.config import settings


@pytest.fixture
def client():
    """Isolated FastAPI test client fixture."""
    return TestClient(app)


def test_health_endpoint_healthy_state(client):
    """
    Verifies that when database and subsystems are operational,
    all health endpoints return HTTP 200 with accurate status reporting.
    """
    for endpoint in ["/health", "/", f"{settings.API_V1_PREFIX}/health"]:
        response = client.get(endpoint)
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["service"] == settings.PROJECT_NAME
        assert data["version"] == settings.VERSION
        assert data["database"] == "connected"
        assert data["ml_engine"] == "online"
        assert data["vision_engine"] == "available"


def test_health_endpoint_database_down_returns_503(client):
    """
    Verifies that if the database is unavailable,
    the endpoint returns HTTP 503 with database status 'unavailable'.
    """
    def mock_connect_fail(*args, **kwargs):
        raise OperationalError("SELECT 1", {}, Exception("Database connection failed"))

    with patch.object(engine, "connect", side_effect=mock_connect_fail):
        response = client.get("/health")
        assert response.status_code == 503
        data = response.json()
        assert data["status"] == "unhealthy"
        assert data["database"] == "unavailable"
        assert "ml_engine" in data
        assert "vision_engine" in data


def test_health_endpoint_does_not_load_heavy_models(client):
    """
    Ensures that calling /health does NOT eagerly load heavy ML/SHAP/Vision/PPO models
    into memory or import heavy libraries that were not previously imported.
    """
    pre_call_modules = set(sys.modules.keys())

    # Invoke health endpoint multiple times
    for _ in range(5):
        resp = client.get("/health")
        assert resp.status_code == 200

    post_call_modules = set(sys.modules.keys())
    new_modules = post_call_modules - pre_call_modules

    # Verify no heavy ML frameworks were pulled into sys.modules by the health check
    heavy_packages = ["torch", "shap", "stable_baselines3", "ultralytics"]
    for pkg in heavy_packages:
        assert not any(m == pkg or m.startswith(f"{pkg}.") for m in new_modules), (
            f"Health check eagerly loaded heavy module: {pkg}"
        )


def test_health_endpoint_accurately_reports_missing_ml_artifacts(client):
    """
    Verifies that if ML model artifacts are missing,
    the endpoint accurately reports 'unavailable' for ml_engine rather than hardcoded success.
    """
    with patch.object(settings, "ARTIFACTS_DIR", "non_existent_artifacts_dir"):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["ml_engine"] == "unavailable"
        assert data["status"] == "degraded"
        assert data["database"] == "connected"


def test_health_endpoint_accurately_reports_missing_vision_packages(client):
    """
    Verifies that if vision dependencies are missing,
    the endpoint accurately reports 'unavailable' for vision_engine.
    """
    real_find_spec = importlib.util.find_spec

    def mock_find_spec(name, *args, **kwargs):
        if name in ("cv2", "ultralytics"):
            return None
        return real_find_spec(name, *args, **kwargs)

    with patch("importlib.util.find_spec", side_effect=mock_find_spec):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["vision_engine"] == "unavailable"
        assert data["database"] == "connected"
