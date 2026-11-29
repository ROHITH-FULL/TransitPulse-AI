"""
TransitPulse AI - Test Suite: Frontend Cloud Deployment & API Client
Tests Streamlit Community Cloud readiness:
- BACKEND_API_URL resolution & normalization
- Cloud mode detection & isolation from local SQLite/SessionLocal
- HTTP-first routing for forecasts, incidents, alerts, telemetry
- Graceful behavior when cloud backend is sleeping/offline
- Python 3.13 import compatibility of frontend entry points
"""

import os
import sys
import pytest
from unittest.mock import patch, MagicMock

from frontend.services.api_client import TransitPulseAPIClient


def test_backend_api_url_normalization(monkeypatch):
    """Verifies that BACKEND_API_URL is properly normalized regardless of format."""
    # 1. URL without /api and with trailing slash
    monkeypatch.setenv("BACKEND_API_URL", "https://transitpulse-ai-backend.onrender.com/")
    client = TransitPulseAPIClient()
    assert client.base_url == "https://transitpulse-ai-backend.onrender.com/api"
    assert client.cloud_mode is True

    # 2. URL already with /api and trailing slash
    monkeypatch.setenv("BACKEND_API_URL", "https://transitpulse-ai-backend.onrender.com/api/")
    client2 = TransitPulseAPIClient()
    assert client2.base_url == "https://transitpulse-ai-backend.onrender.com/api"
    assert client2.cloud_mode is True

    # 3. URL already with /api without trailing slash
    monkeypatch.setenv("BACKEND_API_URL", "https://transitpulse-ai-backend.onrender.com/api")
    client3 = TransitPulseAPIClient()
    assert client3.base_url == "https://transitpulse-ai-backend.onrender.com/api"
    assert client3.cloud_mode is True

    # 4. Localhost URL
    monkeypatch.setenv("BACKEND_API_URL", "http://127.0.0.1:8000")
    client_local = TransitPulseAPIClient()
    assert client_local.base_url == "http://127.0.0.1:8000/api"
    assert client_local.cloud_mode is False


def test_cloud_mode_does_not_touch_sqlite(monkeypatch, tmp_path):
    """Verifies that in cloud mode, the client NEVER queries or creates a local SQLite database."""
    monkeypatch.setenv("BACKEND_API_URL", "https://transitpulse-ai-backend.onrender.com/api")
    monkeypatch.setenv("STREAMLIT_CLOUD", "true")

    client = TransitPulseAPIClient()
    assert client.cloud_mode is True

    # Simulate backend offline (e.g. Render cold start)
    with patch("requests.get", side_effect=Exception("Backend down")), patch("requests.post", side_effect=Exception("Backend down")):
        client.backend_online = False

        # Calling dashboard summary should return cloud connecting notice, not SQLite query
        summary = client.get_dashboard_summary()
        assert summary.get("operating_status") == "CONNECTING"
        assert "cloud_notice" in summary

        # Calling stations should return empty list, not SQLite query
        stations = client.get_stations()
        assert stations == []

        # Calling incidents should return empty list
        incidents = client.get_incidents()
        assert incidents == []

        # Calling alerts should return empty list
        alerts = client.get_alerts()
        assert alerts == []

        # Calling forecast should return cloud notice
        forecast = client.get_forecast("STN_001")
        assert "error" in forecast


def test_cloud_mode_uses_http_endpoints_when_online(monkeypatch):
    """Verifies that when backend is online, client makes HTTP requests to remote backend."""
    monkeypatch.setenv("BACKEND_API_URL", "https://transitpulse-ai-backend.onrender.com/api")
    client = TransitPulseAPIClient()
    client.backend_online = True

    with patch("requests.get") as mock_get, patch("requests.post") as mock_post, patch("requests.patch") as mock_patch:
        # Mock GET /stations
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = [
            {"station_id": "STN_001", "name": "Central", "capacity": 1800, "current_passengers": 900}
        ]
        stations = client.get_stations()
        assert len(stations) == 1
        assert stations[0]["station_id"] == "STN_001"
        assert mock_get.called

        # Mock POST /forecast
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {"station_id": "STN_001", "forecasts": [100, 120]}
        fc = client.get_forecast("STN_001", horizons=[15, 30])
        assert fc.get("station_id") == "STN_001"
        assert mock_post.called

        # Mock GET /incidents
        mock_get.return_value.json.return_value = [{"incident_id": "INC-01", "severity": "HIGH"}]
        incs = client.get_incidents()
        assert len(incs) == 1
        assert incs[0]["incident_id"] == "INC-01"

        # Mock PATCH /incidents/{id}/status
        mock_patch.return_value.status_code = 200
        updated = client.update_incident_status("INC-01", "RESOLVED")
        assert updated is True


def test_frontend_entrypoint_imports():
    """Verifies that all frontend entry points and pages import cleanly on Python 3.13."""
    import frontend.streamlit_app
    import frontend.app
    import frontend.styles.theme
    import frontend.components.navigation
    import frontend.components.brand
    import frontend.pages.overview
    import frontend.pages.command_center
    import frontend.pages.station_explorer
    import frontend.pages.forecast_lab
    import frontend.pages.historical_analytics
    import frontend.pages.anomaly_detection
    import frontend.pages.incidents
    import frontend.pages.administration
    import frontend.pages.digital_twin
    import frontend.pages.scheduling_page
    import frontend.pages.predictive_safety_page
    import frontend.pages.real_world_data_page
    import frontend.pages.scenario_simulator
    import frontend.pages.operations_copilot

    assert hasattr(frontend.streamlit_app, "render_sidebar_navigation")
    assert os.path.exists("frontend/requirements.txt")
    assert os.path.exists("requirements-frontend.txt")
    assert os.path.exists("app.py")
    assert os.path.exists("requirements.txt")


def test_favicon_asset_resolution():
    """Verifies that the favicon asset exists at the expected path."""
    favicon_path = os.path.join("frontend", "assets", "favicon.png")
    assert os.path.exists(favicon_path), "Favicon PNG asset must exist in frontend/assets/"
