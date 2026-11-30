"""
TransitPulse AI - Test Suite: Frontend Cloud Deployment & Navigation Architecture
Tests Streamlit Community Cloud readiness:
- Suppression of default Streamlit sidebar page navigation (config & CSS)
- BACKEND_API_URL resolution & normalization
- Cloud mode detection & isolation from local SQLite/SessionLocal
- HTTP-first routing for forecasts, incidents, alerts, telemetry
- Direct page URL execution and rendering via run_app()
- Internal navigation buttons synchronization (Forecasting, Open Twin)
- RBAC protection against direct URL bypass
- Deprecation-safe widget width compatibility
- Favicon asset resolution
"""

import os
import sys
import tomllib
import pytest
from unittest.mock import patch, MagicMock

from frontend.services.api_client import TransitPulseAPIClient
from frontend.styles.theme import get_custom_css, get_widget_width_kw
from frontend.components.navigation import FLAT_PAGE_LIST, render_sidebar_navigation
import frontend.streamlit_app as st_app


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


def test_cloud_mode_does_not_touch_sqlite(monkeypatch):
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

        # Calling stations should return canonical stations during cold-start, not touch SQLite
        stations = client.get_stations()
        assert len(stations) == 6
        assert stations[0]["station_id"] == "STN_001"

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


def test_sidebar_navigation_suppressed_in_config():
    """Verifies that default Streamlit pages navigation is suppressed in config.toml and CSS."""
    # 1. Root .streamlit/config.toml
    with open(".streamlit/config.toml", "rb") as f:
        root_cfg = tomllib.load(f)
    assert "client" in root_cfg
    assert root_cfg["client"].get("showSidebarNavigation") is False

    # 2. frontend/.streamlit/config.toml
    with open("frontend/.streamlit/config.toml", "rb") as f:
        fe_cfg = tomllib.load(f)
    assert "client" in fe_cfg
    assert fe_cfg["client"].get("showSidebarNavigation") is False

    # 3. CSS suppression in get_custom_css()
    css = get_custom_css()
    assert '[data-testid="stSidebarNav"]' in css
    assert "display: none !important" in css


def test_run_app_rendering_and_routing():
    """Verifies that run_app() renders real pages and handles direct target_page parameters."""
    with patch("streamlit.set_page_config"), \
         patch("streamlit.markdown"), \
         patch("streamlit.columns", return_value=[MagicMock(), MagicMock()]), \
         patch("streamlit.caption"):

        # 1. Test Overview rendering via run_app
        with patch("frontend.streamlit_app.render_overview_page") as mock_ov, \
             patch("frontend.streamlit_app.render_sidebar_navigation", return_value=("Network Overview", 75.0, "admin")):
            st_app.run_app()
            assert mock_ov.called

        # 2. Test direct URL route to Predictive Forecasting
        with patch("frontend.streamlit_app.render_forecast_lab_page") as mock_fc, \
             patch("frontend.streamlit_app.render_sidebar_navigation", return_value=("Predictive Forecasting", 75.0, "admin")):
            st_app.run_app(target_page="Predictive Forecasting")
            assert mock_fc.called

        # 3. Test direct URL route to Station Digital Twin
        with patch("frontend.streamlit_app.render_digital_twin_page") as mock_dt, \
             patch("frontend.streamlit_app.render_sidebar_navigation", return_value=("Station Digital Twin", 75.0, "operator")):
            st_app.run_app(target_page="Station Digital Twin")
            assert mock_dt.called


def test_internal_navigation_buttons_sync():
    """Verifies that internal navigation buttons ('Open Twin', 'Forecasting') update state."""
    mock_st = MagicMock()
    mock_st.session_state = {}

    with patch("frontend.components.navigation.st", mock_st):
        # Initial state defaults to Network Overview
        mock_st.sidebar.radio.return_value = "Network Overview"
        mock_st.sidebar.slider.return_value = 75
        mock_st.sidebar.selectbox.return_value = "admin"
        mock_st.sidebar.button.return_value = False

        page, thresh, role = render_sidebar_navigation(MagicMock())
        assert page == "Network Overview"

        # Simulate clicking "Open Twin"
        mock_st.session_state["_target_nav_page"] = "Station Digital Twin"
        mock_st.sidebar.radio.return_value = "Station Digital Twin"

        page2, _, _ = render_sidebar_navigation(MagicMock())
        assert page2 == "Station Digital Twin"
        assert mock_st.session_state["platform_nav_radio"] == "Station Digital Twin"
        assert "_target_nav_page" not in mock_st.session_state

        # Simulate clicking "Forecasting"
        mock_st.session_state["_target_nav_page"] = "Predictive Forecasting"
        mock_st.sidebar.radio.return_value = "Predictive Forecasting"

        page3, _, _ = render_sidebar_navigation(MagicMock())
        assert page3 == "Predictive Forecasting"
        assert mock_st.session_state["platform_nav_radio"] == "Predictive Forecasting"
        assert "_target_nav_page" not in mock_st.session_state


def test_overview_navigation_buttons_do_not_mutate_radio_state_after_instantiation():
    """Verifies that internal buttons do not set platform_nav_radio directly (avoids StreamlitWidgetAlreadyInstantiatedError)."""
    from frontend.pages.overview import render_overview_page
    mock_st = MagicMock()
    mock_st.session_state = {}

    # Simulate button click on 'Open Twin'
    def fake_button(label, *args, **kwargs):
        return label == "Open Twin"

    mock_st.button.side_effect = fake_button
    mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
    mock_st.selectbox.return_value = "STN_001"
    mock_st.rerun.side_effect = Exception("rerun_called")

    with patch("frontend.pages.overview.st", mock_st):
        client = MagicMock()
        client.get_stations.return_value = [{"station_id": "STN_001", "name": "Central", "capacity": 1800, "current_passengers": 800}]
        client.get_dashboard_summary.return_value = {"total_passengers": 800}
        client.get_alerts.return_value = []

        try:
            render_overview_page(client)
        except Exception as e:
            assert str(e) == "rerun_called"

        # _target_nav_page must be set for next run
        assert mock_st.session_state.get("_target_nav_page") == "Station Digital Twin"
        # platform_nav_radio must NOT be mutated directly in overview page (avoids widget already instantiated error)
        assert "platform_nav_radio" not in mock_st.session_state


def test_rbac_security_on_direct_url_access():
    """Verifies that viewer role cannot bypass RBAC restrictions via direct URL navigation."""
    with patch("streamlit.set_page_config"), \
         patch("streamlit.markdown") as mock_md, \
         patch("streamlit.columns", return_value=[MagicMock(), MagicMock()]), \
         patch("streamlit.caption"):

        # Simulate direct URL to Administration as viewer
        with patch("frontend.streamlit_app.render_administration_page") as mock_admin, \
             patch("frontend.streamlit_app.render_sidebar_navigation", return_value=("Administration", 75.0, "viewer")):
            st_app.run_app(target_page="Administration")

            # Must invoke administration with role="viewer"
            assert mock_admin.called
            assert mock_admin.call_args[1]["user_role"] == "viewer"

            # Must have rendered RBAC restriction alert
            rendered_html = "".join(str(call[0][0]) for call in mock_md.call_args_list if call[0])
            assert "RBAC RESTRICTION" in rendered_html or "ELEVATED PRIVILEGES" in rendered_html


def test_all_17_page_files_have_direct_entry_hooks():
    """Verifies that every page file in frontend/pages/ contains the direct URL entry hook."""
    import glob
    page_files = glob.glob("frontend/pages/*.py")
    assert len(page_files) >= 17

    for pf in page_files:
        if pf.endswith("__init__.py"):
            continue
        with open(pf, "r", encoding="utf-8") as f:
            code = f.read()
            assert 'if __name__ == "__main__":' in code, f"Missing direct entry hook in {pf}"
            assert "run_app" in code, f"Missing run_app call in {pf}"


def test_widget_width_deprecation_compatibility():
    """Verifies that get_widget_width_kw returns valid keyword dictionary without deprecation."""
    import streamlit as st
    kw = get_widget_width_kw(st.image)
    assert isinstance(kw, dict)
    assert "width" in kw or "use_container_width" in kw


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

    assert hasattr(frontend.streamlit_app, "run_app")
    assert os.path.exists("frontend/requirements.txt")
    assert os.path.exists("requirements-frontend.txt")
    assert os.path.exists("app.py")
    assert os.path.exists("requirements.txt")


def test_favicon_asset_resolution():
    """Verifies that the favicon asset exists at the expected path."""
    favicon_path = os.path.join("frontend", "assets", "favicon.png")
    assert os.path.exists(favicon_path), "Favicon PNG asset must exist in frontend/assets/"
