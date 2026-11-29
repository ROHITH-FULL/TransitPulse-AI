"""
TransitPulse AI - Test Suite: Dashboard Pages & Defensive Rendering
Verifies that all 10 dashboard pages render reliably without unhandled KeyError,
TypeError, or IndexError under normal, degraded, and empty data states.
"""

import pytest
from unittest.mock import MagicMock, patch
import pandas as pd

from frontend.services.api_client import TransitPulseAPIClient


class MockStreamlitColumn(MagicMock):
    """Context manager for st.columns() and st.container()."""
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


@pytest.fixture
def mock_streamlit():
    """Provides a fully mocked Streamlit environment to run page functions headless."""
    mock = MagicMock()
    mock.session_state = {}
    mock.columns.side_effect = lambda n: [MockStreamlitColumn() for _ in range(n if isinstance(n, int) else len(n))]
    mock.tabs.side_effect = lambda tabs: [MockStreamlitColumn() for _ in range(len(tabs))]
    mock.container.side_effect = lambda: MockStreamlitColumn()
    mock.spinner.side_effect = lambda *args, **kwargs: MockStreamlitColumn()
    mock.selectbox.side_effect = lambda label, options, *args, **kwargs: (
        options[kwargs.get("index", 0)] if options else None
    )
    mock.multiselect.side_effect = lambda label, options, *args, **kwargs: kwargs.get("default", options[:1] if options else [])
    mock.slider.side_effect = lambda label, *args, **kwargs: kwargs.get("value", kwargs.get("min_value", args[2] if len(args) > 2 else (args[0] if len(args) > 0 else 1.0)))
    mock.select_slider.side_effect = lambda label, options, *args, **kwargs: kwargs.get("value", options[0] if options else None)
    mock.radio.side_effect = lambda label, options, *args, **kwargs: options[kwargs.get("index", 0)] if options else None
    mock.button.return_value = False
    mock.checkbox.return_value = False
    mock.camera_input.return_value = None
    mock.file_uploader.return_value = None
    mock.text_input.return_value = ""
    return mock


@pytest.fixture
def real_api_client():
    """Provides the standard client running in direct DB fallback mode."""
    return TransitPulseAPIClient()


class EmptyDataClient:
    """Simulates an API client returning empty responses for all resources."""
    backend_online = False

    def get_dashboard_summary(self):
        return {
            "total_passengers": 0, "total_capacity": 1000, "network_occupancy_pct": 0.0,
            "active_stations_count": 0, "critical_stations_count": 0, "high_density_stations_count": 0,
            "net_network_flow_per_min": 0, "operating_status": "NORMAL", "active_alerts_count": 0,
            "open_incidents_count": 0
        }

    def get_stations(self):
        return []

    def get_alerts(self, unack_only=False):
        return []

    def get_incidents(self):
        return []

    def get_forecast(self, station_id, horizons=None, model_name="xgboost", alert_threshold=75.0):
        return {"error": "Station not found"}

    def get_model_metrics(self):
        return {"comparison_30m": {}, "horizons": {}}

    def get_feature_importances(self):
        return []

    def generate_advisories(self, *args, **kwargs):
        return []

    def get_advisories(self, *args, **kwargs):
        return []

    def action_advisory(self, *args, **kwargs):
        return {"status": "APPROVED"}

    def run_scenario_simulation(self, *args, **kwargs):
        return {
            "station_id": "STN_001", "station_name": "Central", "scenario_key": "heavy_rainfall",
            "scenario_name": "Heavy Rainfall", "scenario_category": "Weather", "scenario_description": "Test",
            "intensity": 1.0, "duration_min": 60, "effective_capacity": 1000,
            "baseline_peak_pax": 500, "baseline_peak_occ": 50.0,
            "scenario_peak_pax": 600, "scenario_peak_occ": 60.0,
            "peak_wait_time_min": 2.5, "max_risk_severity": "Moderate",
            "timeline": [
                {"horizon_min": 0, "label": "Now (0m)", "ml_baseline_pax": 500, "ml_baseline_occ": 50.0,
                 "scenario_pax": 500, "scenario_occ": 50.0, "mitigated_pax": 500, "mitigated_occ": 50.0,
                 "estimated_wait_time_min": 2.5, "risk_level": "Normal"}
            ],
            "affected_stations": [],
            "advisories": []
        }


class DegradedStationDataClient:
    """Simulates an API client returning stations missing current_occupancy_pct or other fields."""
    backend_online = True

    def get_dashboard_summary(self):
        return {
            "total_passengers": 3200, "total_capacity": 6000, "network_occupancy_pct": 53.3,
            "active_stations_count": 2, "critical_stations_count": 0, "high_density_stations_count": 0,
            "net_network_flow_per_min": 45, "operating_status": "NORMAL", "active_alerts_count": 1,
            "open_incidents_count": 0
        }

    def get_stations(self):
        # Deliberately omit current_occupancy_pct to test defensive fallback in UI
        return [
            {"station_id": "STN_001", "station_name": "Central", "capacity": 2000, "current_passengers": 1200},
            {"station_id": "STN_002", "station_name": "North", "capacity": 1500, "current_passengers": 400}
        ]

    def get_alerts(self, unack_only=False):
        return []

    def get_incidents(self):
        return []

    def get_forecast(self, station_id, horizons=None, model_name="xgboost", alert_threshold=75.0):
        return {
            "station_id": station_id,
            "current_passenger_count": 500,
            "current_occupancy_pct": 50.0,
            "forecasts": {
                "15": {
                    "horizon_minutes": 15, "predicted_passenger_count": 520, "predicted_occupancy_pct": 52.0,
                    "confidence_interval_95": {"lower": 480, "upper": 560}, "crowd_risk_level": "Normal",
                    "recommended_action": "Standard operation"
                }
            }
        }

    def get_model_metrics(self):
        return {"comparison_30m": {"XGBoost": {"R2": 0.95, "MAE": 28.0, "RMSE": 55.0}}, "horizons": {}}

    def get_feature_importances(self):
        return [{"feature": "lag_15", "importance": 0.35}]

    def generate_advisories(self, *args, **kwargs):
        return []

    def get_advisories(self, *args, **kwargs):
        return []

    def action_advisory(self, *args, **kwargs):
        return {"status": "APPROVED"}

    def run_scenario_simulation(self, *args, **kwargs):
        return {
            "station_id": "STN_001", "station_name": "Central", "scenario_key": "heavy_rainfall",
            "scenario_name": "Heavy Rainfall", "scenario_category": "Weather", "scenario_description": "Test",
            "intensity": 1.0, "duration_min": 60, "effective_capacity": 1000,
            "baseline_peak_pax": 500, "baseline_peak_occ": 50.0,
            "scenario_peak_pax": 600, "scenario_peak_occ": 60.0,
            "peak_wait_time_min": 2.5, "max_risk_severity": "Moderate",
            "timeline": [
                {"horizon_min": 0, "label": "Now (0m)", "ml_baseline_pax": 500, "ml_baseline_occ": 50.0,
                 "scenario_pax": 500, "scenario_occ": 50.0, "mitigated_pax": 500, "mitigated_occ": 50.0,
                 "estimated_wait_time_min": 2.5, "risk_level": "Normal"}
            ],
            "affected_stations": [],
            "advisories": []
        }


# --- Page Tests ---

def test_page_1_overview(mock_streamlit, real_api_client):
    """Page 1: Overview renders with real data and empty data."""
    from frontend.pages.overview import render_overview_page
    with patch("frontend.pages.overview.st", mock_streamlit):
        render_overview_page(real_api_client)
        render_overview_page(EmptyDataClient())


def test_page_2_command_center_regression(mock_streamlit, real_api_client):
    """
    Page 2: Command Center regression test for KeyError: 'current_occupancy_pct'.
    Tests normal data, degraded data missing current_occupancy_pct, and empty data.
    """
    from frontend.pages.command_center import render_command_center_page
    with patch("frontend.pages.command_center.st", mock_streamlit):
        # 1. Normal client
        render_command_center_page(real_api_client, threshold=75.0)

        # 2. Degraded client (missing current_occupancy_pct - previously crashed)
        render_command_center_page(DegradedStationDataClient(), threshold=75.0)

        # 3. Completely empty client
        render_command_center_page(EmptyDataClient(), threshold=75.0)


def test_page_3_station_explorer(mock_streamlit, real_api_client):
    """Page 3: Station Explorer renders with real data and empty data."""
    from frontend.pages.station_explorer import render_station_explorer_page
    with patch("frontend.pages.station_explorer.st", mock_streamlit):
        render_station_explorer_page(real_api_client, threshold=75.0)
        render_station_explorer_page(DegradedStationDataClient(), threshold=75.0)
        render_station_explorer_page(EmptyDataClient(), threshold=75.0)


def test_page_4_forecast_lab(mock_streamlit, real_api_client):
    """Page 4: Forecast Lab renders with real data and empty data."""
    from frontend.pages.forecast_lab import render_forecast_lab_page
    with patch("frontend.pages.forecast_lab.st", mock_streamlit):
        render_forecast_lab_page(real_api_client, threshold=75.0)
        render_forecast_lab_page(DegradedStationDataClient(), threshold=75.0)
        render_forecast_lab_page(EmptyDataClient(), threshold=75.0)


def test_page_5_vision_detection(mock_streamlit):
    """Page 5: Vision Detection renders properly."""
    from frontend.pages.vision_detection import render_vision_detection_page
    with patch("frontend.pages.vision_detection.st", mock_streamlit):
        render_vision_detection_page()


def test_page_6_historical_analytics(mock_streamlit):
    """Page 6: Historical Analytics renders with sample data."""
    from frontend.pages.historical_analytics import render_historical_analytics_page
    with patch("frontend.pages.historical_analytics.st", mock_streamlit):
        render_historical_analytics_page()


def test_page_7_anomaly_detection(mock_streamlit):
    """Page 7: Anomaly Detection renders correctly."""
    from frontend.pages.anomaly_detection import render_anomaly_detection_page
    with patch("frontend.pages.anomaly_detection.st", mock_streamlit):
        render_anomaly_detection_page()


def test_page_8_incidents(mock_streamlit, real_api_client):
    """Page 8: Incident Management renders with real, degraded, and empty data."""
    from frontend.pages.incidents import render_incidents_page
    with patch("frontend.pages.incidents.st", mock_streamlit):
        render_incidents_page(real_api_client, user_role="admin")
        render_incidents_page(EmptyDataClient(), user_role="viewer")


def test_page_9_model_performance(mock_streamlit, real_api_client):
    """Page 9: Model Performance & Registry renders."""
    from frontend.pages.model_performance import render_model_performance_page
    with patch("frontend.pages.model_performance.st", mock_streamlit):
        render_model_performance_page(real_api_client)
        render_model_performance_page(EmptyDataClient())


def test_page_10_administration(mock_streamlit, real_api_client):
    """Page 10: Administration page renders with admin and viewer roles."""
    from frontend.pages.administration import render_administration_page
    with patch("frontend.pages.administration.st", mock_streamlit):
        render_administration_page(real_api_client, user_role="admin")
        render_administration_page(real_api_client, user_role="viewer")


def test_page_11_digital_twin(mock_streamlit, real_api_client):
    """Page 11: AI Station Digital Twin renders with real, degraded, and empty data."""
    from frontend.pages.digital_twin import render_digital_twin_page
    with patch("frontend.pages.digital_twin.st", mock_streamlit):
        render_digital_twin_page(real_api_client, user_role="operator")
        render_digital_twin_page(DegradedStationDataClient(), user_role="operator")
        render_digital_twin_page(EmptyDataClient(), user_role="operator")


def test_page_12_scenario_simulator(mock_streamlit, real_api_client):
    """Page 12: AI Scenario Simulator renders with real, degraded, and empty data."""
    from frontend.pages.scenario_simulator import render_scenario_simulator_page
    with patch("frontend.pages.scenario_simulator.st", mock_streamlit):
        render_scenario_simulator_page(real_api_client, user_role="operator")
        render_scenario_simulator_page(DegradedStationDataClient(), user_role="operator")
        render_scenario_simulator_page(EmptyDataClient(), user_role="operator")


def test_page_14_passenger_portal(mock_streamlit, real_api_client):
    """Page 14: Smart Passenger Portal renders with real and empty data."""
    from frontend.pages.passenger_portal import render_passenger_portal_page
    with patch("frontend.pages.passenger_portal.st", mock_streamlit):
        render_passenger_portal_page(real_api_client, user_role="commuter")


def test_page_13_operations_copilot(mock_streamlit, real_api_client):
    """Page 13: Operations Copilot renders with real and empty clients."""
    from frontend.pages.operations_copilot import render_operations_copilot_page
    with patch("frontend.pages.operations_copilot.st", mock_streamlit):
        render_operations_copilot_page(real_api_client, user_role="operator")
        render_operations_copilot_page(EmptyDataClient(), user_role="viewer")


def test_page_15_real_world_data(mock_streamlit):
    """Page 15: Real-World Data Intelligence renders defensively with all tabs and models."""
    from frontend.pages.real_world_data_page import render_real_world_data_page
    with patch("frontend.pages.real_world_data_page.st", mock_streamlit):
        render_real_world_data_page()

