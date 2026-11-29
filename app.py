"""
TransitPulse - Main Application Entrypoint
Urban Mobility Intelligence & Crowd Operations Platform
"""

import time
from datetime import datetime
import streamlit as st

from frontend.styles.theme import get_custom_css
from frontend.services.api_client import TransitPulseAPIClient
from frontend.components.navigation import render_sidebar_navigation
from frontend.pages.overview import render_overview_page
from frontend.pages.command_center import render_command_center_page
from frontend.pages.station_explorer import render_station_explorer_page
from frontend.pages.copilot import render_copilot_page
from frontend.pages.passenger_portal import render_passenger_portal_page
from frontend.pages.forecast_lab import render_forecast_lab_page
from frontend.pages.vision_detection import render_vision_detection_page
from frontend.pages.historical_analytics import render_historical_analytics_page
from frontend.pages.anomaly_detection import render_anomaly_detection_page
from frontend.pages.incidents import render_incidents_page
from frontend.pages.model_performance import render_model_performance_page
from frontend.pages.administration import render_administration_page
from frontend.pages.digital_twin import render_digital_twin_page
from frontend.pages.scheduling_page import render_scheduling_page
from frontend.pages.predictive_safety_page import render_predictive_safety_page
from frontend.pages.real_world_data_page import render_real_world_data_page
from frontend.pages.scenario_simulator import render_scenario_simulator_page
from frontend.pages.operations_copilot import render_operations_copilot_page

# Page Configuration with Original Brand Identity
st.set_page_config(
    page_title="TransitPulse | Urban Mobility Intelligence",
    page_icon="frontend/assets/favicon.png",
    layout="wide",
    initial_sidebar_state="auto"
)

# Apply Operations Center Visual Design System
st.markdown(get_custom_css(), unsafe_allow_html=True)

# Initialize API Client (cached in session state for reuse)
if "api_client" not in st.session_state:
    st.session_state.api_client = TransitPulseAPIClient()

api_client = st.session_state.api_client

# Render Custom Sidebar Navigation
with st.sidebar:
    nav_page, alert_threshold, user_role = render_sidebar_navigation(api_client)

# Module Routing Table (12 Modules in 4 Operational Domains)
if nav_page == "Network Overview":
    render_overview_page(api_client)

elif nav_page == "Command Center":
    render_command_center_page(api_client, threshold=alert_threshold)

elif nav_page == "Station Explorer":
    render_station_explorer_page(api_client, threshold=alert_threshold)

elif nav_page == "Operations Copilot":
    render_operations_copilot_page(api_client, user_role=user_role)

elif nav_page == "Operations Copilot":
    render_copilot_page(api_client, user_role=user_role)

elif nav_page == "Passenger Portal":
    render_passenger_portal_page(api_client, user_role=user_role)

elif nav_page == "Station Digital Twin":
    render_digital_twin_page(api_client, user_role=user_role)

elif nav_page == "Intelligent Train Scheduling":
    render_scheduling_page(api_client, user_role=user_role)

elif nav_page == "Predictive Crowd Safety":
    render_predictive_safety_page(api_client, user_role=user_role)

elif nav_page == "Scenario Simulator":
    render_scenario_simulator_page(api_client, user_role=user_role)

elif nav_page == "Predictive Forecasting":
    render_forecast_lab_page(api_client, threshold=alert_threshold)

elif nav_page == "Real-World Data Intelligence":
    render_real_world_data_page()

elif nav_page == "Computer Vision":
    render_vision_detection_page()

elif nav_page == "Historical Analytics":
    render_historical_analytics_page()

elif nav_page == "Anomaly Detection":
    render_anomaly_detection_page()

elif nav_page == "Incident Management":
    render_incidents_page(api_client, user_role=user_role)

elif nav_page == "Model Governance":
    render_model_performance_page(api_client)

elif nav_page == "Administration":
    render_administration_page(api_client, user_role=user_role)

# Industrial Footer
st.markdown("---")
foot_left, foot_right = st.columns([2, 1])
with foot_left:
    st.caption("TRANSITPULSE // Urban Mobility Intelligence & Operations Management Platform · Enterprise Edition")
with foot_right:
    st.caption(f"TELEMETRY STREAM: {'CONNECTED' if getattr(api_client, 'backend_online', False) else 'LOCAL REPLICA'} · BUILD 2.1.0")
