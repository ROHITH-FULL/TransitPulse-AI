"""
TransitPulse - Streamlit Community Cloud Dedicated Entrypoint
Urban Mobility Intelligence & Crowd Operations Platform
Configured for free Streamlit Community Cloud deployment with remote FastAPI backend.
"""

import os
import sys

# Ensure repository root is in sys.path for robust modular imports
current_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(current_dir)
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import time
from datetime import datetime
from typing import Optional
import streamlit as st

from frontend.styles.theme import get_custom_css
from frontend.services.api_client import TransitPulseAPIClient
from frontend.components.navigation import render_sidebar_navigation, FLAT_PAGE_LIST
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


def run_app(target_page: Optional[str] = None):
    """
    Main TransitPulse Application Entry Point.
    Executes page configuration, theme CSS, API client initialization,
    enterprise sidebar navigation, RBAC access control verification,
    and rendering of the selected operational page.
    """
    # Locate favicon asset
    favicon_path = os.path.join(current_dir, "assets", "favicon.png")
    if not os.path.exists(favicon_path):
        favicon_path = "frontend/assets/favicon.png"

    # 1. Page Configuration with Original Brand Identity
    try:
        st.set_page_config(
            page_title="TransitPulse | Urban Mobility Intelligence",
            page_icon=favicon_path if os.path.exists(favicon_path) else "🚇",
            layout="wide",
            initial_sidebar_state="auto"
        )
    except Exception:
        # st.set_page_config can only be called once per script run
        pass

    # 2. Apply Operations Center Visual Design System
    st.markdown(get_custom_css(), unsafe_allow_html=True)

    # 3. Initialize API Client (cached in session state for reuse)
    if "api_client" not in st.session_state:
        st.session_state.api_client = TransitPulseAPIClient()

    api_client = st.session_state.api_client

    # 4. Handle initial target_page if specified (e.g. direct URL route)
    if target_page and target_page in FLAT_PAGE_LIST:
        if "_initial_url_applied" not in st.session_state:
            st.session_state.current_page = target_page
            st.session_state.platform_nav_radio = target_page
            st.session_state["_initial_url_applied"] = True

    # 5. Cloud Status Notice (surfaced non-intrusively if the free Render instance is spinning up)
    if getattr(api_client, "cloud_mode", False) and not getattr(api_client, "backend_online", False):
        st.markdown(f"""
            <div style="background: rgba(245, 158, 11, 0.12); border: 1px solid rgba(245, 158, 11, 0.4);
                        border-radius: 8px; padding: 12px 16px; margin-bottom: 16px; font-size: 12px;">
                <div style="color: #F59E0B; font-weight: 700; margin-bottom: 2px;">
                    ☁️ CONNECTING TO CLOUD BACKEND
                </div>
                <div style="color: #CBD5E1;">
                    TransitPulse is connecting to the cloud REST API at <code>{api_client.base_url}</code>.<br/>
                    Render free-tier instances sleep when inactive and may take <strong>45–60 seconds</strong> to complete cold boot.
                    Live telemetry and AI predictions will synchronize automatically once awake.
                </div>
            </div>
        """, unsafe_allow_html=True)
        if st.button("🔄 Check Backend Connection", key="retry_backend_btn"):
            api_client._check_backend()
            st.rerun()

    # 6. Render Custom Sidebar Navigation
    with st.sidebar:
        nav_page, alert_threshold, user_role = render_sidebar_navigation(api_client)

    # 7. Role-Based Access Control (RBAC) Security Verification
    # Prevent unauthorized privilege bypass via direct URL navigation
    if nav_page == "Administration" and user_role == "viewer":
        st.markdown(f"""
            <div style="background: rgba(239, 68, 68, 0.12); border: 1px solid rgba(239, 68, 68, 0.4);
                        border-radius: 8px; padding: 12px 16px; margin-bottom: 16px; font-size: 12px;">
                <div style="color: #EF4444; font-weight: 700; margin-bottom: 2px;">
                    🛡️ RBAC RESTRICTION: ELEVATED PRIVILEGES REQUIRED
                </div>
                <div style="color: #CBD5E1;">
                    The <strong>Administration</strong> module requires Operator or Administrator clearance.<br/>
                    Your current profile is <code>{user_role.upper()}</code>. Switch role profile in the sidebar navigation or authenticate with an authorized account.
                </div>
            </div>
        """, unsafe_allow_html=True)

    # 8. Module Routing Table (All 17 Modules in 4 Operational Domains)
    if nav_page == "Network Overview":
        render_overview_page(api_client)
    elif nav_page == "Command Center":
        render_command_center_page(api_client, threshold=alert_threshold)
    elif nav_page == "Station Explorer":
        render_station_explorer_page(api_client, threshold=alert_threshold)
    elif nav_page == "Operations Copilot":
        render_operations_copilot_page(api_client, user_role=user_role)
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

    # 9. Industrial Footer
    st.markdown("---")
    foot_left, foot_right = st.columns([2, 1])
    with foot_left:
        st.caption("TRANSITPULSE // Urban Mobility Intelligence & Operations Management Platform · Cloud Edition")
    with foot_right:
        status_msg = "CONNECTED" if getattr(api_client, "backend_online", False) else ("CONNECTING TO CLOUD" if getattr(api_client, "cloud_mode", False) else "LOCAL REPLICA")
        st.caption(f"TELEMETRY STREAM: {status_msg} · BUILD 2.1.0")


if __name__ == "__main__":
    run_app()
