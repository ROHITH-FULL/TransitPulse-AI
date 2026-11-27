"""
TransitPulse AI - Main Production Streamlit Application
AI-Powered Public Transport Crowd Intelligence, Predictive Analytics & Early-Warning System.
"""

import time
from datetime import datetime
import streamlit as st

from frontend.styles.theme import get_custom_css
from frontend.services.api_client import TransitPulseAPIClient
from frontend.pages.overview import render_overview_page
from frontend.pages.command_center import render_command_center_page
from frontend.pages.station_explorer import render_station_explorer_page
from frontend.pages.forecast_lab import render_forecast_lab_page
from frontend.pages.vision_detection import render_vision_detection_page
from frontend.pages.historical_analytics import render_historical_analytics_page
from frontend.pages.anomaly_detection import render_anomaly_detection_page
from frontend.pages.incidents import render_incidents_page
from frontend.pages.model_performance import render_model_performance_page
from frontend.pages.administration import render_administration_page
from frontend.pages.digital_twin import render_digital_twin_page
from frontend.pages.scenario_simulator import render_scenario_simulator_page

# Page Configuration
st.set_page_config(
    page_title="TransitPulse AI | Crowd Intelligence",
    page_icon="🚉",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply Custom Theme CSS
st.markdown(get_custom_css(), unsafe_allow_html=True)

# Initialize API Client (cached in session state for reuse)
if "api_client" not in st.session_state:
    st.session_state.api_client = TransitPulseAPIClient()

api_client = st.session_state.api_client

# Sidebar Controls & Navigation
with st.sidebar:
    st.markdown("""
        <div style="display: flex; align-items: center; margin-bottom: 15px;">
            <span style="font-size: 28px; margin-right: 10px;">🚉</span>
            <div>
                <h3 style="margin: 0; font-size: 20px;">TransitPulse AI</h3>
                <span style="color: #00d2ff; font-size: 11px; font-weight: 700; letter-spacing: 1px;">OPERATIONS HUB</span>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Navigation Radio
    nav_page = st.radio(
        "Navigation",
        [
            "🏠 Home & Overview",
            "🚦 Network Command Center",
            "🚉 Station & Platform Explorer",
            "🏢 AI Station Digital Twin",
            "🔮 AI Scenario Simulator",
            "📈 AI Predictive Forecast Lab",
            "👁️ AI Passenger Detection (CV)",
            "📊 Historical Analytics & EDA",
            "⚠️ Unsupervised Anomaly Detection",
            "📋 Incident Management",
            "🧠 ML Model Registry",
            "⚙️ Administration & Settings"
        ],
        index=1,
        label_visibility="collapsed"
    )

    st.markdown("---")

    # Operational Controls
    st.markdown("### 🎛️ Operations Control")

    alert_threshold = st.slider(
        "Alert Trigger Threshold (%)",
        min_value=50,
        max_value=95,
        value=75,
        step=5,
        help="Occupancy percentage above which early-warning crowd alerts are activated."
    )

    # Role Selector (Simulating RBAC in UI)
    user_role = st.selectbox(
        "Active Operator Role:",
        ["admin", "operator", "viewer"],
        index=0,
        help="Role-Based Access Control determines triage, configuration, and resolution privileges."
    )

    # Auto Refresh Simulation Toggle
    auto_refresh = st.checkbox("Live Telemetry Stream", value=False, help="Continuously poll station sensors and refresh indicators.")

    st.markdown("---")

    # System Diagnostics Pill
    backend_status = "Online (FastAPI REST)" if api_client.backend_online else "Standalone (Direct ML Engine)"
    pill_color = "#38c99a" if api_client.backend_online else "#00d2ff"

    st.markdown(f"""
        <div style="background: #112033; border: 1px solid #1c2e44; border-radius: 8px; padding: 10px; font-size: 11.5px;">
            <div style="color: #8da5c0;">System Telemetry Engine:</div>
            <div style="color: {pill_color}; font-weight: 700; margin-top: 2px;">● {backend_status}</div>
            <div style="color: #647b96; margin-top: 6px;">Heartbeat: {datetime.now().strftime('%H:%M:%S')}</div>
        </div>
    """, unsafe_allow_html=True)

# Page Routing
if nav_page == "🏠 Home & Overview":
    render_overview_page(api_client)

elif nav_page == "🚦 Network Command Center":
    render_command_center_page(api_client, threshold=alert_threshold)

elif nav_page == "🚉 Station & Platform Explorer":
    render_station_explorer_page(api_client, threshold=alert_threshold)

elif nav_page == "🏢 AI Station Digital Twin":
    render_digital_twin_page(api_client, user_role=user_role)

elif nav_page == "🔮 AI Scenario Simulator":
    render_scenario_simulator_page(api_client, user_role=user_role)

elif nav_page == "📈 AI Predictive Forecast Lab":
    render_forecast_lab_page(api_client, threshold=alert_threshold)

elif nav_page == "👁️ AI Passenger Detection (CV)":
    render_vision_detection_page()

elif nav_page == "📊 Historical Analytics & EDA":
    render_historical_analytics_page()

elif nav_page == "⚠️ Unsupervised Anomaly Detection":
    render_anomaly_detection_page()

elif nav_page == "📋 Incident Management":
    render_incidents_page(api_client, user_role=user_role)

elif nav_page == "🧠 ML Model Registry":
    render_model_performance_page(api_client)

elif nav_page == "⚙️ Administration & Settings":
    render_administration_page(api_client, user_role=user_role)

# Footer
st.markdown("---")
foot_left, foot_right = st.columns([2, 1])
with foot_left:
    st.caption("TRANSITPULSE AI · Public Transport Crowd Intelligence & Predictive Early-Warning System | Production Multi-Horizon ML Build.")
with foot_right:
    st.caption(f"Engine: {'STREAMING ACTIVE' if auto_refresh else 'MANUAL SNAPSHOT'} · Version 2.0.0")

# Auto-refresh cycle when enabled
if auto_refresh:
    time.sleep(3.0)
    st.rerun()
