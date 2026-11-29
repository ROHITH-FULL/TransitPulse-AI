"""
TransitPulse - Professional Application Navigation Component
Organizes the 12 platform modules into 4 operational domains:
1. Operations: Network Overview, Command Center, Station Explorer
2. Simulation & Planning: Station Digital Twin, Scenario Simulator, Predictive Forecasting
3. Monitoring & Investigation: Computer Vision, Historical Analytics, Anomaly Detection, Incident Management
4. System Management: Model Governance, Administration
"""

from datetime import datetime
import streamlit as st
from frontend.components.brand import get_logo_svg
from frontend.styles.theme import get_widget_width_kw


PAGE_METADATA = {
    "Network Overview": {
        "category": "Operations",
        "description": "Network topology, connected station nodes, and live load schematic",
        "symbol": "◆"
    },
    "Command Center": {
        "category": "Operations",
        "description": "Real-time concourse passenger telemetry and active alerts",
        "symbol": "◼"
    },
    "Station Explorer": {
        "category": "Operations",
        "description": "Platform-level capacity utilization and flow diagnostics",
        "symbol": "◈"
    },
    "Operations Copilot": {
        "category": "Operations",
        "description": "Grounded AI operations assistant with TreeSHAP and telemetry verification",
        "symbol": "✦"
    },
    "Operations Copilot": {
        "category": "Operations",
        "description": "Grounded operations intelligence, telemetry queries, and model answers",
        "symbol": "✦"
    },
    "Passenger Portal": {
        "category": "Operations",
        "description": "Public trip planner, real-time crowding routing, and accessibility guide",
        "symbol": "◎"
    },
    "Station Digital Twin": {
        "category": "Simulation & Planning",
        "description": "2D microscopic kinematics, Fruin LoS heatmaps, and evacuation drill",
        "symbol": "❖"
    },
    "Intelligent Train Scheduling": {
        "category": "Simulation & Planning",
        "description": "Deep RL (PPO) autonomous dispatch, headway optimization, and benchmarking",
        "symbol": "🚆"
    },
    "Predictive Crowd Safety": {
        "category": "Simulation & Planning",
        "description": "Multi-horizon spatial hazard forecasting, micro-density LoS, and counterfactuals",
        "symbol": "🛡️"
    },
    "Scenario Simulator": {
        "category": "Simulation & Planning",
        "description": "Contingency stress testing, queue accumulation, and cascade analysis",
        "symbol": "▲"
    },
    "Predictive Forecasting": {
        "category": "Simulation & Planning",
        "description": "Multi-horizon passenger demand forecasting (15 - 90 min)",
        "symbol": "↗"
    },
    "Real-World Data Intelligence": {
        "category": "Monitoring & Investigation",
        "description": "Multi-agency open data integration, GTFS schedules, GIS corridors, and real-world ML",
        "symbol": "🌐"
    },
    "Computer Vision": {
        "category": "Monitoring & Investigation",
        "description": "Edge passenger detection, trajectory tracking, and virtual counting",
        "symbol": "◎"
    },
    "Historical Analytics": {
        "category": "Monitoring & Investigation",
        "description": "Long-term crowd trends, peak patterns, and comparative EDA",
        "symbol": "▤"
    },
    "Anomaly Detection": {
        "category": "Monitoring & Investigation",
        "description": "Unsupervised Isolation Forest surge and dropout detection",
        "symbol": "▲"
    },
    "Incident Management": {
        "category": "Monitoring & Investigation",
        "description": "Operational event logging, severity triage, and audit tracking",
        "symbol": "◉"
    },
    "Model Governance": {
        "category": "System Management",
        "description": "ML model registry, benchmark metrics, and feature importances",
        "symbol": "▣"
    },
    "Administration": {
        "category": "System Management",
        "description": "Infrastructure parameters, alert sensitivity, and RBAC control",
        "symbol": "⚙"
    }
}

CATEGORIES = [
    "Operations",
    "Simulation & Planning",
    "Monitoring & Investigation",
    "System Management"
]

MODULES_BY_CATEGORY = {
    "Operations": [
        "Network Overview",
        "Command Center",
        "Station Explorer",
        "Operations Copilot",
        "Passenger Portal"
    ],
    "Simulation & Planning": [
        "Station Digital Twin",
        "Intelligent Train Scheduling",
        "Predictive Crowd Safety",
        "Scenario Simulator",
        "Predictive Forecasting"
    ],
    "Monitoring & Investigation": [
        "Real-World Data Intelligence",
        "Computer Vision",
        "Historical Analytics",
        "Anomaly Detection",
        "Incident Management"
    ],
    "System Management": [
        "Model Governance",
        "Administration"
    ]
}

FLAT_PAGE_LIST = [page for cat in CATEGORIES for page in MODULES_BY_CATEGORY[cat]]


def render_sidebar_navigation(api_client):
    """
    Renders professional enterprise navigation sidebar:
    - SVG brand logo with tagline
    - System connection & telemetry freshness indicator
    - Operational category selection & module list
    - Active operator profile and logout control
    - Global operational thresholds
    Returns: (selected_page_name, alert_threshold, user_role)
    """
    # 1. Brand Logo Header
    st.sidebar.markdown(f"""
        <div style="margin-bottom: 14px; padding-bottom: 12px; border-bottom: 1px solid #162436;">
            {get_logo_svg()}
        </div>
    """, unsafe_allow_html=True)

    # 2. System Connection & Heartbeat Pill
    is_online = getattr(api_client, "backend_online", False)
    is_cloud = getattr(api_client, "cloud_mode", False)
    if is_cloud:
        status_text = "REST API Connected (Render Cloud)" if is_online else "Connecting to Render Cloud..."
        status_color = "#10B981" if is_online else "#F59E0B"
    else:
        status_text = "REST API Connected (Local)" if is_online else "Standalone (Local Fallback)"
        status_color = "#10B981" if is_online else "#00A3FF"

    st.sidebar.markdown(f"""
        <div style="background: #0F1722; border: 1px solid #1E2C3D; border-radius: 6px; padding: 9px 12px; margin-bottom: 16px; font-size: 11px;">
            <div style="color: #647B96; text-transform: uppercase; letter-spacing: 0.8px; font-size: 9.5px; font-weight: 700;">Telemetry Pipeline</div>
            <div style="color: {status_color}; font-weight: 700; margin-top: 3px; display: flex; align-items: center; gap: 5px;">
                <span style="display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: {status_color};"></span>
                {status_text}
            </div>
            <div style="color: #52677E; margin-top: 4px; font-family: monospace;">Sync: {datetime.now().strftime('%H:%M:%S UTC')}</div>
        </div>
    """, unsafe_allow_html=True)

    # 3. Operational Domain / Module Navigation
    st.sidebar.markdown("""
        <div style="color: #647B96; font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 1.2px; margin-bottom: 4px;">
            OPERATIONAL DOMAINS
        </div>
    """, unsafe_allow_html=True)

    # Initialize session state for navigation
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Network Overview"

    current_val = st.session_state.get("current_page", "Network Overview")

    # Synchronize radio selection key with current_page if updated programmatically
    if "platform_nav_radio" not in st.session_state or st.session_state.get("_force_page_sync"):
        st.session_state["platform_nav_radio"] = current_val
        st.session_state["_force_page_sync"] = False
    elif st.session_state.get("platform_nav_radio") != current_val:
        st.session_state["platform_nav_radio"] = current_val

    current_idx = 0
    if current_val in FLAT_PAGE_LIST:
        current_idx = FLAT_PAGE_LIST.index(current_val)

    selected_page = st.sidebar.radio(
        "Platform Modules",
        options=FLAT_PAGE_LIST,
        index=current_idx,
        key="platform_nav_radio",
        format_func=lambda p: f"{PAGE_METADATA[p]['symbol']}  {p}",
        label_visibility="collapsed"
    )
    st.session_state["current_page"] = selected_page

    st.sidebar.markdown("---")

    # 4. Global Operations Controls
    st.sidebar.markdown("""
        <div style="color: #647B96; font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 1.2px; margin-bottom: 6px;">
            DISPATCH CONTROLS
        </div>
    """, unsafe_allow_html=True)

    alert_threshold = st.sidebar.slider(
        "Alert Occupancy (%)",
        min_value=50,
        max_value=95,
        value=75,
        step=5,
        help="Concourse occupancy percentage above which early-warning crowd alerts are broadcast."
    )

    # Operator Role Selector (RBAC in UI)
    user_role = st.sidebar.selectbox(
        "Operator Role Profile:",
        ["admin", "operator", "viewer"],
        index=0,
        help="Determines triage authorization, scenario execution, and system configuration privileges."
    )

    st.sidebar.markdown("---")

    # 5. User Profile Card & Secure Session Logout
    role_colors = {"admin": "#EF4444", "operator": "#00A3FF", "viewer": "#10B981"}
    r_color = role_colors.get(user_role, "#8DA5C0")

    st.sidebar.markdown(f"""
        <div style="background: #0E1622; border: 1px solid #1C2939; border-radius: 6px; padding: 10px 12px; margin-bottom: 8px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div style="color: #FFFFFF; font-weight: 600; font-size: 12.5px;">Operator Session</div>
                <span style="background: rgba(0, 163, 255, 0.12); color: {r_color}; border: 1px solid {r_color}; font-size: 9.5px; font-weight: 700; padding: 2px 6px; border-radius: 3px; text-transform: uppercase;">
                    {user_role}
                </span>
            </div>
            <div style="color: #728AA3; font-size: 11px; margin-top: 3px;">Domain: TransitPulse Urban Mobility</div>
        </div>
    """, unsafe_allow_html=True)

    if st.sidebar.button("Log Out Session", **get_widget_width_kw(st.sidebar.button)):
        st.session_state.clear()
        st.success("Session reset.")
        st.rerun()

    return selected_page, alert_threshold, user_role
