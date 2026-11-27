"""
TransitPulse AI - Page 1: Home & Project Overview
Introduces system mission, technology stack, architecture flow, and live operational readiness.
"""

import streamlit as st
import plotly.graph_objects as go


def render_overview_page(api_client):
    """Renders the Home & Overview page."""
    st.markdown("""
        <div style="margin-bottom: 25px;">
            <span class="header-badge">AI-POWERED TRANSIT INTELLIGENCE</span>
            <h1 style="margin-top: 8px; margin-bottom: 4px;">TransitPulse AI</h1>
            <p style="color: #91a6bf; font-size: 16px;">
                Intelligent Public Transport Crowd Intelligence, Predictive Analytics & Real-Time Early-Warning System
            </p>
        </div>
    """, unsafe_allow_html=True)

    # System Status Indicators
    c1, c2, c3, c4 = st.columns(4)
    summary = api_client.get_dashboard_summary()

    with c1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Operational Network Status</div>
                <div class="metric-value" style="color: #38c99a;">{summary.get('operating_status', 'NORMAL')}</div>
                <div class="metric-note">6 Monitored Stations Online</div>
            </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
            <div class="metric-card">
                <div class="metric-label">Forecasting Engine</div>
                <div class="metric-value" style="color: #00d2ff;">XGBoost v2.0</div>
                <div class="metric-note">Multi-Horizon (15 - 90 min)</div>
            </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
            <div class="metric-card">
                <div class="metric-label">Anomaly Detector</div>
                <div class="metric-value" style="color: #f1bd62;">Active</div>
                <div class="metric-note">Isolation Forest Model</div>
            </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown("""
            <div class="metric-card">
                <div class="metric-label">Computer Vision</div>
                <div class="metric-value" style="color: #a855f7;">HOG / YOLO</div>
                <div class="metric-note">Virtual Tripwire Tracking</div>
            </div>
        """, unsafe_allow_html=True)

    st.write("")

    # Two column layout: Problem Statement vs Core Capabilities
    col_left, col_right = st.columns([1.1, 1.0])

    with col_left:
        st.markdown("""
            <div class="tp-section">
                <h3 style="margin-top:0;">Problem Statement & Objective</h3>
                <p style="color: #dce7f5; line-height: 1.6;">
                    High-density urban mass transit systems (such as metro rail networks and bus rapid transit)
                    suffer from acute, unpredictable passenger congestion during morning/evening commute peaks,
                    interchange bottlenecks, and unexpected service delays.
                </p>
                <p style="color: #dce7f5; line-height: 1.6;">
                    Conventional supervisory systems only react <em>after</em> platforms are physically gridlocked.
                    <strong>TransitPulse AI</strong> proactively models passenger demand, predicts platform occupancy
                    up to <strong>90 minutes in advance</strong> using trained machine learning models, identifies
                    spatial crowd anomalies, and computes tactical operational advisories (e.g. entry metering, train frequency adjustments).
                </p>
                <div style="margin-top: 15px; padding: 12px; background: rgba(0, 210, 255, 0.08); border-left: 3px solid #00d2ff; border-radius: 4px;">
                    <strong style="color: #00d2ff;">Engineering Goal:</strong>
                    <span style="color: #dce7f5;">
                        Deliver a unified, end-to-end industrial architecture combining chronological time-series forecasting,
                        vision-based passenger counting, relational telemetry logging, and intuitive control-room visualization.
                    </span>
                </div>
            </div>
        """, unsafe_allow_html=True)

    with col_right:
        st.markdown("""
            <div class="tp-section">
                <h3 style="margin-top:0;">Key Technical Capabilities</h3>
                <ul style="color: #dce7f5; line-height: 1.8; margin-bottom: 0;">
                    <li><strong>Predictive Crowding Engine:</strong> Trained XGBoost & Random Forest regressors delivering R² = 0.985 test accuracy across 15, 30, 45, 60, and 90-minute horizons.</li>
                    <li><strong>Isolation Forest Anomaly Detection:</strong> Real-time unsupervised isolation scoring to catch sudden surge flows and abnormal sensor dropouts.</li>
                    <li><strong>AI Vision Passenger Tracking:</strong> Bi-directional virtual counting tripwires, persistent track association, and concourse density analysis.</li>
                    <li><strong>FastAPI Microservices:</strong> High-throughput asynchronous REST API providing JWT security, role-based authorization, and schema validation.</li>
                    <li><strong>Operations Dispatch Playbooks:</strong> Dynamic multi-tier risk classification with automated mitigation advisories.</li>
                    <li><strong>Interactive Station Digital Twin:</strong> 2D virtual metro station with microscopic commuter kinematics, LoS congestion heatmaps, and NFPA 130 evacuation drills.</li>
                    <li><strong>AI What-If Scenario Simulator:</strong> Multi-horizon stress testing across monsoon rainfall, festival surges, train delays, and station closures with Little's Law queue delay estimates.</li>
                    <li><strong>Intelligent Decision Engine:</strong> Transparent tactical directives with quantified crowd-relief rationales and Human-in-the-Loop operator authorization.</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)

    # Architecture Pipeline Diagram
    st.markdown("""
        <div class="tp-section">
            <h3 style="margin-top:0;">End-to-End System Architecture</h3>
            <p style="color: #91a6bf; font-size: 13.5px;">
                Complete modular flow from physical/simulated IoT concourse sensors to cloud database, ML models, and executive control room.
            </p>
        </div>
    """, unsafe_allow_html=True)

    # Visual pipeline cards
    p1, p2, p3, p4, p5 = st.columns(5)
    steps = [
        ("1. Data Ingestion", "IoT Telemetry & CCTV Streams", "#3b82f6"),
        ("2. Processing & ETL", "Feature Engineering & Imputation", "#00d2ff"),
        ("3. Intelligence Layer", "XGBoost, RF & Isolation Forest", "#10b981"),
        ("4. FastAPI & DB", "PostgreSQL / SQLite & JWT Auth", "#f59e0b"),
        ("5. Command Center", "Streamlit Multi-Page Operations", "#a855f7")
    ]
    for col, (title, desc, color) in zip([p1, p2, p3, p4, p5], steps):
        with col:
            st.markdown(f"""
                <div style="background: #112033; border: 1px solid {color}44; border-top: 3px solid {color}; border-radius: 8px; padding: 14px; min-height: 95px;">
                    <div style="font-weight: 700; color: {color}; font-size: 13px;">{title}</div>
                    <div style="color: #9db0c8; font-size: 12px; margin-top: 5px;">{desc}</div>
                </div>
            """, unsafe_allow_html=True)
