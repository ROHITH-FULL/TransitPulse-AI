"""
TransitPulse AI - Page 7: Anomaly Detection
Surfaces unsupervised Isolation Forest anomalies, abnormal passenger influxes,
unusual station occupancy spikes, and sensor error diagnostics.
"""

import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from frontend.styles.theme import get_plotly_layout_defaults, THEME_RED, THEME_CYAN, THEME_GREEN, THEME_AMBER
from ml.anomaly_detection import TransitAnomalyDetector


def render_anomaly_detection_page():
    """Renders Anomaly Detection page."""
    st.markdown("""
        <div style="margin-bottom: 18px;">
            <h2 style="margin: 0;">Unsupervised Anomaly Detection</h2>
            <p style="color: #91a6bf; font-size: 14px; margin-top: 4px;">
                Isolation Forest outlier scoring identifying sudden passenger surges, flow inversions, and sensor dropout faults
            </p>
        </div>
    """, unsafe_allow_html=True)

    # Load anomaly metadata
    meta_path = "artifacts/anomaly_metadata.json"
    metadata = {}
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            metadata = json.load(f)

    # Top KPI Metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("""
            <div class="metric-card">
                <div class="metric-label">Algorithm</div>
                <div class="metric-value" style="color: #f1bd62;">Isolation Forest</div>
                <div class="metric-note">Contamination: 2.0%</div>
            </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Model Status</div>
                <div class="metric-value" style="color: #38c99a;">Trained</div>
                <div class="metric-note">Features: {len(metadata.get('features', []))} engineered</div>
            </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
            <div class="metric-card">
                <div class="metric-label">Active Anomalies</div>
                <div class="metric-value" style="color: #ef647b;">3 Flags</div>
                <div class="metric-note">Score threshold &lt; -0.05</div>
            </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown("""
            <div class="metric-card">
                <div class="metric-label">Sensor Health</div>
                <div class="metric-value" style="color: #00d2ff;">99.4%</div>
                <div class="metric-note">Heartbeat integrity rate</div>
            </div>
        """, unsafe_allow_html=True)

    st.write("")

    # Simulated Live Anomaly Records
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Detected Operational Anomalies")
    st.caption("Outliers identified based on deviation from historical baseline occupancy and flow expectations.")

    sample_anomalies = [
        {
            "Timestamp": "2026-11-24 13:45:00",
            "Station": "Majestic Central",
            "Anomaly Score": -0.184,
            "Anomaly Type": "Sudden Surge",
            "Observed Pax": 1820,
            "Expected Pax": 1150,
            "Severity": "HIGH",
            "Possible Cause": "East-West metro line transfer delay dumping double trainload simultaneously."
        },
        {
            "Timestamp": "2026-11-24 12:10:00",
            "Station": "MG Road",
            "Anomaly Score": -0.142,
            "Anomaly Type": "Flow Inversion",
            "Observed Pax": 890,
            "Expected Pax": 420,
            "Severity": "MEDIUM",
            "Possible Cause": "Special sports/cultural event crowd departing station concourse."
        },
        {
            "Timestamp": "2026-11-24 10:25:00",
            "Station": "Electronic City",
            "Anomaly Score": -0.215,
            "Anomaly Type": "Sensor Telemetry Drop",
            "Observed Pax": 0,
            "Expected Pax": 780,
            "Severity": "HIGH",
            "Possible Cause": "Turnstile IoT gateway packet timeout; probable local power fluctuation."
        }
    ]

    for anom in sample_anomalies:
        color = THEME_RED if anom["Severity"] == "HIGH" else THEME_AMBER
        st.markdown(f"""
            <div style="background: #142236; border-left: 4px solid {color}; padding: 14px 18px; border-radius: 6px; margin-bottom: 12px;">
                <div style="display: flex; justify-content: space-between;">
                    <div>
                        <strong style="color: #ffffff; font-size: 15px;">{anom['Station']} · {anom['Anomaly Type']}</strong>
                        <span style="color: {color}; font-weight: 700; margin-left: 10px; font-size: 12px;">[{anom['Severity']}]</span>
                    </div>
                    <div style="color: #8da5c0; font-size: 12px;">{anom['Timestamp']}</div>
                </div>
                <div style="margin-top: 8px; color: #dce7f5; font-size: 13.5px;">
                    <strong>Observation:</strong> Recorded {anom['Observed Pax']} passengers vs model expected {anom['Expected Pax']} (Anomaly Score: <code>{anom['Anomaly Score']:.3f}</code>)
                </div>
                <div style="margin-top: 4px; color: #00d2ff; font-size: 13px;">
                    <strong>Root Cause Analysis:</strong> {anom['Possible Cause']}
                </div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # Anomaly Distribution Plot
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Decision Function Score Distribution")

    # Generate synthetic score distribution around normal vs anomaly
    rng = np.random.default_rng(42)
    normal_scores = rng.normal(0.12, 0.05, 500)
    anomaly_scores = rng.normal(-0.14, 0.04, 25)
    all_scores = np.concatenate([normal_scores, anomaly_scores])
    labels = ["Normal" if s >= 0 else "Anomaly (< 0.0)" for s in all_scores]

    df_scores = pd.DataFrame({"Anomaly Score": all_scores, "Classification": labels})
    fig_hist = px.histogram(
        df_scores,
        x="Anomaly Score",
        color="Classification",
        nbins=40,
        color_discrete_map={"Normal": THEME_CYAN, "Anomaly (< 0.0)": THEME_RED}
    )
    defaults = get_plotly_layout_defaults()
    fig_hist.update_layout(**defaults, height=300)
    st.plotly_chart(fig_hist, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
