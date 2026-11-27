"""
TransitPulse AI - Page 2: Network Command Center
Provides top-level operational health indicators, real-time station occupancy heat,
passenger flow velocity, and active early-warning signals across the entire transit network.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

from frontend.styles.theme import get_plotly_layout_defaults, THEME_GREEN, THEME_AMBER, THEME_RED


def render_command_center_page(api_client, threshold: float = 75.0):
    """Renders Network Command Center dashboard."""
    st.markdown("""
        <div style="margin-bottom: 20px;">
            <h2 style="margin: 0;">Network Command Center</h2>
            <p style="color: #91a6bf; font-size: 14px; margin-top: 4px;">
                Real-time concourse passenger telemetry, network-wide load balance, and operational alert register
            </p>
        </div>
    """, unsafe_allow_html=True)

    summary = api_client.get_dashboard_summary()
    stations = api_client.get_stations()
    alerts = api_client.get_alerts(unack_only=True)

    # 1. Top KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Network Passengers</div>
                <div class="metric-value">{summary.get('total_passengers', 0):,}</div>
                <div class="metric-note">Across {summary.get('active_stations_count', 6)} stations</div>
            </div>
        """, unsafe_allow_html=True)

    with c2:
        occ = summary.get('network_occupancy_pct', 0.0)
        occ_color = THEME_RED if occ >= 85 else (THEME_AMBER if occ >= 70 else THEME_GREEN)
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Network Occupancy</div>
                <div class="metric-value" style="color: {occ_color};">{occ:.1f}%</div>
                <div class="metric-note">Total Cap: {summary.get('total_capacity', 7000):,}</div>
            </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Net Passenger Flow</div>
                <div class="metric-value">{summary.get('net_network_flow_per_min', 0):+} / min</div>
                <div class="metric-note">Inbound vs Outbound delta</div>
            </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Critical Stations</div>
                <div class="metric-value" style="color: {'#ef647b' if summary.get('critical_stations_count', 0) > 0 else '#38c99a'};">
                    {summary.get('critical_stations_count', 0)}
                </div>
                <div class="metric-note">Occupancy &ge; 85%</div>
            </div>
        """, unsafe_allow_html=True)

    with c5:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Active Signals</div>
                <div class="metric-value" style="color: {'#f1bd62' if len(alerts) > 0 else '#38c99a'};">
                    {len(alerts)}
                </div>
                <div class="metric-note">Unacknowledged alerts</div>
            </div>
        """, unsafe_allow_html=True)

    st.write("")

    # 2. Main Visualizations Row
    col_chart, col_side = st.columns([1.6, 1.0])

    df_stations = pd.DataFrame(stations) if stations else pd.DataFrame()
    defaults = get_plotly_layout_defaults()

    # Defensive column normalization
    if not df_stations.empty:
        if "current_occupancy_pct" not in df_stations.columns:
            if "occupancy_percentage" in df_stations.columns:
                df_stations["current_occupancy_pct"] = df_stations["occupancy_percentage"].astype(float)
            elif "current_passengers" in df_stations.columns and "capacity" in df_stations.columns:
                df_stations["current_occupancy_pct"] = (
                    (df_stations["current_passengers"] / df_stations["capacity"].clip(lower=1)) * 100.0
                ).round(1)
            else:
                df_stations["current_occupancy_pct"] = 0.0

        if "name" not in df_stations.columns and "station_name" in df_stations.columns:
            df_stations["name"] = df_stations["station_name"]

        if "current_risk_level" not in df_stations.columns:
            if "risk_level" in df_stations.columns:
                df_stations["current_risk_level"] = df_stations["risk_level"]
            else:
                df_stations["current_risk_level"] = df_stations["current_occupancy_pct"].apply(
                    lambda o: "Critical" if o >= 85.0 else ("High" if o >= 75.0 else ("Moderate" if o >= 60.0 else "Normal"))
                )

    with col_chart:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Station Occupancy & Load Distribution")

        if not df_stations.empty and "current_occupancy_pct" in df_stations.columns:
            df_sorted = df_stations.sort_values("current_occupancy_pct", ascending=True)

            fig_bar = px.bar(
                df_sorted,
                x="current_occupancy_pct",
                y="name",
                orientation="h",
                color="current_occupancy_pct",
                range_color=[0, 100],
                color_continuous_scale=[[0, THEME_GREEN], [0.65, THEME_AMBER], [1.0, THEME_RED]],
                labels={"current_occupancy_pct": "Occupancy (%)", "name": "Station"},
                text="current_occupancy_pct"
            )
            fig_bar.add_vline(x=threshold, line_dash="dash", line_color="#ff8195", annotation_text=f"Alert Threshold ({threshold}%)")
            fig_bar.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            layout_dict = defaults.copy()
            layout_dict["xaxis"] = dict(range=[0, 115], gridcolor="#1e324a")
            fig_bar.update_layout(
                **layout_dict,
                height=340,
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("No station occupancy telemetry available.")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_side:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Crowd Risk Distribution")

        if not df_stations.empty and "current_risk_level" in df_stations.columns:
            risk_counts = df_stations["current_risk_level"].value_counts().reset_index()
            risk_counts.columns = ["Risk", "Count"]

            color_map = {
                "Normal": THEME_GREEN,
                "Moderate": THEME_AMBER,
                "High": THEME_RED,
                "Critical": "#ff2b54"
            }
            fig_pie = px.pie(
                risk_counts,
                names="Risk",
                values="Count",
                color="Risk",
                color_discrete_map=color_map,
                hole=0.62
            )
            fig_pie.update_layout(
                **defaults,
                height=340,
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No crowd risk telemetry recorded.")
        st.markdown("</div>", unsafe_allow_html=True)

    # 3. Active Alerts and Operator Action Drawer
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Operational Alerts & Early Warnings")

    if alerts:
        for alt in alerts:
            sev_class = "risk-critical" if alt["severity"] == "HIGH" else "risk-moderate"
            st.markdown(f"""
                <div style="background: #142236; border-left: 4px solid {'#ef647b' if alt['severity'] == 'HIGH' else '#f1bd62'}; padding: 12px 16px; border-radius: 6px; margin-bottom: 10px;">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <div>
                            <span class="risk-badge {sev_class}">{alt['severity']}</span>
                            <strong style="margin-left: 10px; color: #f4f7fc;">{alt['alert_id']} · Station {alt['station_id']}</strong>
                            <span style="color: #8da5c0; font-size: 12px; margin-left: 10px;">{alt.get('timestamp', '')}</span>
                        </div>
                    </div>
                    <div style="color: #dce7f5; margin-top: 6px; font-size: 13.5px;">
                        <strong>Trigger:</strong> {alt['trigger_reason']}
                    </div>
                    <div style="color: #00d2ff; margin-top: 4px; font-size: 13px;">
                        <strong>Advisory:</strong> {alt['recommended_action']}
                    </div>
                </div>
            """, unsafe_allow_html=True)
    else:
        st.success("All stations operating safely within standard parameters. No active crowd alerts.")

    st.markdown("</div>", unsafe_allow_html=True)
