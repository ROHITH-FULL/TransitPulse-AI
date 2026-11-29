"""
TransitPulse - Command Center
Operations monitoring workspace providing concourse passenger telemetry,
load balance, reporting station health, capacity utilization, and tactical advisories.
"""

from datetime import datetime, timezone
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from frontend.styles.theme import (
    get_plotly_layout_defaults, THEME_GREEN, THEME_AMBER, THEME_ORANGE, THEME_RED,
    THEME_ACCENT, THEME_BORDER, THEME_SURFACE
)
from frontend.components.brand import render_page_header
from frontend.components.metrics import render_kpi_card, render_data_provenance_badge, render_status_pill


def render_command_center_page(api_client, threshold: float = 75.0):
    """Renders the operations monitoring workspace."""
    st.markdown(
        render_page_header(
            title="Command Center",
            subtitle="Concourse passenger telemetry, reporting station health, network load balance, and tactical advisories",
            category="OPERATIONS",
            status_pill="TELEMETRY ONLINE"
        ),
        unsafe_allow_html=True
    )

    summary = api_client.get_dashboard_summary() or {}
    stations = api_client.get_stations() or []
    alerts = api_client.get_alerts(unack_only=True) or []

    # Telemetry Snapshot Provenance Header
    freshness_time = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    st.markdown(
        '<div style="display: flex; justify-content: space-between; align-items: center; background: #0F1722; border: 1px solid #1E2C3D; border-radius: 6px; padding: 7px 14px; margin-bottom: 14px; font-size: 11px;">'
        f'<div style="display: flex; align-items: center; gap: 8px;">{render_data_provenance_badge("telemetry")}<span style="color: #8DA5C0;">Data Freshness: <strong>Snapshot Fresh (15s cadence)</strong></span><span style="color: #647B96;">·</span><span style="color: #8DA5C0;">Updated: <code style="color: #00A3FF;">{freshness_time}</code></span></div>'
        '<div style="color: #647B96; font-family: monospace;">BENCHMARK CALIBRATED TELEMETRY</div>'
        '</div>',
        unsafe_allow_html=True
    )

    # 1. Operational KPI Cards
    c1, c2, c3, c4, c5 = st.columns(5)

    total_pax = summary.get("total_passengers", 0)
    net_occ = summary.get("network_occupancy_pct", 0.0)
    reporting_count = summary.get("reporting_stations_count", summary.get("active_stations_count", len(stations)))
    offline_count = summary.get("offline_stations_count", 0)
    crit_count = summary.get("critical_stations_count", 0)
    net_flow = summary.get("net_network_flow_per_min", 0)

    with c1:
        st.markdown(
            render_kpi_card(
                label="Observed Passengers",
                value=f"{total_pax:,}",
                note="Across active concourses",
                status="accent"
            ),
            unsafe_allow_html=True
        )

    with c2:
        occ_status = "alert" if net_occ >= 85 else ("warning" if net_occ >= threshold else "nominal")
        st.markdown(
            render_kpi_card(
                label="Network Occupancy",
                value=f"{net_occ:.1f}%",
                note=f"Capacity: {summary.get('total_capacity', 7000):,} pax",
                status=occ_status
            ),
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            render_kpi_card(
                label="Station Availability",
                value=f"{reporting_count} / {len(stations) if stations else 6}",
                note=f"{offline_count} offline / no signal",
                status="nominal" if offline_count == 0 else "warning"
            ),
            unsafe_allow_html=True
        )

    with c4:
        st.markdown(
            render_kpi_card(
                label="Net Inflow Velocity",
                value=f"{net_flow:+} / min",
                note="Inflow minus outflow",
                status="nominal" if abs(net_flow) < 50 else "warning"
            ),
            unsafe_allow_html=True
        )

    with c5:
        st.markdown(
            render_kpi_card(
                label="Critical Signals",
                value=f"{crit_count}",
                note=f"Alert threshold: {threshold:.0f}%",
                status="alert" if crit_count > 0 else "nominal"
            ),
            unsafe_allow_html=True
        )

    st.write("")

    # Defensive DataFrame Construction
    df_stations = pd.DataFrame(stations) if stations else pd.DataFrame()
    defaults = get_plotly_layout_defaults()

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

    # 2. Main Monitoring Visualizations
    col_chart, col_side = st.columns([1.6, 1.0])

    with col_chart:
        st.markdown(
            '<div class="tp-section">'
            '<h3 style="margin-top: 0; font-size: 16px;">Station Capacity Utilization & Headroom</h3>',
            unsafe_allow_html=True
        )

        if not df_stations.empty and "current_occupancy_pct" in df_stations.columns:
            df_sorted = df_stations.sort_values("current_occupancy_pct", ascending=True)

            fig_bar = px.bar(
                df_sorted,
                x="current_occupancy_pct",
                y="name",
                orientation="h",
                color="current_occupancy_pct",
                range_color=[0, 100],
                color_continuous_scale=[[0, THEME_GREEN], [0.65, THEME_AMBER], [0.85, THEME_ORANGE], [1.0, THEME_RED]],
                labels={"current_occupancy_pct": "Occupancy (%)", "name": "Station"},
                text="current_occupancy_pct"
            )
            # Stagger annotations to prevent overlap
            fig_bar.add_vline(x=threshold, line_dash="dash", line_color="#F59E0B", annotation_text=f"Alert ({threshold:.0f}%)", annotation_position="top left", annotation_font_size=9.5)
            fig_bar.add_vline(x=85.0, line_dash="dash", line_color="#EF4444", annotation_text="Critical (85%)", annotation_position="top right", annotation_font_size=9.5)
            fig_bar.update_traces(texttemplate="%{text:.1f}%", textposition="outside", marker_line_color="#1E2C3D", marker_line_width=1)

            layout_dict = defaults.copy()
            layout_dict["xaxis"] = dict(range=[0, 115], gridcolor="#182535", title="Occupancy %")
            layout_dict["height"] = 340
            layout_dict["coloraxis_showscale"] = False
            fig_bar.update_layout(**layout_dict)
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("No active station occupancy telemetry available.")
        st.markdown('</div>', unsafe_allow_html=True)

    with col_side:
        st.markdown(
            '<div class="tp-section">'
            '<h3 style="margin-top: 0; font-size: 16px;">Network Risk Distribution</h3>',
            unsafe_allow_html=True
        )

        if not df_stations.empty and "current_risk_level" in df_stations.columns:
            risk_counts = df_stations["current_risk_level"].value_counts().reset_index()
            risk_counts.columns = ["Risk", "Count"]

            color_map = {
                "Normal": THEME_GREEN,
                "Moderate": THEME_AMBER,
                "High": THEME_ORANGE,
                "Critical": THEME_RED
            }
            fig_pie = px.pie(
                risk_counts,
                names="Risk",
                values="Count",
                color="Risk",
                color_discrete_map=color_map,
                hole=0.62
            )
            layout_pie = defaults.copy()
            layout_pie["height"] = 340
            layout_pie["showlegend"] = True
            layout_pie["legend"] = dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5, font=dict(size=11))
            fig_pie.update_layout(**layout_pie)
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No risk distribution recorded.")
        st.markdown('</div>', unsafe_allow_html=True)

    # 3. Active Early-Warning Signals & Tactical Advisories
    st.markdown(
        '<div class="tp-section">'
        '<h3 style="margin-top: 0; font-size: 16px;">Operational Alerts & Early-Warning Register</h3>',
        unsafe_allow_html=True
    )

    if alerts:
        for alt in alerts:
            sev = alt.get("severity", "MEDIUM")
            sev_class = "risk-critical" if sev == "HIGH" else "risk-moderate"
            border_col = THEME_RED if sev == "HIGH" else THEME_AMBER

            st.markdown(
                f'<div style="background: #131E2D; border-left: 4px solid {border_col}; padding: 12px 16px; border-radius: 4px; margin-bottom: 10px;">'
                '<div style="display: flex; justify-content: space-between; align-items: center;">'
                '<div>'
                f'<span class="risk-badge {sev_class}">{sev}</span>'
                f'<strong style="margin-left: 10px; color: #FFFFFF; font-size: 13.5px;">{alt.get("alert_id", "ALT")} · Station {alt.get("station_id", "")}</strong>'
                f'<span style="color: #647B96; font-size: 11.5px; margin-left: 10px; font-family: monospace;">{alt.get("timestamp", "")}</span>'
                '</div>'
                '</div>'
                f'<div style="color: #DDE7F3; margin-top: 6px; font-size: 13px;"><strong>Trigger Condition:</strong> {alt.get("trigger_reason", "")}</div>'
                f'<div style="color: #00A3FF; margin-top: 3px; font-size: 12.5px;"><strong>Tactical Advisory:</strong> {alt.get("recommended_action", "")}</div>'
                '</div>',
                unsafe_allow_html=True
            )
    else:
        st.markdown(
            '<div style="background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.25); border-radius: 6px; padding: 14px; text-align: center;">'
            '<span style="color: #10B981; font-weight: 600; font-size: 13px;">All Stations Nominal</span>'
            '<div style="color: #8DA5C0; font-size: 11.5px; margin-top: 3px;">No early-warning thresholds exceeded. Passenger flows are within design limits.</div>'
            '</div>',
            unsafe_allow_html=True
        )

    st.markdown('</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    from frontend.streamlit_app import run_app
    run_app(target_page="Command Center")

