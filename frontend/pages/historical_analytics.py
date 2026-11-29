"""
TransitPulse - Historical Analytics
Multi-dimensional retrospective analytics across passenger observation windows,
commute surge profiles, hourly heatmaps, and structured dataset exports.
"""

import os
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
from frontend.components.metrics import render_kpi_card, render_data_provenance_badge


def render_historical_analytics_page():
    """Renders Historical Analytics workspace."""
    st.markdown(
        render_page_header(
            title="Historical Analytics",
            subtitle="Empirical passenger patterns, commute surge profiles, and hourly load distributions",
            category="MONITORING & INVESTIGATION",
            status_pill="RETROSPECTIVE DATA"
        ),
        unsafe_allow_html=True
    )

    # Disclaimers & Provenance Header
    st.markdown(f"""
        <div style="display: flex; justify-content: space-between; align-items: center; background: #0F1722; border: 1px solid #1E2C3D; border-radius: 6px; padding: 7px 14px; margin-bottom: 14px; font-size: 11px;">
            <div style="display: flex; align-items: center; gap: 8px;">
                {render_data_provenance_badge("synthetic")}
                <span style="color: #8DA5C0;">Calibrated synthetic historical transit telemetry (90-day observation window).</span>
            </div>
            <div style="color: #647B96; font-family: monospace;">
                BENCHMARK DATASET // 15-MIN INTERVALS
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Load cleaned dataset or sample fallback
    data_path = "data/processed/historical_passenger_data_cleaned.csv"
    if not os.path.exists(data_path):
        data_path = "data/samples/sample_passenger_data.csv"

    if not os.path.exists(data_path):
        st.warning("Historical dataset not found. Please verify data directory.")
        return

    df = pd.read_csv(data_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["dayofweek"] = df["timestamp"].dt.day_name()

    stations = sorted(df["station_name"].dropna().unique().tolist()) if "station_name" in df.columns else []

    # Filter Bar
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    c_stn, c_weather, c_peak = st.columns([1.5, 1.0, 1.0])
    with c_stn:
        sel_station = st.selectbox("Filter Station:", ["All Stations"] + stations)
    with c_weather:
        weather_options = ["All Conditions"]
        if "weather_conditions" in df.columns:
            weather_options += sorted(df["weather_conditions"].dropna().unique().tolist())
        sel_weather = st.selectbox("Weather Condition:", weather_options)
    with c_peak:
        sel_peak = st.selectbox("Commute Window:", ["All Hours", "Peak Hours (08-10 & 17-20)", "Off-Peak Only"])
    st.markdown("</div>", unsafe_allow_html=True)

    # Apply Filters
    filtered_df = df.copy()
    if sel_station != "All Stations" and "station_name" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["station_name"] == sel_station]
    if sel_weather != "All Conditions" and "weather_conditions" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["weather_conditions"] == sel_weather]
    if sel_peak == "Peak Hours (08-10 & 17-20)":
        filtered_df = filtered_df[filtered_df["hour"].isin([8, 9, 10, 17, 18, 19, 20])]
    elif sel_peak == "Off-Peak Only":
        filtered_df = filtered_df[~filtered_df["hour"].isin([8, 9, 10, 17, 18, 19, 20])]

    # Summary KPI Row
    c1, c2, c3, c4 = st.columns(4)
    total_records = len(filtered_df)
    avg_pax = int(filtered_df["passenger_count"].mean()) if not filtered_df.empty and "passenger_count" in filtered_df.columns else 0
    max_pax = int(filtered_df["passenger_count"].max()) if not filtered_df.empty and "passenger_count" in filtered_df.columns else 0
    avg_occ = float(filtered_df["occupancy_percentage"].mean()) if not filtered_df.empty and "occupancy_percentage" in filtered_df.columns else 0.0

    with c1:
        st.markdown(render_kpi_card("Filtered Records", f"{total_records:,}", "15-minute readings", "accent"), unsafe_allow_html=True)
    with c2:
        st.markdown(render_kpi_card("Mean Passenger Load", f"{avg_pax:,} pax", "Per 15-min interval", "nominal"), unsafe_allow_html=True)
    with c3:
        st.markdown(render_kpi_card("Peak Recorded Load", f"{max_pax:,} pax", "Historical maximum", "warning" if max_pax > 1500 else "nominal"), unsafe_allow_html=True)
    with c4:
        st.markdown(render_kpi_card("Mean Occupancy", f"{avg_occ:.1f}%", "Across observation window", "nominal"), unsafe_allow_html=True)

    st.write("")

    # Visualizations: Hourly Diurnal Profile & Weekly Load Distribution
    col_hourly, col_weekly = st.columns([1.5, 1.0])
    defaults = get_plotly_layout_defaults()

    with col_hourly:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Diurnal Passenger Flow Profile (24-Hour Cycle)")

        if not filtered_df.empty and "passenger_count" in filtered_df.columns:
            hourly_agg = filtered_df.groupby("hour")["passenger_count"].agg(["mean", "max"]).reset_index()

            fig_hr = go.Figure()
            fig_hr.add_trace(go.Scatter(
                x=hourly_agg["hour"],
                y=hourly_agg["mean"],
                mode="lines+markers",
                line=dict(color="#00A3FF", width=2.5),
                marker=dict(size=6),
                name="Average Passengers"
            ))
            fig_hr.add_trace(go.Scatter(
                x=hourly_agg["hour"],
                y=hourly_agg["max"],
                mode="lines",
                line=dict(color="#EF4444", width=1.5, dash="dash"),
                name="Peak Record"
            ))

            layout_hr = defaults.copy()
            layout_hr["xaxis"] = dict(range=[0, 23], dtick=2, gridcolor="#182535", title="Hour of Day (24h)")
            layout_hr["yaxis"] = dict(gridcolor="#182535", title="Passenger Count")
            layout_hr["height"] = 320
            layout_hr["legend"] = dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5, font=dict(size=11))
            fig_hr.update_layout(**layout_hr)

            st.plotly_chart(fig_hr, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_weekly:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Day-of-Week Load Profile")

        if not filtered_df.empty and "passenger_count" in filtered_df.columns:
            days_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            weekly_agg = filtered_df.groupby("dayofweek")["passenger_count"].mean().reindex(days_order).dropna().reset_index()

            fig_wk = px.bar(
                weekly_agg,
                x="dayofweek",
                y="passenger_count",
                color="passenger_count",
                color_continuous_scale=[[0, THEME_GREEN], [0.65, THEME_AMBER], [1.0, THEME_RED]],
                labels={"dayofweek": "Day", "passenger_count": "Avg Pax"}
            )
            layout_wk = defaults.copy()
            layout_wk["height"] = 320
            layout_wk["coloraxis_showscale"] = False
            layout_wk["xaxis"] = dict(gridcolor="#182535")
            layout_wk["yaxis"] = dict(gridcolor="#182535", title="Avg Passengers")
            fig_wk.update_layout(**layout_wk)

            st.plotly_chart(fig_wk, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Data Export Drawer
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Export Filtered Observations")
    c_csv, c_info = st.columns([1, 3])
    with c_csv:
        csv_bytes = filtered_df.head(5000).to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download CSV (Sample)",
            data=csv_bytes,
            file_name="transitpulse_filtered_observations.csv",
            mime="text/csv",
            use_container_width=True
        )
    with c_info:
        st.caption(f"Exports first 5,000 matching records formatted for statistical and transit engineering analysis.")
    st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    from frontend.streamlit_app import run_app
    run_app(target_page="Historical Analytics")
