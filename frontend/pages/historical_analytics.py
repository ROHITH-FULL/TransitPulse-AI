"""
TransitPulse AI - Page 6: Historical Analytics & Exploratory Data Analysis (EDA)
Multi-dimensional retrospective analytics across 90-day passenger observation window,
peak commute cycles, weather correlations, and downloadable datasets.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from frontend.styles.theme import get_plotly_layout_defaults, THEME_CYAN, THEME_GREEN, THEME_AMBER, THEME_RED


def render_historical_analytics_page():
    """Renders Historical Analytics & EDA page."""
    st.markdown("""
        <div style="margin-bottom: 18px;">
            <h2 style="margin: 0;">Historical Analytics & Exploratory Data Analysis</h2>
            <p style="color: #91a6bf; font-size: 14px; margin-top: 4px;">
                Empirical passenger patterns, commute surge profiles, weather sensitivity, and correlation matrices
            </p>
        </div>
    """, unsafe_allow_html=True)

    # Load cleaned dataset or sample
    data_path = "data/processed/historical_passenger_data_cleaned.csv"
    if not os.path.exists(data_path):
        data_path = "data/samples/sample_passenger_data.csv"

    if not os.path.exists(data_path):
        st.warning("Historical dataset not found. Please initialize data generator.")
        return

    df = pd.read_csv(data_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["dayofweek"] = df["timestamp"].dt.day_name()

    stations = sorted(df["station_name"].dropna().unique().tolist()) if "station_name" in df.columns else []

    # Filter Bar
    c_stn, c_weather, c_peak = st.columns([1.5, 1.0, 1.0])
    with c_stn:
        sel_station = st.selectbox("Filter Station:", ["All Stations"] + stations)
    with c_weather:
        weather_options = ["All Conditions"]
        if "weather_conditions" in df.columns:
            weather_options += sorted(df["weather_conditions"].dropna().unique().tolist())
        sel_weather = st.selectbox("Filter Weather:", weather_options)
    with c_peak:
        sel_peak = st.selectbox("Commute Window:", ["All Hours", "Peak Hours Only", "Off-Peak Only"])

    # Apply Filters
    filtered_df = df.copy()
    if sel_station != "All Stations" and "station_name" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["station_name"] == sel_station]
    if sel_weather != "All Conditions" and "weather_conditions" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["weather_conditions"] == sel_weather]
    if "is_peak_hour" in filtered_df.columns:
        if sel_peak == "Peak Hours Only":
            filtered_df = filtered_df[filtered_df["is_peak_hour"] == 1]
        elif sel_peak == "Off-Peak Only":
            filtered_df = filtered_df[filtered_df["is_peak_hour"] == 0]

    defaults = get_plotly_layout_defaults()

    # 1. Row: Hourly Trend & Day-of-Week Comparison
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Average Hourly Passenger Profile")
        hourly = filtered_df.groupby("hour")["passenger_count"].mean().reset_index()

        fig_hour = px.line(
            hourly,
            x="hour",
            y="passenger_count",
            markers=True,
            labels={"hour": "Hour of Day (0-23)", "passenger_count": "Avg Passenger Count"}
        )
        fig_hour.update_traces(line=dict(color=THEME_CYAN, width=3), marker=dict(size=6, color="#ffffff"))
        fig_hour.update_layout(**defaults, height=320)
        st.plotly_chart(fig_hour, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Weekday vs Weekend Occupancy")
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        dow_df = filtered_df.groupby("dayofweek")["occupancy_percentage"].mean().reindex(day_order).dropna().reset_index()

        fig_dow = px.bar(
            dow_df,
            x="dayofweek",
            y="occupancy_percentage",
            color="occupancy_percentage",
            color_continuous_scale=[[0, THEME_GREEN], [0.7, THEME_AMBER], [1.0, THEME_RED]],
            labels={"dayofweek": "Day", "occupancy_percentage": "Avg Occupancy (%)"}
        )
        fig_dow.update_layout(**defaults, height=320, coloraxis_showscale=False)
        st.plotly_chart(fig_dow, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # 2. Row: Correlation Heatmap & Weather Impact
    c3, c4 = st.columns(2)

    with c3:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Multi-Variable Feature Correlation")
        corr_cols = [
            "passenger_count", "occupancy_percentage", "passenger_entries",
            "passenger_exits", "temperature", "rainfall", "service_delay"
        ]
        valid_cols = [c for c in corr_cols if c in filtered_df.columns]
        corr_mat = filtered_df[valid_cols].corr().round(2)

        fig_corr = px.imshow(
            corr_mat,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Blues",
            labels=dict(color="Correlation")
        )
        fig_corr.update_layout(**defaults, height=330, coloraxis_showscale=False)
        st.plotly_chart(fig_corr, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c4:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Weather Sensitivity on Passenger Traffic")
        weather_avg = filtered_df.groupby("weather_conditions")["passenger_count"].mean().reset_index()

        fig_w = px.bar(
            weather_avg,
            x="weather_conditions",
            y="passenger_count",
            color="passenger_count",
            color_continuous_scale="Purples",
            labels={"weather_conditions": "Condition", "passenger_count": "Avg Passenger Count"}
        )
        fig_w.update_layout(**defaults, height=330, coloraxis_showscale=False)
        st.plotly_chart(fig_w, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # 3. Data Quality & Download
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Dataset Summary & CSV Export")
    st.markdown(f"**Total Records Analyzed:** {len(filtered_df):,} | **Date Range:** {filtered_df['timestamp'].min().strftime('%Y-%m-%d')} to {filtered_df['timestamp'].max().strftime('%Y-%m-%d')}")

    csv_data = filtered_df.head(2000).to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇ Download Cleaned Historical Dataset (CSV)",
        data=csv_data,
        file_name="transitpulse_cleaned_sample.csv",
        mime="text/csv"
    )
    st.markdown("</div>", unsafe_allow_html=True)
