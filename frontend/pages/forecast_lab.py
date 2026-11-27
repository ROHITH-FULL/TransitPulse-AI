"""
TransitPulse AI - Page 4: AI Forecast Lab
Leverages trained XGBoost & Random Forest regressors to predict multi-horizon crowd counts,
estimate early-warning threshold crossing times, and present model evaluation benchmarks.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta

from frontend.styles.theme import get_plotly_layout_defaults, THEME_GREEN, THEME_AMBER, THEME_RED, THEME_CYAN


def render_forecast_lab_page(api_client, threshold: float = 75.0):
    """Renders AI Predictive Forecast Lab."""
    st.markdown("""
        <div style="margin-bottom: 18px;">
            <h2 style="margin: 0;">AI Predictive Forecast Lab</h2>
            <p style="color: #91a6bf; font-size: 14px; margin-top: 4px;">
                Multi-horizon passenger projection (15 - 90 min) powered by trained Machine Learning models
            </p>
        </div>
    """, unsafe_allow_html=True)

    stations = api_client.get_stations()
    if not stations:
        st.warning("No station records available for forecasting.")
        return
    station_names = {s.get("name", s.get("station_id", "")): s["station_id"] for s in stations}
    station_caps = {s["station_id"]: s.get("capacity", 1000) for s in stations}

    # Controls Row
    c_stn, c_mod, c_hor = st.columns([1.2, 1.0, 1.2])
    with c_stn:
        stn_options = list(station_names.keys())
        chosen_name = st.selectbox("Forecast Target Station:", stn_options)
        sid = station_names[chosen_name]
        capacity = station_caps[sid]

    with c_mod:
        model_choice = st.selectbox(
            "Prediction Algorithm:",
            ["XGBoost Regressor (Recommended)", "Random Forest Regressor", "Baseline Persistence"]
        )
        mod_key = "xgboost" if "XGBoost" in model_choice else ("rf" if "Random Forest" in model_choice else "baseline")

    with c_hor:
        chosen_horizons = st.multiselect(
            "Evaluation Horizons (minutes):",
            [15, 30, 45, 60, 90],
            default=[15, 30, 45, 60, 90]
        )
        if not chosen_horizons:
            chosen_horizons = [15, 30, 60]

    # Run Prediction
    with st.spinner("Generating multi-horizon predictions with trained ML models..."):
        fc_result = api_client.get_forecast(
            station_id=sid,
            horizons=sorted(chosen_horizons),
            model_name=mod_key
        )

    if "error" in fc_result:
        st.error(fc_result["error"])
        return

    forecasts_dict = fc_result.get("forecasts", {})
    predictions = list(forecasts_dict.values())
    current_pax = fc_result.get("current_passenger_count", 100)
    current_occ = fc_result.get("current_occupancy_pct", 50.0)

    # Prediction KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Current Density</div>
                <div class="metric-value">{current_pax:,} <span style="font-size: 16px; color: #8da5c0;">({current_occ:.1f}%)</span></div>
                <div class="metric-note">Origin timestamp: Now</div>
            </div>
        """, unsafe_allow_html=True)

    # Next 30-min projection
    p30 = next((p for p in predictions if p["horizon_minutes"] == 30), predictions[0] if predictions else None)
    with k2:
        if p30:
            pax30 = p30["predicted_passenger_count"]
            occ30 = p30["predicted_occupancy_pct"]
            c_color = THEME_RED if occ30 >= 85 else (THEME_AMBER if occ30 >= 70 else THEME_GREEN)
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">+30 Min Projected</div>
                    <div class="metric-value" style="color: {c_color};">{pax30:,} <span style="font-size: 16px;">({occ30:.1f}%)</span></div>
                    <div class="metric-note">Risk: {p30['crowd_risk_level']}</div>
                </div>
            """, unsafe_allow_html=True)

    # Max projected horizon
    p_max = max(predictions, key=lambda x: x["predicted_passenger_count"]) if predictions else None
    with k3:
        if p_max:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Peak Projected Load</div>
                    <div class="metric-value" style="color: #ff8195;">{p_max['predicted_passenger_count']:,}</div>
                    <div class="metric-note">Expected at +{p_max['horizon_minutes']} min</div>
                </div>
            """, unsafe_allow_html=True)

    with k4:
        breach_min = fc_result.get("threshold_breach_expected_in_min")
        if breach_min is not None:
            st.markdown(f"""
                <div class="metric-card" style="border-color: #ef647b;">
                    <div class="metric-label">Threshold Warning</div>
                    <div class="metric-value" style="color: #ef647b;">+{breach_min} min</div>
                    <div class="metric-note">Breaches alert limit</div>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Threshold Warning</div>
                    <div class="metric-value" style="color: #38c99a;">Nominal</div>
                    <div class="metric-note">No breaches within 90 min</div>
                </div>
            """, unsafe_allow_html=True)

    st.write("")

    # Forecast Graph with Confidence Bands
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Passenger Trajectory & Multi-Horizon Projection")

    time_labels = ["Origin (0m)"] + [f"+{p['horizon_minutes']}m" for p in predictions]
    pax_values = [current_pax] + [p["predicted_passenger_count"] for p in predictions]
    lower_bounds = [current_pax] + [p["confidence_interval_95"]["lower"] for p in predictions]
    upper_bounds = [current_pax] + [p["confidence_interval_95"]["upper"] for p in predictions]

    fig = go.Figure()

    # Upper bound
    fig.add_trace(go.Scatter(
        x=time_labels,
        y=upper_bounds,
        mode="lines",
        line=dict(width=0),
        showlegend=False,
        hoverinfo="skip"
    ))
    # Lower bound with fill
    fig.add_trace(go.Scatter(
        x=time_labels,
        y=lower_bounds,
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        fillcolor="rgba(0, 210, 255, 0.12)",
        name="80% Forecast Confidence Band"
    ))
    # Predicted Mean
    fig.add_trace(go.Scatter(
        x=time_labels,
        y=pax_values,
        mode="lines+markers",
        line=dict(color=THEME_CYAN, width=3),
        marker=dict(size=8, color="#ffffff", line=dict(color=THEME_CYAN, width=2)),
        name=f"Predicted ({mod_key.upper()})"
    ))

    # Alert Threshold line (in passenger units)
    threshold_pax = int(capacity * (threshold / 100.0))
    fig.add_hline(
        y=threshold_pax,
        line_dash="dash",
        line_color="#ff8195",
        annotation_text=f"Alert Threshold ({threshold}% = {threshold_pax:,} pax)",
        annotation_position="bottom right"
    )

    defaults = get_plotly_layout_defaults()
    fig.update_layout(
        **defaults,
        height=380,
        xaxis_title="Forecast Horizon",
        yaxis_title="Passenger Count",
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Tabular Predictions & Recommendations
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Horizon Predictions & Tactical Dispatch Advisories")

    table_data = []
    now_dt = datetime.now()
    for p in predictions:
        target_t = (now_dt + timedelta(minutes=p['horizon_minutes'])).strftime("%H:%M")
        low = p['confidence_interval_95']['lower']
        up = p['confidence_interval_95']['upper']
        table_data.append({
            "Horizon": f"+{p['horizon_minutes']} min",
            "Target Time": target_t,
            "Predicted Count": f"{p['predicted_passenger_count']:,}",
            "Confidence Range": f"{low:,} - {up:,}",
            "Occupancy (%)": f"{p['predicted_occupancy_pct']:.1f}%",
            "Risk Tier": p["crowd_risk_level"],
            "Operational Advisory": p["recommended_action"]
        })
    st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)
