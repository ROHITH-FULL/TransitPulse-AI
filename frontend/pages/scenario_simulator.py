"""
TransitPulse - Scenario Simulator
Professional contingency planning workspace modeling operational disruptions,
extreme surges, Little's Law queue accumulation, and network cascade propagation.
"""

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
from ml.simulation.scenario_engine import SCENARIO_PROFILES


def render_scenario_simulator_page(api_client, user_role: str = "operator"):
    """Renders the Scenario Simulator page."""
    st.markdown(
        render_page_header(
            title="Scenario Simulator",
            subtitle="Contingency stress testing, queue accumulation modeling, and network cascade propagation",
            category="SIMULATION & PLANNING",
            status_pill="STRESS TESTING"
        ),
        unsafe_allow_html=True
    )

    stations = api_client.get_stations() or []
    if not stations:
        st.warning("No station telemetry records available.")
        return

    station_names = {s.get("name", s.get("station_id", "")): s["station_id"] for s in stations}

    # Provenance Header
    st.markdown(
        '<div style="display: flex; justify-content: space-between; align-items: center; background: #0F1722; border: 1px solid #1E2C3D; border-radius: 6px; padding: 7px 14px; margin-bottom: 14px; font-size: 11px;">'
        f'<div style="display: flex; align-items: center; gap: 8px;">{render_data_provenance_badge("ml")}<span style="color: #647B96;">+</span>{render_data_provenance_badge("simulation")}<span style="color: #8DA5C0;">ML baseline unshocked demand + fluid queue disruption dynamics.</span></div>'
        '<div style="color: #647B96; font-family: monospace;">7 CONTINGENCY PROFILES</div>'
        '</div>',
        unsafe_allow_html=True
    )

    # 7-Step Interactive Workflow Controls
    st.markdown('<div class="tp-section">', unsafe_allow_html=True)
    st.markdown("### Contingency Shock Parameters")

    c1, c2, c2b, c3, c4 = st.columns([1.1, 1.3, 1.2, 0.9, 0.9])

    with c1:
        target_name = st.selectbox("1. Target Station:", list(station_names.keys()), index=0)
        sid = station_names[target_name]

    with c2:
        scenario_options = {
            f"{v['name']} ({v['category']})": k
            for k, v in SCENARIO_PROFILES.items()
        }
        chosen_label = st.selectbox("2. Primary Shock:", list(scenario_options.keys()), index=0)
        scenario_key = scenario_options[chosen_label]

    with c2b:
        sec_options = {"None (Single Shock)": None}
        sec_options.update({f"{v['name']}": k for k, v in SCENARIO_PROFILES.items() if k != scenario_key})
        chosen_sec = st.selectbox("3. Compounding Shock:", list(sec_options.keys()), index=0)
        sec_key = sec_options[chosen_sec]

    with c3:
        intensity_mult = st.slider(
            "4. Intensity:",
            min_value=0.5,
            max_value=2.5,
            value=1.0,
            step=0.1,
            help="Scales passenger arrival surge relative to default scenario profile."
        )

    with c4:
        duration_val = st.slider(
            "5. Duration (m):",
            min_value=15,
            max_value=180,
            value=60,
            step=15,
            help="Active operational disruption window in minutes."
        )

    st.markdown('</div>', unsafe_allow_html=True)

    # Execute simulation via client
    with st.spinner("Computing ML baseline forecast, Monte Carlo bounds, and queue dynamics..."):
        sim_res = api_client.run_scenario_simulation(
            station_id=sid,
            scenario_key=scenario_key,
            intensity=intensity_mult,
            duration_min=duration_val,
            secondary_scenario_key=sec_key,
        )

    # Comparative Impact Summary KPIs (Before vs After)
    st.markdown('<div class="tp-section">', unsafe_allow_html=True)
    st.markdown("### Scenario Impact Summary: ML Baseline vs Simulated Shock")

    k1, k2, k3, k4 = st.columns(4)

    base_peak_occ = sim_res.get("baseline_peak_occ", 50.0)
    scen_peak_occ = sim_res.get("scenario_peak_occ", 60.0)
    occ_diff = scen_peak_occ - base_peak_occ
    max_wait = sim_res.get("peak_wait_time_min", 2.5)
    risk_sev = sim_res.get("max_risk_severity", "Moderate")

    with k1:
        st.markdown(
            render_kpi_card(
                label="Baseline Peak Load",
                value=f"{base_peak_occ:.1f}%",
                note=f"Peak: {sim_res.get('baseline_peak_pax', 0):,} pax (XGBoost ML)",
                status="accent"
            ),
            unsafe_allow_html=True
        )

    with k2:
        diff_str = f"+{occ_diff:.1f}%" if occ_diff >= 0 else f"{occ_diff:.1f}%"
        status_peak = "alert" if scen_peak_occ >= 85 else ("warning" if scen_peak_occ >= 75 else "nominal")
        st.markdown(
            render_kpi_card(
                label="Simulated Peak Load",
                value=f"{scen_peak_occ:.1f}%",
                note=f"Peak: {sim_res.get('scenario_peak_pax', 0):,} pax",
                status=status_peak,
                delta=diff_str
            ),
            unsafe_allow_html=True
        )

    with k3:
        st.markdown(
            render_kpi_card(
                label="Max Waiting Time",
                value=f"{max_wait:.1f} min",
                note="Little's Law queue accumulation",
                status="alert" if max_wait > 8.0 else ("warning" if max_wait > 4.0 else "nominal")
            ),
            unsafe_allow_html=True
        )

    with k4:
        st.markdown(
            render_kpi_card(
                label="Risk Classification",
                value=risk_sev.upper(),
                note=f"Effective Cap: {sim_res.get('effective_capacity', 1500):,} pax",
                status="alert" if risk_sev in ["Critical", "High"] else "warning"
            ),
            unsafe_allow_html=True
        )

    st.markdown('</div>', unsafe_allow_html=True)

    # Visual Multi-Curve Timeline: ML Baseline vs Shock vs Mitigated
    st.markdown('<div class="tp-section">', unsafe_allow_html=True)
    st.markdown(
        '<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">'
        '<h3 style="margin: 0; font-size: 16px;">Occupancy Projection Timeline: Baseline vs Disrupted vs Mitigated</h3>'
        '<span style="font-size: 11px; color: #8DA5C0;">Multi-Horizon 0 to 90 min</span>'
        '</div>',
        unsafe_allow_html=True
    )

    timeline_data = sim_res.get("timeline", [])
    if timeline_data:
        df_tl = pd.DataFrame(timeline_data)
        defaults = get_plotly_layout_defaults()

        fig_tl = go.Figure()

        # 1. Baseline ML Forecast (Dashed Blue)
        fig_tl.add_trace(go.Scatter(
            x=df_tl["label"],
            y=df_tl["ml_baseline_occ"],
            mode="lines+markers",
            line=dict(color="#00A3FF", width=2, dash="dash"),
            marker=dict(size=6),
            name="ML Baseline Forecast (XGBoost)"
        ))

        # 1.5 Monte Carlo P10-P90 Uncertainty Band if present
        if "mc_p90_occ" in df_tl.columns and "mc_p10_occ" in df_tl.columns:
            fig_tl.add_trace(go.Scatter(
                x=list(df_tl["label"]) + list(df_tl["label"])[::-1],
                y=list(df_tl["mc_p90_occ"]) + list(df_tl["mc_p10_occ"])[::-1],
                fill="toself",
                fillcolor="rgba(239, 68, 68, 0.14)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Monte Carlo P10–P90 Uncertainty Band",
                hoverinfo="skip"
            ))

        # 2. Simulated Shock Curve (Solid Red/Orange)
        fig_tl.add_trace(go.Scatter(
            x=df_tl["label"],
            y=df_tl["scenario_occ"],
            mode="lines+markers",
            line=dict(color="#EF4444", width=3),
            marker=dict(size=7),
            name="Simulated Scenario Shock"
        ))

        # 3. Mitigated Curve (Solid Green)
        if "mitigated_occ" in df_tl.columns:
            fig_tl.add_trace(go.Scatter(
                x=df_tl["label"],
                y=df_tl["mitigated_occ"],
                mode="lines+markers",
                line=dict(color="#10B981", width=2.5),
                marker=dict(size=6),
                name="With Recommended Tactical Mitigation"
            ))

        fig_tl.add_hline(y=75.0, line_dash="dot", line_color="#F59E0B", annotation_text="Advisory Level (75%)", annotation_font_size=10)
        fig_tl.add_hline(y=85.0, line_dash="dot", line_color="#EF4444", annotation_text="Critical Level (85%)", annotation_font_size=10)

        layout_tl = defaults.copy()
        layout_tl["yaxis"] = dict(range=[20, 115], gridcolor="#182535", title="Concourse Occupancy %")
        layout_tl["height"] = 340
        layout_tl["margin"] = dict(l=10, r=10, t=10, b=60)
        layout_tl["legend"] = dict(orientation="h", yanchor="top", y=-0.30, xanchor="center", x=0.5, font=dict(size=10.5))
        fig_tl.update_layout(**layout_tl)

        st.plotly_chart(fig_tl, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # 3. Network Cascade Effects & Tactical Playbooks
    col_cas, col_play = st.columns([1.2, 1.0])

    with col_cas:
        st.markdown('<div class="tp-section">', unsafe_allow_html=True)
        st.markdown("### Network Cascade & Spillover Matrix")

        aff_stns = sim_res.get("affected_stations", [])
        if aff_stns:
            df_aff = pd.DataFrame(aff_stns)
            st.dataframe(df_aff, use_container_width=True, hide_index=True)
        else:
            st.markdown(
                '<div style="background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.25); border-radius: 4px; padding: 12px; font-size: 12.5px; color: #10B981;">'
                'Localized Shock: Disruption is absorbed within station buffer; negligible network spillover.'
                '</div>',
                unsafe_allow_html=True
            )
        st.markdown('</div>', unsafe_allow_html=True)

    with col_play:
        st.markdown('<div class="tp-section">', unsafe_allow_html=True)
        st.markdown("### Tactical Advisory Dispatch")

        advisories = sim_res.get("advisories", [])
        if advisories:
            for adv in advisories:
                pri = adv.get("priority", "ADVISORY")
                p_col = THEME_RED if pri == "CRITICAL" else THEME_AMBER
                st.markdown(
                    f'<div style="background: #131E2D; border-left: 3px solid {p_col}; padding: 10px 12px; border-radius: 4px; margin-bottom: 8px;">'
                    '<div style="display: flex; justify-content: space-between; font-size: 11px;">'
                    f'<span style="color: {p_col}; font-weight: 700;">{pri} · OBJ SCORE {adv.get("objective_score", 0.0):.2f}</span>'
                    f'<span style="color: #647B96;">{adv.get("category", "OPERATIONS")} | -{adv.get("wait_reduction_min", 0.0):.1f}m wait | Cost {adv.get("resource_cost_units", 1.0):.1f}</span>'
                    '</div>'
                    f'<div style="color: #FFFFFF; font-weight: 600; font-size: 13px; margin-top: 2px;">{adv.get("title", "Advisory")}</div>'
                    f'<div style="color: #8DA5C0; font-size: 12px; margin-top: 4px;">{adv.get("action", "")}</div>'
                    '</div>',
                    unsafe_allow_html=True
                )
                if user_role in ["operator", "admin"]:
                    c_act1, c_act2 = st.columns(2)
                    with c_act1:
                        if st.button("Authorize", key=f"sim_app_{adv.get('advisory_id', 'a')}", use_container_width=True):
                            api_client.action_advisory(adv.get("advisory_id", ""), action="approve", operator=user_role)
                            st.success("Mitigation authorized for dispatch.")
                    with c_act2:
                        if st.button("Decline", key=f"sim_rej_{adv.get('advisory_id', 'r')}", use_container_width=True):
                            api_client.action_advisory(adv.get("advisory_id", ""), action="reject", operator=user_role)
                            st.info("Mitigation declined by operator.")
        else:
            st.info("No immediate operational interventions required.")
        st.markdown('</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    from frontend.streamlit_app import run_app
    run_app(target_page="Scenario Simulator")
