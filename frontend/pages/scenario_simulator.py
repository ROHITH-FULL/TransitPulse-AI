"""
TransitPulse AI - Page 12: AI Scenario Simulator & What-If Stress Testing
Interactive contingency simulation modeling extreme weather shocks, festival surges,
headway delays, station closures, and tactical headway mitigations.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from frontend.styles.theme import (
    get_plotly_layout_defaults, THEME_GREEN, THEME_AMBER, THEME_RED, THEME_CYAN
)
from ml.simulation.scenario_engine import SCENARIO_PROFILES


def render_scenario_simulator_page(api_client, user_role: str = "operator"):
    """Renders the AI Scenario Simulator page."""
    st.markdown("""
        <div style="margin-bottom: 20px;">
            <div style="display: flex; align-items: center; gap: 10px;">
                <span class="header-badge" style="background: rgba(168, 85, 247, 0.15); color: #c084fc; border: 1px solid #c084fc;">
                    PREDICTIVE WHAT-IF ENGINE
                </span>
                <span style="color: #647b96; font-size: 13px;">Stress Testing, Commuter Divergence & Playbook Optimization</span>
            </div>
            <h2 style="margin: 6px 0 0 0;">AI Scenario Simulator</h2>
            <p style="color: #91a6bf; font-size: 14px; margin-top: 4px;">
                Inject operational disruptions and demand surges against trained ML baselines to observe network stress and evaluate tactical playbooks
            </p>
        </div>
    """, unsafe_allow_html=True)

    stations = api_client.get_stations()
    if not stations:
        st.warning("No station telemetry records available.")
        return

    station_names = {s.get("name", s.get("station_id", "")): s["station_id"] for s in stations}

    # Configuration Controls
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### 🎛️ Disruption & Stress Parameters")

    c1, c2, c3, c4 = st.columns([1.3, 1.4, 1.0, 1.0])

    with c1:
        target_name = st.selectbox("Target Simulation Station:", list(station_names.keys()), index=0)
        sid = station_names[target_name]

    with c2:
        scenario_options = {
            f"{v['name']} ({v['category']})": k
            for k, v in SCENARIO_PROFILES.items()
        }
        chosen_label = st.selectbox("Scenario Type:", list(scenario_options.keys()), index=0)
        scenario_key = scenario_options[chosen_label]

    with c3:
        intensity_mult = st.slider(
            "Surge Intensity Multiplier:",
            min_value=0.5,
            max_value=2.5,
            value=1.0,
            step=0.1,
            help="Scales passenger arrival surge relative to the default scenario profile."
        )

    with c4:
        duration_val = st.slider(
            "Disruption Duration (min):",
            min_value=15,
            max_value=180,
            value=60,
            step=15,
            help="Window of time during which the operational shock is actively applied."
        )

    st.markdown("</div>", unsafe_allow_html=True)

    # Execute simulation
    with st.spinner("Computing ML baseline forecast and executing scenario queueing dynamics..."):
        sim_res = api_client.run_scenario_simulation(
            station_id=sid,
            scenario_key=scenario_key,
            intensity=intensity_mult,
            duration_min=duration_val
        )

    # Top Comparative KPI Cards (Before vs After)
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Scenario Impact Summary: Baseline vs Simulated Shock")

    k1, k2, k3, k4 = st.columns(4)

    base_peak_occ = sim_res["baseline_peak_occ"]
    scen_peak_occ = sim_res["scenario_peak_occ"]
    occ_diff = scen_peak_occ - base_peak_occ

    with k1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">ML Baseline Peak Occupancy</div>
                <div class="metric-value" style="color: #38c99a;">{base_peak_occ:.1f}%</div>
                <div class="metric-note">Peak: {sim_res['baseline_peak_pax']:,} pax (Trained XGBoost)</div>
            </div>
        """, unsafe_allow_html=True)

    with k2:
        s_color = THEME_RED if scen_peak_occ >= 85 else (THEME_AMBER if scen_peak_occ >= 75 else THEME_GREEN)
        diff_str = f"+{occ_diff:.1f}%" if occ_diff >= 0 else f"{occ_diff:.1f}%"
        st.markdown(f"""
            <div class="metric-card" style="border-color: {s_color}66;">
                <div class="metric-label">Simulated Peak Occupancy</div>
                <div class="metric-value" style="color: {s_color};">{scen_peak_occ:.1f}% <span style="font-size: 14px;">({diff_str})</span></div>
                <div class="metric-note">Peak: {sim_res['scenario_peak_pax']:,} pax ({sim_res['scenario_name']})</div>
            </div>
        """, unsafe_allow_html=True)

    with k3:
        w_time = sim_res["peak_wait_time_min"]
        w_col = THEME_RED if w_time >= 10.0 else (THEME_AMBER if w_time >= 5.0 else THEME_GREEN)
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Peak Commuter Wait Time</div>
                <div class="metric-value" style="color: {w_col};">{w_time:.1f} <span style="font-size: 14px;">min</span></div>
                <div class="metric-note">Little's Law Fluid Queue Model</div>
            </div>
        """, unsafe_allow_html=True)

    with k4:
        risk_sev = sim_res["max_risk_severity"]
        r_col = THEME_RED if risk_sev == "Critical" else (THEME_AMBER if risk_sev in ["High", "Moderate"] else THEME_GREEN)
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Projected Network Risk</div>
                <div class="metric-value" style="color: {r_col};">{risk_sev.upper()}</div>
                <div class="metric-note">Design Limit: {sim_res['effective_capacity']:,} pax</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")

    # Timeline Visualization
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Congestion Timeline: ML Baseline vs Simulated Stress vs Mitigated Trajectory")
    st.caption("Chronological 90-minute projection explicitly distinguishing machine learning baseline predictions from simulated scenario impacts.")

    tl = sim_res["timeline"]
    df_tl = pd.DataFrame(tl)

    fig = go.Figure()

    # 1. Alert Threshold Line (85%)
    fig.add_hline(
        y=85.0,
        line_dash="dash",
        line_color="#ef647b",
        annotation_text="Critical Threshold (85% Safety Ceiling)",
        annotation_position="top right"
    )

    # 2. ML Baseline Forecast
    fig.add_trace(go.Scatter(
        x=df_tl["label"],
        y=df_tl["ml_baseline_occ"],
        mode="lines+markers",
        name="ML Baseline Forecast (Trained XGBoost v2.0)",
        line=dict(color=THEME_CYAN, width=3),
        marker=dict(size=8, color="#ffffff", line=dict(color=THEME_CYAN, width=2)),
        hoverinfo="text",
        hovertext=[f"Baseline: {p:.1f}% ({pax} pax)" for p, pax in zip(df_tl["ml_baseline_occ"], df_tl["ml_baseline_pax"])]
    ))

    # 3. Simulated Scenario Shock
    fig.add_trace(go.Scatter(
        x=df_tl["label"],
        y=df_tl["scenario_occ"],
        mode="lines+markers",
        name=f"Simulated Shock: {sim_res['scenario_name']} (What-If Micro-Sim)",
        line=dict(color="#ef647b", width=3, dash="dash"),
        marker=dict(size=9, color="#ef647b", symbol="diamond"),
        fill="tonexty",
        fillcolor="rgba(239, 100, 123, 0.12)",
        hoverinfo="text",
        hovertext=[f"Shock: {p:.1f}% ({pax} pax)<br>Wait: {w:.1f}m" for p, pax, w in zip(df_tl["scenario_occ"], df_tl["scenario_pax"], df_tl["estimated_wait_time_min"])]
    ))

    # 4. Mitigated Action Trajectory
    fig.add_trace(go.Scatter(
        x=df_tl["label"],
        y=df_tl["mitigated_occ"],
        mode="lines+markers",
        name="Mitigated Trajectory (Extra Services + Ingress Metering)",
        line=dict(color="#38c99a", width=2.5, dash="dot"),
        marker=dict(size=6, color="#38c99a"),
        hoverinfo="text",
        hovertext=[f"Mitigated: {p:.1f}% ({pax} pax)" for p, pax in zip(df_tl["mitigated_occ"], df_tl["mitigated_pax"])]
    ))

    defaults = get_plotly_layout_defaults()
    layout_dict = defaults.copy()
    layout_dict["yaxis"] = dict(range=[0, max(115.0, scen_peak_occ + 10.0)], gridcolor="#1e324a")
    fig.update_layout(
        **layout_dict,
        height=380,
        xaxis_title="Simulation Time Horizon",
        yaxis_title="Station Occupancy (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Row: Affected Adjacent Stations & Recommended Actions
    col_aff, col_act = st.columns([1.1, 1.2])

    with col_aff:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Network Cascade & Downstream Impact")
        st.caption("Commuter diversion and transfer surge propagating across topologically connected lines.")

        affected = sim_res.get("affected_stations", [])
        if affected:
            for aff in affected:
                st.markdown(f"""
                    <div style="background: #112033; border: 1px solid #1c324c; border-left: 3px solid #f1bd62; padding: 10px 14px; border-radius: 6px; margin-bottom: 8px;">
                        <div style="display: flex; justify-content: space-between;">
                            <strong style="color: #ffffff; font-size: 13.5px;">{aff['station_id']}</strong>
                            <span style="color: #f1bd62; font-weight: 700; font-size: 11px;">{aff['status']}</span>
                        </div>
                        <div style="color: #8da5c0; font-size: 12px; margin-top: 3px;">
                            Impact: <strong>{aff['impact_type']}</strong> (+{aff['surge_pax']} diverted commuters, {aff['surge_pct']}% transfer split)
                        </div>
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No significant network cascade detected on adjacent line nodes.")

        st.markdown("</div>", unsafe_allow_html=True)

    with col_act:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Operational Mitigation Playbooks (Decision Engine)")
        st.caption("AI-generated tactical directives with quantified crowd-relief rationales.")

        advisories = sim_res.get("advisories", [])
        if advisories:
            for adv in advisories:
                pri_col = THEME_RED if adv["priority"] == "CRITICAL" else (THEME_AMBER if adv["priority"] == "HIGH" else THEME_GREEN)
                st.markdown(f"""
                    <div style="background: #0f1c2d; border: 1px solid #1c3046; border-radius: 6px; padding: 12px 14px; margin-bottom: 10px;">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <span style="color: {pri_col}; font-weight: 700; font-size: 11px; text-transform: uppercase;">
                                ● {adv['category']} · {adv['priority']}
                            </span>
                            <span style="color: #647b96; font-size: 11px;">Status: {adv['status']}</span>
                        </div>
                        <div style="color: #ffffff; font-weight: 600; font-size: 13.5px; margin-top: 4px;">
                            {adv['title']}
                        </div>
                        <div style="color: #dce7f5; font-size: 12.5px; margin-top: 6px;">
                            <strong>Directive:</strong> {adv['action']}
                        </div>
                        <div style="color: #00d2ff; font-size: 12px; margin-top: 4px;">
                            <strong>Rationale:</strong> {adv['rationale']}
                        </div>
                        <div style="color: #38c99a; font-size: 11.5px; margin-top: 4px;">
                            <strong>Expected Impact:</strong> {adv['expected_impact']}
                        </div>
                    </div>
                """, unsafe_allow_html=True)

                if adv.get("requires_human_approval", True) and user_role in ["operator", "admin"]:
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("✅ Authorize Playbook", key=f"scen_app_{adv['advisory_id']}", use_container_width=True):
                            api_client.action_advisory(adv["advisory_id"], action="approve")
                            st.success(f"Playbook {adv['advisory_id']} Authorized!")
                    with b2:
                        if st.button("❌ Reject", key=f"scen_rej_{adv['advisory_id']}", use_container_width=True):
                            api_client.action_advisory(adv["advisory_id"], action="reject")
                            st.info("Playbook Rejected.")
        st.markdown("</div>", unsafe_allow_html=True)

    # Mathematical & Queueing Model Assumptions
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Queueing Delay & Conservation Assumptions")
    st.caption("Formal mathematical mechanics governing queue clearance and passenger conservation.")

    m1, m2 = st.columns(2)
    with m1:
        st.markdown(r"""
            **1. Passenger Conservation Law:**
            $$\frac{dN(t)}{dt} = \lambda_{in}(t) - \mu_{out}(t)$$
            - Where $\lambda_{in}(t)$ represents passenger arrival velocity into the station concourse.
            - Where $\mu_{out}(t) = \frac{\text{Train Pax Capacity}}{\text{Line Headway}}$ is train clearance throughput.
            - When $\lambda_{in} > \mu_{out}$, platform queue accumulates linearly at deficit rate $(\lambda_{in} - \mu_{out})$.
        """)
    with m2:
        st.markdown(r"""
            **2. Estimated Passenger Waiting Time (Little's Law Proxy):**
            $$W(t) = \frac{H}{2} + \max\left(0, \frac{N_{platform}(t) - C_{train}}{\mu_{out}}\right)$$
            - Where $H$ is train headway (normally 5.0 mins; random arrival wait $\frac{H}{2} = 2.5\text{ mins}$).
            - Excess queue backlog exceeding single-train design capacity ($C_{train} = 750\text{ pax}$) incurs multi-train clearance delay.
        """)
    st.markdown("</div>", unsafe_allow_html=True)
