"""
TransitPulse - Station Digital Twin (Signature Operations Feature)
Interactive 2D virtual metro station simulating commuter kinematics, platform loads,
Fruin Level-of-Service (LoS) density heatmaps, bottleneck hotspots, and NFPA 130 evacuation drills.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from frontend.styles.theme import (
    get_plotly_layout_defaults, THEME_GREEN, THEME_AMBER, THEME_ORANGE, THEME_RED,
    THEME_ACCENT, THEME_BORDER, THEME_SURFACE
)
from frontend.components.brand import render_page_header
from frontend.components.metrics import render_data_provenance_badge, render_status_pill
from ml.simulation.digital_twin_engine import (
    StationDigitalTwinSimulation, ZONES_METADATA, EMERGENCY_EXITS,
    STATION_WIDTH, STATION_HEIGHT
)


def get_or_create_twin(station_id: str, capacity: int) -> StationDigitalTwinSimulation:
    """Maintains simulation state across Streamlit reruns."""
    session_key = f"twin_sim_{station_id}"
    if session_key not in st.session_state:
        st.session_state[session_key] = StationDigitalTwinSimulation(
            station_id=station_id,
            station_capacity=capacity
        )
    return st.session_state[session_key]


def render_digital_twin_page(api_client, user_role: str = "operator"):
    """Renders the signature Station Digital Twin page."""
    st.markdown(
        render_page_header(
            title="Station Digital Twin",
            subtitle="2D microscopic commuter kinematics, dynamic Fruin LoS density contours, and spatial bottleneck analysis",
            category="SIMULATION & PLANNING",
            status_pill="SIMULATION ACTIVE"
        ),
        unsafe_allow_html=True
    )

    stations = api_client.get_stations() or []
    if not stations:
        st.warning("No station records available to initialize Digital Twin.")
        return

    station_names = {s.get("name", s.get("station_id", "")): s["station_id"] for s in stations}
    station_caps = {s["station_id"]: s.get("capacity", 1500) for s in stations}

    # Simulation Disclaimers & Provenance Header
    st.markdown(
        '<div style="display: flex; justify-content: space-between; align-items: center; background: #0F1722; border: 1px solid #1E2C3D; border-radius: 6px; padding: 7px 14px; margin-bottom: 14px; font-size: 11px;">'
        f'<div style="display: flex; align-items: center; gap: 8px;">{render_data_provenance_badge("simulation")}<span style="color: #8DA5C0;">Simulated concourse envelope · Not a physical facility replica.</span></div>'
        '<div style="color: #F59E0B; font-weight: 600;">⚠ Evacuation estimates are experimental benchmarks (NFPA 130 proxy)</div>'
        '</div>',
        unsafe_allow_html=True
    )

    # Control Bar
    st.markdown('<div class="tp-section">', unsafe_allow_html=True)
    c_stn, c_mode, c_speed, c_action = st.columns([1.3, 1.2, 1.0, 1.1])

    with c_stn:
        chosen_stn_name = st.selectbox("Monitored Transit Station:", list(station_names.keys()), index=0)
        sid = station_names[chosen_stn_name]
        capacity = station_caps[sid]

    with c_mode:
        sim_mode = st.selectbox(
            "Operating Regime:",
            ["Standard Commute (Nominal)", "Commute Surge Peak", "Emergency Evacuation Drill"]
        )

    with c_speed:
        sim_speed = st.select_slider(
            "Simulation Pace:",
            options=["0.5x", "1.0x", "2.0x", "4.0x"],
            value="1.0x"
        )

    twin = get_or_create_twin(sid, capacity)

    with c_action:
        st.write("")
        b_step, b_reset = st.columns(2)
        with b_step:
            step_btn = st.button("Step Flow", type="primary", use_container_width=True)
        with b_reset:
            reset_btn = st.button("Reset", use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # Handle action states
    if reset_btn:
        twin.reset()
        st.rerun()

    spawn_mult = 1.0
    if "Surge" in sim_mode:
        spawn_mult = 2.0
    elif "Evacuation" in sim_mode:
        if not twin.evacuation_mode:
            twin.trigger_evacuation()

    # Step simulation if requested
    if step_btn:
        speed_factor = float(sim_speed.replace("x", ""))
        steps_to_run = max(1, int(speed_factor * 2))
        for _ in range(steps_to_run):
            twin.step(spawn_multiplier=spawn_mult)

    metrics = twin.get_state_metrics()
    agents_df = twin.get_agent_positions()
    total_active = metrics["total_active_agents"]
    p1_pax = metrics["platform_1_count"]
    p2_pax = metrics["platform_2_count"]
    concourse_pax = metrics["concourse_count"]

    # Central Visual Workspace: 2D Blueprint Floor Plan + Side Inspection Panel
    col_map, col_inspector = st.columns([2.0, 1.0])

    with col_map:
        st.markdown(
            '<div class="tp-section">'
            '<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">'
            '<h3 style="margin: 0; font-size: 16px;">Concourse & Platform Floor Plan</h3>'
            '<span style="font-size: 11px; color: #8DA5C0; font-family: monospace;">SCALE: 100m x 80m · DUAL PLATFORM</span>'
            '</div>',
            unsafe_allow_html=True
        )

        fig = go.Figure()

        # Architectural Blueprint Zones
        fig.add_shape(type="rect", x0=0, y0=26, x1=24, y1=54, fillcolor="#0D1622", line=dict(color="#1E2C3D", width=2))
        fig.add_shape(type="rect", x0=25, y0=40, x1=29, y1=54, fillcolor="#102030", line=dict(color="#00A3FF", width=2))
        fig.add_shape(type="rect", x0=25, y0=26, x1=29, y1=38, fillcolor="#102030", line=dict(color="#8B5CF6", width=2))
        fig.add_shape(type="rect", x0=31, y0=16, x1=70, y1=64, fillcolor="#0B131E", line=dict(color="#1E2C3D", width=2))
        fig.add_shape(type="rect", x0=72, y0=48, x1=86, y1=58, fillcolor="#162232", line=dict(color="#F59E0B", width=1.5, dash="dot"))
        fig.add_shape(type="rect", x0=72, y0=22, x1=86, y1=32, fillcolor="#162232", line=dict(color="#F59E0B", width=1.5, dash="dot"))
        fig.add_shape(type="rect", x0=88, y0=46, x1=138, y1=68, fillcolor="#0F1B2B", line=dict(color="#10B981", width=2))
        fig.add_shape(type="line", x0=88, y0=68, x1=138, y1=68, line=dict(color="#F59E0B", width=2, dash="dash"))
        fig.add_shape(type="rect", x0=88, y0=69, x1=138, y1=76, fillcolor="#070D14", line=dict(color="#334155", width=1.5))
        fig.add_shape(type="rect", x0=88, y0=12, x1=138, y1=34, fillcolor="#0F1B2B", line=dict(color="#10B981", width=2))
        fig.add_shape(type="line", x0=88, y0=12, x1=138, y1=12, line=dict(color="#F59E0B", width=2, dash="dash"))
        fig.add_shape(type="rect", x0=88, y0=4, x1=138, y1=11, fillcolor="#070D14", line=dict(color="#334155", width=1.5))

        # Architectural Zone Labels
        fig.add_annotation(x=12, y=40, text="MEZZANINE ENTRANCE", showarrow=False, font=dict(color="#647B96", size=8.5, family="monospace"))
        fig.add_annotation(x=27, y=56, text="INBOUND GATES", showarrow=False, font=dict(color="#00A3FF", size=8, family="monospace"))
        fig.add_annotation(x=27, y=22, text="OUTBOUND GATES", showarrow=False, font=dict(color="#8B5CF6", size=8, family="monospace"))
        fig.add_annotation(x=50, y=40, text="CENTRAL CONCOURSE", showarrow=False, font=dict(color="#647B96", size=11, family="monospace"))
        fig.add_annotation(x=79, y=53, text="ESCALATOR 1", showarrow=False, font=dict(color="#F59E0B", size=8, family="monospace"))
        fig.add_annotation(x=79, y=27, text="ESCALATOR 2", showarrow=False, font=dict(color="#F59E0B", size=8, family="monospace"))
        fig.add_annotation(x=113, y=57, text="PLATFORM 1 // NORTHBOUND", showarrow=False, font=dict(color="#10B981", size=10, family="monospace"))
        fig.add_annotation(x=113, y=23, text="PLATFORM 2 // SOUTHBOUND", showarrow=False, font=dict(color="#10B981", size=10, family="monospace"))

        # Density Heatmap Contours
        x_edges, y_edges, smoothed_density = twin.get_density_matrix()
        fig.add_trace(go.Contour(
            x=x_edges,
            y=y_edges,
            z=smoothed_density,
            colorscale=[
                [0.0, "rgba(16, 185, 129, 0.0)"],
                [0.25, "rgba(16, 185, 129, 0.22)"],
                [0.55, "rgba(245, 158, 11, 0.35)"],
                [0.75, "rgba(249, 115, 22, 0.50)"],
                [1.0, "rgba(239, 68, 68, 0.75)"]
            ],
            showscale=False,
            contours=dict(coloring="fill", showlines=False),
            hoverinfo="skip"
        ))

        # Emergency Exits
        for ex in EMERGENCY_EXITS:
            fig.add_trace(go.Scatter(
                x=[ex["x"]],
                y=[ex["y"]],
                mode="markers+text",
                marker=dict(symbol="star", size=12, color="#10B981", line=dict(color="#FFFFFF", width=1.5)),
                text=[f"EXIT {ex['name']}"],
                textposition="top center",
                textfont=dict(color="#10B981", size=8.5, family="monospace"),
                name="Emergency Egress Door",
                hovertext=f"Exit {ex['name']} | Egress: {int(ex['width_m'] * 78)} pax/min",
                showlegend=False
            ))

        # Commuter Agent Particles
        if not agents_df.empty:
            if twin.evacuation_mode:
                agent_colors = "#EF4444"
            else:
                agent_colors = [
                    "#10B981" if s == "PLATFORM_WAIT" else ("#00A3FF" if s == "ENTERING" else "#F59E0B")
                    for s in agents_df["state"]
                ]

            fig.add_trace(go.Scatter(
                x=agents_df["x"],
                y=agents_df["y"],
                mode="markers",
                marker=dict(
                    size=6,
                    color=agent_colors,
                    opacity=0.88,
                    line=dict(color="#FFFFFF", width=0.4)
                ),
                name="Commuters",
                hoverinfo="text",
                hovertext=[
                    f"Agent #{i}<br>State: {row['state']}<br>Speed: {row['speed']:.2f} m/s<br>Target: {row['target_platform']}"
                    for i, row in agents_df.iterrows()
                ]
            ))

        # Hotspots
        for hs in metrics["hotspots"]:
            fig.add_trace(go.Scatter(
                x=[hs["x"]],
                y=[hs["y"]],
                mode="markers+text",
                marker=dict(
                    symbol="circle-open",
                    size=22,
                    color="#EF4444",
                    line=dict(color="#EF4444", width=2.5)
                ),
                text=[f"HOTSPOT: {hs['location']}"],
                textposition="top center",
                textfont=dict(color="#EF4444", size=8, family="monospace"),
                showlegend=False,
                hovertext=f"Hotspot: {hs['location']}<br>Density: {hs['density']} pax/m²"
            ))

        defaults = get_plotly_layout_defaults()
        layout_dict = defaults.copy()
        layout_dict["xaxis"] = dict(range=[0, STATION_WIDTH], showgrid=False, zeroline=False, visible=False)
        layout_dict["yaxis"] = dict(range=[0, STATION_HEIGHT], showgrid=False, zeroline=False, visible=False, scaleanchor="x")
        layout_dict["margin"] = dict(l=8, r=8, t=8, b=8)
        layout_dict["height"] = 460
        fig.update_layout(**layout_dict)

        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_inspector:
        st.markdown(
            '<div class="tp-section">'
            '<h3 style="margin-top: 0; font-size: 16px;">Zone Inspection Panel</h3>',
            unsafe_allow_html=True
        )

        zone_options = [
            "Platform 1 (Northbound)",
            "Platform 2 (Southbound)",
            "Central Concourse",
            "Turnstile Inbound Gates",
            "Turnstile Outbound Gates",
            "Mezzanine Hall"
        ]
        inspected_zone = st.selectbox("Inspect Zone Metrics:", zone_options, index=0)

        # Compute zone-specific statistics
        if "Platform 1" in inspected_zone:
            z_pax = p1_pax
            z_area = 50 * 22
            z_density = round(z_pax / max(1, z_area), 2)
            z_los = "LoS A (Free Flow)" if z_density < 0.3 else ("LoS B" if z_density < 0.5 else ("LoS C" if z_density < 0.7 else ("LoS D" if z_density < 1.0 else "LoS E/F (Severe)")))
            z_cap = capacity // 3
        elif "Platform 2" in inspected_zone:
            z_pax = p2_pax
            z_area = 50 * 22
            z_density = round(z_pax / max(1, z_area), 2)
            z_los = "LoS A (Free Flow)" if z_density < 0.3 else ("LoS B" if z_density < 0.5 else ("LoS C" if z_density < 0.7 else ("LoS D" if z_density < 1.0 else "LoS E/F (Severe)")))
            z_cap = capacity // 3
        elif "Central Concourse" in inspected_zone:
            z_pax = concourse_pax
            z_area = 39 * 48
            z_density = round(z_pax / max(1, z_area), 2)
            z_los = "LoS A (Free Flow)" if z_density < 0.25 else "LoS B/C"
            z_cap = capacity // 2
        else:
            z_pax = max(0, total_active - p1_pax - p2_pax - concourse_pax)
            z_area = 400
            z_density = round(z_pax / max(1, z_area), 2)
            z_los = "LoS B (Nominal)"
            z_cap = 250

        st.markdown(
            '<div style="background: #131E2D; border: 1px solid #1E2C3D; border-radius: 6px; padding: 12px; margin-top: 6px;">'
            '<div style="display: flex; justify-content: space-between; align-items: center;">'
            f'<strong style="color: #FFFFFF; font-size: 13.5px;">{inspected_zone}</strong>'
            '<span style="color: #00A3FF; font-family: monospace; font-size: 11px;">ACTIVE ZONE</span>'
            '</div>'
            '<hr style="margin: 8px 0; border-color: #1E2C3D;">'
            '<div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 12px;">'
            f'<div><span style="color: #647B96;">Agents in Zone:</span> <strong style="color: #FFFFFF;">{z_pax} pax</strong></div>'
            f'<div><span style="color: #647B96;">Zone Capacity:</span> <strong style="color: #FFFFFF;">{z_cap} pax</strong></div>'
            f'<div><span style="color: #647B96;">Spatial Density:</span> <strong style="color: #FFFFFF;">{z_density} pax/m²</strong></div>'
            f'<div><span style="color: #647B96;">Fruin LoS:</span> <strong style="color: #10B981;">{z_los}</strong></div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown("<hr style='margin: 12px 0;'>", unsafe_allow_html=True)
        st.markdown("<h4 style='font-size: 13.5px; margin: 0 0 6px 0;'>Bottleneck Hotspot Register</h4>", unsafe_allow_html=True)

        if metrics["hotspots"]:
            for hs in metrics["hotspots"]:
                badge_col = THEME_RED if hs["risk"] == "Critical" else THEME_AMBER
                st.markdown(
                    f'<div style="background: #131E2D; border-left: 3px solid {badge_col}; padding: 8px 10px; border-radius: 4px; margin-bottom: 6px; font-size: 11.5px;">'
                    f'<strong style="color: #FFFFFF;">{hs["location"]}</strong>'
                    f'<div style="color: #8DA5C0; margin-top: 2px;">Density: <strong>{hs["density"]} pax/m²</strong> · Risk: <span style="color: {badge_col};">{hs["risk"]}</span></div>'
                    '</div>',
                    unsafe_allow_html=True
                )
        else:
            st.markdown(
                '<div style="background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.25); border-radius: 4px; padding: 10px; text-align: center; font-size: 12px; color: #10B981;">'
                'Free-Flowing Corridors // No Hotspots'
                '</div>',
                unsafe_allow_html=True
            )

        # Evacuation Drill Metrics if active
        if twin.evacuation_mode:
            st.markdown("<hr style='margin: 12px 0;'>", unsafe_allow_html=True)
            st.markdown("<h4 style='font-size: 13.5px; margin: 0 0 6px 0; color: #EF4444;'>Evacuation Drill Monitor</h4>", unsafe_allow_html=True)
            clear_time = f"{twin.evacuation_clearance_time_sec}s" if twin.evacuation_clearance_time_sec else "Drill In Progress..."
            st.markdown(
                f'<div style="background: rgba(239, 68, 68, 0.10); border: 1px solid #EF4444; border-radius: 4px; padding: 10px; font-size: 12px;">'
                f'<div>Clearance Time: <strong style="color: #EF4444;">{clear_time}</strong></div>'
                f'<div style="margin-top: 4px;">Evacuated: <strong>{metrics["evacuated_count"]} pax</strong></div>'
                f'<div style="margin-top: 4px;">Remaining: <strong>{total_active} pax</strong></div>'
                '</div>',
                unsafe_allow_html=True
            )

        st.markdown('</div>', unsafe_allow_html=True)

    # Documented Theoretical Framework & Simplified Assumptions
    st.markdown('<div class="tp-section">', unsafe_allow_html=True)
    st.markdown("### Simulation Engineering Methodology & Simplified Assumptions")

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown(r"""
            **1. Pedestrian Kinematics & Fruin Speed Decay:**
            - **Unimpeded Velocity:** Free-flow walking velocity is calibrated at $v_0 = 1.25\text{ m/s}$.
            - **Density-Dependent Deceleration:** Agent velocity decays as local crowd density accumulates:
              $$v(D) = v_0 \times \max\left(0.15,\, 1.0 - \frac{D}{D_{jam}}\right)$$
              where jam density $D_{jam} = 3.0\text{ pax/m}^2$.
            - **Turnstile Flow Capacities:** Inbound turnstiles process at $28\text{ pax/min/gate}$; Exit gates process at $35\text{ pax/min/gate}$.
        """)
    with col_m2:
        st.markdown(r"""
            **2. Emergency Evacuation (NFPA 130 Fixed Guideway Egress Proxy):**
            - **Nearest-Exit Vector Routing:** Commuters calculate Euclidean vectors to the nearest unobstructed egress door.
            - **Discharge Bottleneck:** Physical exit flow is governed by the NFPA 130 boundary proxy of $1.3\text{ persons per meter width per second}$ ($78\text{ pax/min/meter}$).
            - **Clearance Time ($T_{clear}$):** Defined as the elapsed interval from alarm broadcast until zero active occupants remain inside the station concourse envelope.
        """)
    st.markdown('</div>', unsafe_allow_html=True)
