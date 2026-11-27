"""
TransitPulse AI - Page 11: AI Station Digital Twin
Interactive 2D virtual metro station simulating commuter kinematics, platform loads,
dynamic density heatmaps, bottleneck hotspots, and emergency evacuation drills.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from frontend.styles.theme import (
    get_plotly_layout_defaults, THEME_GREEN, THEME_AMBER, THEME_RED, THEME_CYAN
)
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
    """Renders the AI Station Digital Twin dashboard page."""
    st.markdown("""
        <div style="margin-bottom: 20px;">
            <div style="display: flex; align-items: center; gap: 10px;">
                <span class="header-badge" style="background: rgba(0, 210, 255, 0.15); color: #00d2ff; border: 1px solid #00d2ff;">
                    VIRTUAL TWIN · MICRO-SIMULATION
                </span>
                <span style="color: #647b96; font-size: 13px;">Spatial Concourse Dynamics & Hotspot Forecasting</span>
            </div>
            <h2 style="margin: 6px 0 0 0;">AI Station Digital Twin</h2>
            <p style="color: #91a6bf; font-size: 14px; margin-top: 4px;">
                2D spatial representation of station concourse, fare gates, escalators, and dual platforms with live agent movement
            </p>
        </div>
    """, unsafe_allow_html=True)

    stations = api_client.get_stations()
    if not stations:
        st.warning("No station records available to initialize Digital Twin.")
        return

    station_names = {s.get("name", s.get("station_id", "")): s["station_id"] for s in stations}
    station_caps = {s["station_id"]: s.get("capacity", 1500) for s in stations}

    # Control Bar
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    c_stn, c_mode, c_speed, c_action = st.columns([1.3, 1.2, 1.0, 1.1])

    with c_stn:
        chosen_stn_name = st.selectbox("Monitored Transit Station:", list(station_names.keys()), index=0)
        sid = station_names[chosen_stn_name]
        capacity = station_caps[sid]

    with c_mode:
        sim_mode = st.selectbox(
            "Operating Regime:",
            ["🟢 Standard Commute (Nominal)", "🟠 Commute Surge Peak", "🚨 Emergency Evacuation Drill"]
        )

    with c_speed:
        sim_speed = st.select_slider(
            "Simulation Pace:",
            options=["0.5x", "1.0x", "2.0x", "4.0x"],
            value="1.0x"
        )

    # Simulation engine instance
    twin = get_or_create_twin(sid, capacity)

    with c_action:
        st.write("")  # alignment
        b_step, b_reset = st.columns(2)
        with b_step:
            step_btn = st.button("▶ Step Flow", type="primary", use_container_width=True)
        with b_reset:
            reset_btn = st.button("🔄 Reset", use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)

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

    # Top KPI Metrics Row
    k1, k2, k3, k4, k5 = st.columns(5)
    total_active = metrics["total_active_agents"]
    p1_pax = metrics["platform_1_count"]
    p2_pax = metrics["platform_2_count"]
    concourse_pax = metrics["concourse_count"]

    with k1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Active Commuters (Twin)</div>
                <div class="metric-value" style="color: #00d2ff;">{total_active}</div>
                <div class="metric-note">Concourse particles</div>
            </div>
        """, unsafe_allow_html=True)

    with k2:
        p1_color = THEME_RED if p1_pax > 90 else (THEME_AMBER if p1_pax > 60 else THEME_GREEN)
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Platform 1 (North)</div>
                <div class="metric-value" style="color: {p1_color};">{p1_pax} <span style="font-size: 14px;">pax</span></div>
                <div class="metric-note">Track 1 Boarding Zone</div>
            </div>
        """, unsafe_allow_html=True)

    with k3:
        p2_color = THEME_RED if p2_pax > 90 else (THEME_AMBER if p2_pax > 60 else THEME_GREEN)
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Platform 2 (South)</div>
                <div class="metric-value" style="color: {p2_color};">{p2_pax} <span style="font-size: 14px;">pax</span></div>
                <div class="metric-note">Track 2 Boarding Zone</div>
            </div>
        """, unsafe_allow_html=True)

    with k4:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Central Concourse</div>
                <div class="metric-value">{concourse_pax} <span style="font-size: 14px;">pax</span></div>
                <div class="metric-note">Ticketing & Gate Dwell</div>
            </div>
        """, unsafe_allow_html=True)

    with k5:
        if twin.evacuation_mode:
            clear_time = f"{twin.evacuation_clearance_time_sec}s" if twin.evacuation_clearance_time_sec else "In Progress..."
            st.markdown(f"""
                <div class="metric-card" style="border-color: #ef647b;">
                    <div class="metric-label">Evac Clearance Clock</div>
                    <div class="metric-value" style="color: #ef647b;">{clear_time}</div>
                    <div class="metric-note">Evacuated: {metrics['evacuated_count']} pax</div>
                </div>
            """, unsafe_allow_html=True)
        else:
            hotspot_count = len(metrics["hotspots"])
            h_color = THEME_GREEN if hotspot_count == 0 else (THEME_AMBER if hotspot_count <= 2 else THEME_RED)
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Congestion Hotspots</div>
                    <div class="metric-value" style="color: {h_color};">{hotspot_count} <span style="font-size: 14px;">zones</span></div>
                    <div class="metric-note">Density &gt; 1.5 pax/m²</div>
                </div>
            """, unsafe_allow_html=True)

    st.write("")

    # Visualizations Row: Interactive Map + Congestion Heatmap
    col_map, col_intel = st.columns([2.0, 1.0])

    with col_map:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### 2D Interactive Concourse & Platform Floor Plan")
        st.caption("Live spatial passenger kinematics, Level-of-Service congestion contours, and emergency egress corridors.")

        fig = go.Figure()

        # 1. Architectural Zones Background Rectangles
        # Street Concourse
        fig.add_shape(type="rect", x0=0, y0=30, x1=22, y1=50, fillcolor="#121e2d", line=dict(color="#1f344d", width=2))
        # Turnstile bank entry
        fig.add_shape(type="rect", x0=24, y0=38, x1=28, y1=52, fillcolor="#162e44", line=dict(color="#00d2ff", width=2))
        # Turnstile bank exit
        fig.add_shape(type="rect", x0=24, y0=18, x1=28, y1=32, fillcolor="#162e44", line=dict(color="#a855f7", width=2))
        # Central concourse
        fig.add_shape(type="rect", x0=30, y0=15, x1=70, y1=65, fillcolor="#101c2b", line=dict(color="#213a56", width=2))
        # Escalators to P1
        fig.add_shape(type="rect", x0=72, y0=48, x1=85, y1=58, fillcolor="#1a2d42", line=dict(color="#f1bd62", width=1, dash="dot"))
        # Escalators to P2
        fig.add_shape(type="rect", x0=72, y0=22, x1=85, y1=32, fillcolor="#1a2d42", line=dict(color="#f1bd62", width=1, dash="dot"))
        # Platform 1
        fig.add_shape(type="rect", x0=88, y0=46, x1=138, y1=68, fillcolor="#0e1a26", line=dict(color="#38c99a", width=2))
        # Track 1
        fig.add_shape(type="rect", x0=88, y0=69, x1=138, y1=75, fillcolor="#070d14", line=dict(color="#ff8195", width=1))
        # Platform 2
        fig.add_shape(type="rect", x0=88, y0=12, x1=138, y1=34, fillcolor="#0e1a26", line=dict(color="#38c99a", width=2))
        # Track 2
        fig.add_shape(type="rect", x0=88, y0=5, x1=138, y1=11, fillcolor="#070d14", line=dict(color="#ff8195", width=1))

        # 2. Zone Text Annotations
        fig.add_annotation(x=11, y=40, text="Street Entrance", showarrow=False, font=dict(color="#7d95b0", size=10))
        fig.add_annotation(x=26, y=55, text="Inbound Gates", showarrow=False, font=dict(color="#00d2ff", size=9))
        fig.add_annotation(x=26, y=15, text="Outbound Gates", showarrow=False, font=dict(color="#a855f7", size=9))
        fig.add_annotation(x=50, y=40, text="Central Concourse", showarrow=False, font=dict(color="#647b96", size=13))
        fig.add_annotation(x=78, y=53, text="Escalator P1", showarrow=False, font=dict(color="#f1bd62", size=9))
        fig.add_annotation(x=78, y=27, text="Escalator P2", showarrow=False, font=dict(color="#f1bd62", size=9))
        fig.add_annotation(x=113, y=57, text="PLATFORM 1 (North)", showarrow=False, font=dict(color="#38c99a", size=11, family="monospace"))
        fig.add_annotation(x=113, y=23, text="PLATFORM 2 (South)", showarrow=False, font=dict(color="#38c99a", size=11, family="monospace"))
        fig.add_annotation(x=113, y=72, text="--- TRACK 1 (Inbound Train) ---", showarrow=False, font=dict(color="#ff8195", size=8))
        fig.add_annotation(x=113, y=8, text="--- TRACK 2 (Outbound Train) ---", showarrow=False, font=dict(color="#ff8195", size=8))

        # 3. Density Heatmap Contours
        x_edges, y_edges, smoothed_density = twin.get_density_matrix()
        fig.add_trace(go.Contour(
            x=x_edges,
            y=y_edges,
            z=smoothed_density,
            colorscale=[
                [0.0, "rgba(56, 201, 154, 0.0)"],    # Free flow (transparent)
                [0.25, "rgba(56, 201, 154, 0.25)"],  # LoS A/B - Green
                [0.55, "rgba(241, 189, 98, 0.40)"],  # LoS C - Yellow
                [0.75, "rgba(255, 129, 149, 0.60)"], # LoS D/E - Orange
                [1.0, "rgba(239, 100, 123, 0.85)"]   # LoS F - Red (Critical)
            ],
            showscale=False,
            contours=dict(coloring="fill", showlines=False),
            hoverinfo="skip"
        ))

        # 4. Emergency Exits
        for ex in EMERGENCY_EXITS:
            fig.add_trace(go.Scatter(
                x=[ex["x"]],
                y=[ex["y"]],
                mode="markers+text",
                marker=dict(symbol="star", size=14, color="#38c99a", line=dict(color="#ffffff", width=1.5)),
                text=[f"🚪 {ex['name']}"],
                textposition="top center",
                textfont=dict(color="#38c99a", size=9),
                name="Emergency Exit",
                hovertext=f"Width: {ex['width_m']}m | Max Egress: {int(ex['width_m'] * 78)} pax/min",
                showlegend=False
            ))

        # 5. Commuter Agent Particles
        if not agents_df.empty:
            if twin.evacuation_mode:
                agent_colors = "#ef647b"
            else:
                agent_colors = [
                    "#38c99a" if s == "PLATFORM_WAIT" else ("#00d2ff" if s == "ENTERING" else "#f1bd62")
                    for s in agents_df["state"]
                ]

            fig.add_trace(go.Scatter(
                x=agents_df["x"],
                y=agents_df["y"],
                mode="markers",
                marker=dict(
                    size=7,
                    color=agent_colors,
                    opacity=0.85,
                    line=dict(color="#ffffff", width=0.5)
                ),
                name="Commuters",
                hoverinfo="text",
                hovertext=[
                    f"Agent #{i}<br>State: {row['state']}<br>Speed: {row['speed']:.2f} m/s<br>Target: {row['target_platform']}"
                    for i, row in agents_df.iterrows()
                ]
            ))

        # 6. Hotspot Callout Markers
        for hs in metrics["hotspots"]:
            fig.add_trace(go.Scatter(
                x=[hs["x"]],
                y=[hs["y"]],
                mode="markers+text",
                marker=dict(
                    symbol="circle-open",
                    size=26,
                    color="#ef647b",
                    line=dict(color="#ef647b", width=3)
                ),
                text=[f"⚠️ {hs['location']}"],
                textposition="bottom center",
                textfont=dict(color="#ef647b", size=9, family="monospace"),
                showlegend=False,
                hovertext=f"Density: {hs['density']} pax/m² | Severity: {hs['risk']}"
            ))

        defaults = get_plotly_layout_defaults()
        layout_dict = defaults.copy()
        layout_dict["xaxis"] = dict(range=[0, STATION_WIDTH], showgrid=False, zeroline=False, visible=False)
        layout_dict["yaxis"] = dict(range=[0, STATION_HEIGHT], showgrid=False, zeroline=False, visible=False, scaleanchor="x")
        layout_dict["margin"] = dict(l=10, r=10, t=10, b=10)
        fig.update_layout(
            **layout_dict,
            height=460,
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_intel:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Spatial Hotspot Register")
        if metrics["hotspots"]:
            for hs in metrics["hotspots"]:
                badge_col = THEME_RED if hs["risk"] == "Critical" else THEME_AMBER
                st.markdown(f"""
                    <div style="background: #142236; border-left: 3px solid {badge_col}; padding: 10px 14px; border-radius: 6px; margin-bottom: 8px;">
                        <div style="display: flex; justify-content: space-between;">
                            <strong style="color: #ffffff; font-size: 13.5px;">{hs['location']}</strong>
                            <span style="color: {badge_col}; font-weight: 700; font-size: 11px;">[{hs['risk']}]</span>
                        </div>
                        <div style="color: #8da5c0; font-size: 12px; margin-top: 4px;">
                            Grid Density: <strong>{hs['density']} pax/m²</strong> (Coordinates: {hs['x']}, {hs['y']})
                        </div>
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.info("✅ Concourse flow is free-flowing; no localized bottlenecks detected.")

        st.markdown("---")
        st.markdown("### Tactical Advisory Dispatch")
        # Query decision engine for active advisories
        station_snap = {
            "station_id": sid,
            "name": chosen_stn_name,
            "capacity": capacity,
            "current_occupancy_pct": round((total_active / max(1, capacity // 4)) * 100.0, 1),
            "current_passengers": total_active * 4,
            "entries_per_min": int(total_active * 0.4),
            "exits_per_min": int(total_active * 0.35)
        }
        advisories = api_client.generate_advisories(station_data=station_snap)

        if advisories:
            for adv in advisories[:2]:
                pri_col = THEME_RED if adv["priority"] == "CRITICAL" else THEME_AMBER
                st.markdown(f"""
                    <div style="background: #0f1c2d; border: 1px solid #1c3046; border-radius: 6px; padding: 10px 12px; margin-bottom: 10px;">
                        <div style="color: {pri_col}; font-size: 11px; font-weight: 700;">{adv['category']} · {adv['priority']}</div>
                        <div style="color: #ffffff; font-weight: 600; font-size: 13px; margin-top: 3px;">{adv['title']}</div>
                        <div style="color: #9db2cc; font-size: 12px; margin-top: 5px;">{adv['action']}</div>
                    </div>
                """, unsafe_allow_html=True)
                if adv["requires_human_approval"] and user_role in ["operator", "admin"]:
                    a_col1, a_col2 = st.columns(2)
                    with a_col1:
                        if st.button("Authorize", key=f"dt_app_{adv['advisory_id']}", use_container_width=True):
                            api_client.action_advisory(adv["advisory_id"], action="approve")
                            st.success("Authorized!")
                    with a_col2:
                        if st.button("Decline", key=f"dt_rej_{adv['advisory_id']}", use_container_width=True):
                            api_client.action_advisory(adv["advisory_id"], action="reject")
                            st.info("Declined.")
        st.markdown("</div>", unsafe_allow_html=True)

    # Documented Engineering Assumptions
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Digital Twin Kinematics & Evacuation Assumptions")
    st.caption("Theoretical framework and boundary conditions used in the microscopic concourse simulation.")

    col_a1, col_a2 = st.columns(2)
    with col_a1:
        st.markdown(r"""
            **1. Commuter Motion & Speed Decay (Fruin LoS Model):**
            - Nominal free-flow pedestrian walking velocity is parameterized at $v_0 = 1.25\text{ m/s}$.
            - Kinematic speed decays as local spatial density increases: $v(D) = v_0 \times \max(0.15, 1.0 - D / D_{jam})$, with jam density $D_{jam} = 3.0\text{ pax/m}^2$.
            - Turnstiles process at calibrated service rates: Inbound turnstiles = $28\text{ pax/min/gate}$; Exit turnstiles = $35\text{ pax/min/gate}$.
        """)
    with col_a2:
        st.markdown(r"""
            **2. Emergency Evacuation Protocol (NFPA 130 Transit Standard):**
            - Direct nearest-exit Euclidean trajectory: Agents calculate vectors to the closest unobstructed emergency egress door.
            - Egress door capacity restriction: Physical flow bottleneck is bounded by NFPA 130 egress rate proxy: $1.3\text{ persons per meter width per second}$ ($78\text{ pax/min/meter}$).
            - Full station evacuation clearance time ($T_{clear}$) measures interval from alarm trigger until zero active agents remain on station concourse.
        """)
    st.markdown("</div>", unsafe_allow_html=True)
