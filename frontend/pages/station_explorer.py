"""
TransitPulse AI - Page 3: Station Explorer
Detailed platform-level analytics, inbound/outbound flow rates, historical trajectory,
and tailored control-room crowd mitigation protocols.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from frontend.styles.theme import get_plotly_layout_defaults, THEME_GREEN, THEME_AMBER, THEME_RED


def render_station_explorer_page(api_client, selected_station_id: str = None, threshold: float = 75.0):
    """Renders Station & Platform Explorer page."""
    stations = api_client.get_stations()
    if not stations:
        st.warning("No station telemetry records available.")
        return

    station_map = {s.get("station_id", f"STN_{i}"): s for i, s in enumerate(stations)}
    station_names = {
        (s.get("name") or s.get("station_name") or s.get("station_id", f"Station {i+1}")): s.get("station_id", f"STN_{i}")
        for i, s in enumerate(stations)
    }

    st.markdown("""
        <div style="margin-bottom: 18px;">
            <h2 style="margin: 0;">Station & Platform Explorer</h2>
            <p style="color: #91a6bf; font-size: 14px; margin-top: 4px;">
                Granular station telemetry, platform load distributions, and tactical operational advisories
            </p>
        </div>
    """, unsafe_allow_html=True)

    # Station Selection Box
    name_list = list(station_names.keys())
    default_name = name_list[0]
    if selected_station_id and selected_station_id in station_map:
        default_name = station_map[selected_station_id].get("name") or station_map[selected_station_id].get("station_name", "Station")

    chosen_name = st.selectbox(
        "Select Station for Deep-Dive Analysis:",
        name_list,
        index=name_list.index(default_name) if default_name in name_list else 0
    )
    sid = station_names[chosen_name]
    stn = station_map[sid]

    # Metrics Row
    current_pax = int(stn.get("current_passengers", 0) or 0)
    occ = float(stn.get("current_occupancy_pct", 0.0) or 0.0)
    capacity = int(stn.get("capacity", 1000) or 1000)
    entries_rate = int(stn.get("entries_per_min", 0) or 0)
    exits_rate = int(stn.get("exits_per_min", 0) or 0)
    zone_str = str(stn.get("zone", "Central"))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Current Passengers</div>
                <div class="metric-value">{current_pax:,}</div>
                <div class="metric-note">Zone: {zone_str}</div>
            </div>
        """, unsafe_allow_html=True)

    with c2:
        color = THEME_RED if occ >= 85 else (THEME_AMBER if occ >= 70 else THEME_GREEN)
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Station Occupancy</div>
                <div class="metric-value" style="color: {color};">{occ:.1f}%</div>
                <div class="metric-note">Design Cap: {capacity:,} pax</div>
            </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Inbound Entry Rate</div>
                <div class="metric-value" style="color: #00d2ff;">{entries_rate} / min</div>
                <div class="metric-note">Turnstile sensor velocity</div>
            </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Outbound Exit Rate</div>
                <div class="metric-value" style="color: #a855f7;">{exits_rate} / min</div>
                <div class="metric-note">Exit gate throughput</div>
            </div>
        """, unsafe_allow_html=True)

    st.write("")

    # Visualizations: Platform Distribution & Operator Recommendation
    col_plat, col_recom = st.columns([1.3, 1.0])
    defaults = get_plotly_layout_defaults()

    with col_plat:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Monitored Platform Load Profile")

        # Simulate platform distribution around station occupancy
        num_platforms = stn.get("platform_count", 4)
        rng = np.random.default_rng(sum(map(ord, sid)))
        plat_names = [f"Platform {i+1}" for i in range(num_platforms)]
        plat_occs = np.clip(rng.normal(occ, 8.5, num_platforms), 10.0, 105.0).round(1)

        df_plat = pd.DataFrame({"Platform": plat_names, "Occupancy (%)": plat_occs})

        fig_plat = px.bar(
            df_plat,
            x="Platform",
            y="Occupancy (%)",
            color="Occupancy (%)",
            range_color=[0, 100],
            color_continuous_scale=[[0, THEME_GREEN], [0.7, THEME_AMBER], [1.0, THEME_RED]],
            text="Occupancy (%)"
        )
        fig_plat.add_hline(y=threshold, line_dash="dash", line_color="#ff8195", annotation_text=f"Threshold ({threshold}%)")
        fig_plat.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        layout_dict = defaults.copy()
        layout_dict["yaxis"] = dict(range=[0, 120], gridcolor="#1e324a")
        fig_plat.update_layout(
            **layout_dict,
            height=300,
            coloraxis_showscale=False
        )
        st.plotly_chart(fig_plat, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_recom:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Operational Dispatch Playbook")

        if occ >= 85.0:
            st.error("🚨 **CRITICAL OVERCROWDING PROTOCOL ACTIVATED**")
            st.markdown("""
                - **Turnstiles:** Meter entry escalators and enforce pulse gating.
                - **Staff:** Dispatch station crowd marshals to Platforms 1 & 2 immediately.
                - **Trains:** Request 3-minute headway adjustment from central dispatch.
                - **Public Address:** Announce concourse bypass routes and avoid platform dwell.
            """)
        elif occ >= threshold:
            st.warning("⚠️ **ELEVATED CROWD PRESSURE PROTOCOL**")
            st.markdown("""
                - **Monitoring:** Increase CCTV review cycle on platform stairs.
                - **Staff:** Alert standby platform marshals.
                - **Flow:** Maintain open egress passages and verify escalator sensors.
            """)
        else:
            st.success("✅ **STANDARD OPERATING CONDITION**")
            st.markdown("""
                - Station passenger density is operating safely below alert limits.
                - Routine train schedule adherence and sensor heartbeat nominal.
                - Scheduled platform patrols maintained.
            """)

        st.markdown("---")
        st.markdown(f"**Station Details:** {stn.get('name', stn.get('station_name', 'Station'))} ({sid}) | **Zone:** {stn.get('zone', 'Central')} | **Platforms:** {num_platforms}")
        st.markdown("</div>", unsafe_allow_html=True)

    # All Stations Directory Table
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Network Station Directory")
    df_all = pd.DataFrame(stations)
    desired_cols = [
        "station_id", "name", "zone", "capacity", "current_passengers",
        "current_occupancy_pct", "entries_per_min", "exits_per_min", "current_risk_level"
    ]
    valid_cols = [c for c in desired_cols if c in df_all.columns]
    if not df_all.empty and valid_cols:
        if "current_occupancy_pct" in df_all.columns:
            st.dataframe(df_all[valid_cols].sort_values("current_occupancy_pct", ascending=False), use_container_width=True, hide_index=True)
        else:
            st.dataframe(df_all[valid_cols], use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)
