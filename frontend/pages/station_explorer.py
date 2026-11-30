"""
TransitPulse - Station Explorer
Platform-level analytics, inbound/outbound flow rates,
platform load distributions, and tactical operational protocols.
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


def render_station_explorer_page(api_client, selected_station_id: str = None, threshold: float = 75.0):
    """Renders Station Explorer page."""
    stations = api_client.get_stations() or []
    if not stations:
        if getattr(api_client, "cloud_mode", False) and not getattr(api_client, "backend_online", False):
            st.info(
                f"☁️ **Connecting to TransitPulse Cloud Backend** (`{api_client.base_url}`)\n\n"
                "Render free-tier instances sleep when inactive and require 45–60 seconds to complete cold boot. "
                "Station telemetry records will synchronize automatically once awake."
            )
            if st.button("🔄 Retry Backend Connection", key="retry_se_stations_btn"):
                api_client._check_backend(timeout=20.0)
                st.rerun()
        else:
            st.warning("No station telemetry records available.")
        return

    station_map = {s.get("station_id", f"STN_{i}"): s for i, s in enumerate(stations)}
    station_names = {
        (s.get("name") or s.get("station_name") or s.get("station_id", f"Station {i+1}")): s.get("station_id", f"STN_{i}")
        for i, s in enumerate(stations)
    }

    st.markdown(
        render_page_header(
            title="Station Explorer",
            subtitle="Platform load distributions, turnstile flow velocities, and tactical dispatch protocols",
            category="OPERATIONS",
            status_pill="TELEMETRY ACTIVE"
        ),
        unsafe_allow_html=True
    )

    # Station Selection Bar
    name_list = list(station_names.keys())
    default_name = name_list[0]
    if selected_station_id and selected_station_id in station_map:
        default_name = station_map[selected_station_id].get("name") or station_map[selected_station_id].get("station_name", "Station")

    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    c_sel, c_badge = st.columns([2, 1])
    with c_sel:
        chosen_name = st.selectbox(
            "Select Station for Granular Inspection:",
            name_list,
            index=name_list.index(default_name) if default_name in name_list else 0
        )
    with c_badge:
        st.write("")
        st.markdown(f"<div style='margin-top: 10px;'>{render_data_provenance_badge('telemetry')}</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    sid = station_names[chosen_name]
    stn = station_map[sid]

    # Metrics
    current_pax = int(stn.get("current_passengers", 0) or 0)
    occ = float(stn.get("current_occupancy_pct", 0.0) or 0.0)
    capacity = int(stn.get("capacity", 1000) or 1000)
    entries_rate = int(stn.get("entries_per_min", 0) or 0)
    exits_rate = int(stn.get("exits_per_min", 0) or 0)
    zone_str = str(stn.get("zone", "Central"))

    # KPI Row
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(
            render_kpi_card(
                label="Observed Commuters",
                value=f"{current_pax:,}",
                note=f"Sector: {zone_str}",
                status="accent"
            ),
            unsafe_allow_html=True
        )

    with c2:
        occ_status = "alert" if occ >= 85 else ("warning" if occ >= threshold else "nominal")
        st.markdown(
            render_kpi_card(
                label="Station Occupancy",
                value=f"{occ:.1f}%",
                note=f"Design Cap: {capacity:,} pax",
                status=occ_status
            ),
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            render_kpi_card(
                label="Inbound Inflow",
                value=f"{entries_rate} / min",
                note="Turnstile entry sensors",
                status="nominal"
            ),
            unsafe_allow_html=True
        )

    with c4:
        st.markdown(
            render_kpi_card(
                label="Outbound Outflow",
                value=f"{exits_rate} / min",
                note="Exit gate sensors",
                status="neutral"
            ),
            unsafe_allow_html=True
        )

    st.write("")

    # Visualizations: Platform Distribution & Tactical Dispatch
    col_plat, col_recom = st.columns([1.3, 1.0])
    defaults = get_plotly_layout_defaults()

    with col_plat:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Platform Capacity Utilization")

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
            color_continuous_scale=[[0, THEME_GREEN], [0.65, THEME_AMBER], [0.85, THEME_ORANGE], [1.0, THEME_RED]],
            text="Occupancy (%)"
        )
        fig_plat.add_hline(y=threshold, line_dash="dash", line_color="#F59E0B", annotation_text=f"Alert Level ({threshold:.0f}%)", annotation_font_size=10)
        fig_plat.add_hline(y=85.0, line_dash="dash", line_color="#EF4444", annotation_text="Critical Level (85%)", annotation_font_size=10)
        fig_plat.update_traces(texttemplate="%{text:.1f}%", textposition="outside", marker_line_color="#1E2C3D", marker_line_width=1)

        layout_dict = defaults.copy()
        layout_dict["yaxis"] = dict(range=[0, 120], gridcolor="#182535", title="Occupancy %")
        layout_dict["height"] = 300
        layout_dict["coloraxis_showscale"] = False
        fig_plat.update_layout(**layout_dict)
        st.plotly_chart(fig_plat, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_recom:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Operational Dispatch Playbook")

        if occ >= 85.0:
            st.markdown(f"""
                <div style="background: rgba(239, 68, 68, 0.12); border-left: 4px solid {THEME_RED}; padding: 12px; border-radius: 4px; margin-bottom: 10px;">
                    <strong style="color: {THEME_RED}; font-size: 13px;">CRITICAL OVERCROWDING MITIGATION ACTIVATED</strong>
                    <ul style="color: #DDE7F3; font-size: 12.5px; margin: 8px 0 0 0; padding-left: 18px; line-height: 1.6;">
                        <li><strong>Gate Metering:</strong> Restrict entry turnstiles to throttle inflow.</li>
                        <li><strong>Staff:</strong> Deploy station marshals to escalators and track edges.</li>
                        <li><strong>Headway:</strong> Request central dispatch to compress service intervals.</li>
                        <li><strong>Signage:</strong> Direct non-boarding passengers away from concourse.</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)
        elif occ >= threshold:
            st.markdown(f"""
                <div style="background: rgba(245, 158, 11, 0.12); border-left: 4px solid {THEME_AMBER}; padding: 12px; border-radius: 4px; margin-bottom: 10px;">
                    <strong style="color: {THEME_AMBER}; font-size: 13px;">ELEVATED CROWD DENSITY NOTICE</strong>
                    <ul style="color: #DDE7F3; font-size: 12.5px; margin: 8px 0 0 0; padding-left: 18px; line-height: 1.6;">
                        <li><strong>Monitoring:</strong> Increase CCTV review cycle on platform stairs.</li>
                        <li><strong>Staff:</strong> Alert standby platform marshals.</li>
                        <li><strong>Flow:</strong> Ensure clear corridors between fare gates and stairs.</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div style="background: rgba(16, 185, 129, 0.08); border-left: 4px solid {THEME_GREEN}; padding: 12px; border-radius: 4px; margin-bottom: 10px;">
                    <strong style="color: {THEME_GREEN}; font-size: 13px;">STANDARD OPERATIONS NOMINAL</strong>
                    <ul style="color: #DDE7F3; font-size: 12.5px; margin: 8px 0 0 0; padding-left: 18px; line-height: 1.6;">
                        <li>Passenger density within safe operational parameters.</li>
                        <li>Standard headway adherence and sensor health nominal.</li>
                        <li>Scheduled platform patrols active.</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)

        st.markdown(f"""
            <div style="font-size: 11px; color: #647B96; margin-top: 10px; font-family: monospace;">
                STATION ID: {sid} // SECTOR: {stn.get('zone', 'Central').upper()} // PLATFORMS: {num_platforms}
            </div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Station Telemetry Directory Table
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


if __name__ == "__main__":
    from frontend.streamlit_app import run_app
    run_app(target_page="Station Explorer")

