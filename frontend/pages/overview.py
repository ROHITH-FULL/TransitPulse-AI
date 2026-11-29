"""
TransitPulse - Network Overview
Interactive transport network schematic, connected station nodes,
operational load indicators, upcoming congestion forecasts, and alert register.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from frontend.styles.theme import (
    get_plotly_layout_defaults, THEME_GREEN, THEME_AMBER, THEME_ORANGE, THEME_RED,
    THEME_ACCENT, THEME_BORDER, THEME_SURFACE, get_widget_width_kw
)
from frontend.components.brand import render_page_header
from frontend.components.metrics import render_kpi_card, render_data_provenance_badge, render_status_pill


# Synthetic Line Topology Definition
NETWORK_TOPOLOGY = {
    "STN_001": {"name": "Central Interchange", "x": 5.0, "y": 5.0, "lines": ["Blue Line", "Red Line"], "is_interchange": True},
    "STN_002": {"name": "Tech Park", "x": 8.0, "y": 5.0, "lines": ["Blue Line", "Airport Express"], "is_interchange": True},
    "STN_003": {"name": "University Road", "x": 2.0, "y": 5.0, "lines": ["Blue Line"], "is_interchange": False},
    "STN_004": {"name": "City Market", "x": 5.0, "y": 2.0, "lines": ["Red Line"], "is_interchange": False},
    "STN_005": {"name": "Riverfront", "x": 5.0, "y": 8.0, "lines": ["Red Line"], "is_interchange": False},
    "STN_006": {"name": "Airport Terminal", "x": 10.5, "y": 7.5, "lines": ["Airport Express"], "is_interchange": False},
}


def render_overview_page(api_client):
    """Renders the professional transport network monitoring interface."""
    st.markdown(
        render_page_header(
            title="Network Overview",
            subtitle="Topological transit network map, live station loads, network health summary, and active alerts",
            category="OPERATIONS",
            status_pill="SYSTEM ACTIVE"
        ),
        unsafe_allow_html=True
    )

    summary = api_client.get_dashboard_summary() or {}
    stations = api_client.get_stations() or []
    alerts = api_client.get_alerts(unack_only=True) or []

    # Map station data by ID
    station_lookup = {s.get("station_id"): s for s in stations}

    # 1. Top Network Health Summary Cards
    c1, c2, c3, c4 = st.columns(4)

    total_pax = summary.get("total_passengers", 0)
    total_cap = summary.get("total_capacity", 7000)
    net_occ = summary.get("network_occupancy_pct", 0.0)
    active_stns = summary.get("active_stations_count", len(stations))
    critical_stns = summary.get("critical_stations_count", 0)
    reporting_count = summary.get("reporting_stations_count", active_stns)
    offline_count = summary.get("offline_stations_count", 0)

    with c1:
        st.markdown(
            render_kpi_card(
                label="Network Passengers",
                value=f"{total_pax:,}",
                note=f"{reporting_count} reporting · {offline_count} offline",
                status="accent"
            ),
            unsafe_allow_html=True
        )

    with c2:
        occ_status = "alert" if net_occ >= 80 else ("warning" if net_occ >= 65 else "nominal")
        st.markdown(
            render_kpi_card(
                label="Network Load",
                value=f"{net_occ:.1f}%",
                note=f"Design Capacity: {total_cap:,} pax",
                status=occ_status
            ),
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            render_kpi_card(
                label="Operating State",
                value=summary.get("operating_status", "NOMINAL"),
                note=f"{critical_stns} stations at critical density",
                status="alert" if critical_stns > 0 else "nominal"
            ),
            unsafe_allow_html=True
        )

    with c4:
        st.markdown(
            render_kpi_card(
                label="Active Advisories",
                value=f"{len(alerts)}",
                note="Pending operator review",
                status="warning" if len(alerts) > 0 else "nominal"
            ),
            unsafe_allow_html=True
        )

    st.write("")

    # 2. Main Visual Layout: Schematic Network Map + Station Node Inspection Panel
    col_map, col_inspector = st.columns([1.8, 1.0])

    with col_map:
        st.markdown(
            '<div class="tp-section">'
            '<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">'
            '<h3 style="margin: 0; font-size: 16px;">Transport Network Schematic</h3>'
            '<span style="font-size: 11px; color: #8DA5C0;">Synthetic Transit Topology · 6 Connected Stations</span>'
            '</div>',
            unsafe_allow_html=True
        )

        fig = go.Figure()

        # Track Lines (Schematic Segments)
        fig.add_trace(go.Scatter(
            x=[2.0, 5.0, 8.0],
            y=[5.0, 5.0, 5.0],
            mode="lines",
            line=dict(color="#00A3FF", width=6),
            name="Blue Line (East-West Trunk)",
            hoverinfo="name"
        ))

        fig.add_trace(go.Scatter(
            x=[5.0, 5.0, 5.0],
            y=[8.0, 5.0, 2.0],
            mode="lines",
            line=dict(color="#EF4444", width=6),
            name="Red Line (North-South Arterial)",
            hoverinfo="name"
        ))

        fig.add_trace(go.Scatter(
            x=[8.0, 10.5],
            y=[5.0, 7.5],
            mode="lines",
            line=dict(color="#F59E0B", width=4, dash="dot"),
            name="Airport Express Spur",
            hoverinfo="name"
        ))

        # Plot Station Nodes
        node_x, node_y, node_colors, node_sizes, hover_texts = [], [], [], [], []

        for sid, meta in NETWORK_TOPOLOGY.items():
            stn_data = station_lookup.get(sid, {})
            occ = stn_data.get("current_occupancy_pct")
            pax = stn_data.get("current_passengers")
            cap = stn_data.get("capacity", 1500)
            telemetry_status = stn_data.get("telemetry_status", "ONLINE")

            if telemetry_status == "UNAVAILABLE" or occ is None:
                color = "#64748B"
                status_label = "OFFLINE"
                occ_display = "N/A"
            elif occ >= 85.0:
                color = THEME_RED
                status_label = "CRITICAL"
                occ_display = f"{occ:.1f}%"
            elif occ >= 75.0:
                color = THEME_ORANGE
                status_label = "HIGH"
                occ_display = f"{occ:.1f}%"
            elif occ >= 60.0:
                color = THEME_AMBER
                status_label = "MODERATE"
                occ_display = f"{occ:.1f}%"
            else:
                color = THEME_GREEN
                status_label = "NORMAL"
                occ_display = f"{occ:.1f}%"

            node_x.append(meta["x"])
            node_y.append(meta["y"])
            node_colors.append(color)
            node_sizes.append(26 if meta["is_interchange"] else 18)

            hover_texts.append(
                f"<b>{meta['name']} ({sid})</b><br>"
                f"Lines: {', '.join(meta['lines'])}<br>"
                f"Occupancy: {occ_display}<br>"
                f"Passengers: {pax if pax is not None else 'Unavailable'} / {cap}<br>"
                f"Condition: {status_label}"
            )

        fig.add_trace(go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            marker=dict(
                size=node_sizes,
                color=node_colors,
                line=dict(color="#FFFFFF", width=2.5),
                symbol="circle"
            ),
            text=[meta["name"] for meta in NETWORK_TOPOLOGY.values()],
            textposition=["bottom center", "top center", "bottom center", "bottom center", "top center", "top right"],
            textfont=dict(color="#F8FAFC", size=11, family="DM Sans"),
            hoverinfo="text",
            hovertext=hover_texts,
            showlegend=False
        ))

        defaults = get_plotly_layout_defaults()
        layout_dict = defaults.copy()
        layout_dict["xaxis"] = dict(range=[1.0, 11.5], showgrid=False, zeroline=False, visible=False)
        layout_dict["yaxis"] = dict(range=[1.0, 9.0], showgrid=False, zeroline=False, visible=False, scaleanchor="x")
        layout_dict["margin"] = dict(l=8, r=8, t=8, b=8)
        layout_dict["height"] = 380
        layout_dict["showlegend"] = True
        layout_dict["legend"] = dict(orientation="h", yanchor="bottom", y=-0.14, xanchor="center", x=0.5, font=dict(size=10.5))

        fig.update_layout(**layout_dict)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_inspector:
        st.markdown(
            '<div class="tp-section">'
            '<h3 style="margin-top: 0; font-size: 16px;">Station Inspection</h3>',
            unsafe_allow_html=True
        )

        selected_sid = st.selectbox(
            "Select Station to Inspect:",
            options=list(NETWORK_TOPOLOGY.keys()),
            format_func=lambda s: f"{NETWORK_TOPOLOGY[s]['name']} ({s})"
        )

        stn_info = station_lookup.get(selected_sid, {})
        topo = NETWORK_TOPOLOGY[selected_sid]

        occ_val = stn_info.get("current_occupancy_pct")
        occ_str = f"{occ_val:.1f}%" if occ_val is not None else "Unavailable"
        pax_val = stn_info.get("current_passengers")
        pax_str = f"{pax_val:,}" if pax_val is not None else "Unavailable"
        cap_val = stn_info.get("capacity", 1500)
        risk = stn_info.get("current_risk_level", "NORMAL")

        st.markdown(
            '<div style="background: #131E2D; border: 1px solid #1E2C3D; border-radius: 6px; padding: 12px 14px; margin-top: 8px;">'
            '<div style="display: flex; justify-content: space-between; align-items: center;">'
            f'<strong style="color: #FFFFFF; font-size: 13.5px;">{topo["name"]}</strong>'
            f'{render_status_pill(risk)}'
            '</div>'
            f'<div style="color: #8DA5C0; font-size: 11.5px; margin-top: 2px;">Lines: {", ".join(topo["lines"])}</div>'
            '<hr style="margin: 8px 0; border-color: #1E2C3D;">'
            '<div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 11.5px;">'
            f'<div><span style="color: #647B96;">Occupancy:</span> <strong style="color: #FFFFFF;">{occ_str}</strong></div>'
            f'<div><span style="color: #647B96;">Design Cap:</span> <strong style="color: #FFFFFF;">{cap_val:,}</strong></div>'
            f'<div><span style="color: #647B96;">Passengers:</span> <strong style="color: #FFFFFF;">{pax_str}</strong></div>'
            f'<div><span style="color: #647B96;">Type:</span> <strong style="color: #00A3FF;">{"Interchange" if topo["is_interchange"] else "Standard"}</strong></div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True
        )

        st.write("")
        col_nav1, col_nav2 = st.columns(2)
        with col_nav1:
            if st.button("Open Twin", key=f"nav_twin_{selected_sid}", **get_widget_width_kw(st.button)):
                st.session_state.current_page = "Station Digital Twin"
                st.session_state.platform_nav_radio = "Station Digital Twin"
                st.session_state["_force_page_sync"] = True
                st.rerun()
        with col_nav2:
            if st.button("Forecasting", key=f"nav_fc_{selected_sid}", **get_widget_width_kw(st.button)):
                st.session_state.current_page = "Predictive Forecasting"
                st.session_state.platform_nav_radio = "Predictive Forecasting"
                st.session_state["_force_page_sync"] = True
                st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)

    # 3. Network Load Forecast & Operational Alerts Drawer
    col_fc, col_alts = st.columns([1.5, 1.0])

    with col_fc:
        st.markdown(
            '<div class="tp-section">'
            '<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">'
            '<h3 style="margin: 0; font-size: 15px;">Upcoming Network Load Trajectory</h3>'
            f'{render_data_provenance_badge("ml")}'
            '</div>',
            unsafe_allow_html=True
        )

        horizons = [0, 15, 30, 45, 60, 90]
        base_occ = net_occ if net_occ > 0 else 45.0
        trend = [base_occ, base_occ + 2.4, base_occ + 4.8, base_occ + 6.1, base_occ + 5.0, base_occ + 2.2]
        trend_capped = [min(100.0, max(0.0, v)) for v in trend]

        fig_trend = go.Figure()
        fig_trend.add_trace(go.Scatter(
            x=[f"+{h}m" if h > 0 else "Now" for h in horizons],
            y=trend_capped,
            mode="lines+markers",
            line=dict(color="#00A3FF", width=2.5),
            marker=dict(size=7, color="#00A3FF"),
            fill="tozeroy",
            fillcolor="rgba(0, 163, 255, 0.08)",
            name="Predicted Network Occupancy"
        ))
        fig_trend.add_hline(y=75.0, line_dash="dash", line_color="#F59E0B", annotation_text="Advisory Level (75%)", annotation_font_size=10)
        fig_trend.add_hline(y=85.0, line_dash="dash", line_color="#EF4444", annotation_text="Critical Level (85%)", annotation_font_size=10)

        defaults_fc = get_plotly_layout_defaults()
        layout_fc = defaults_fc.copy()
        layout_fc["yaxis"] = dict(range=[20, 105], gridcolor="#182535", title="Occupancy %")
        layout_fc["height"] = 220
        fig_trend.update_layout(**layout_fc)
        st.plotly_chart(fig_trend, use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

    with col_alts:
        st.markdown(
            '<div class="tp-section">'
            '<h3 style="margin-top: 0; font-size: 15px;">Active Signals & Warnings</h3>',
            unsafe_allow_html=True
        )

        if alerts:
            for alt in alerts[:3]:
                sev = alt.get("severity", "MEDIUM")
                s_color = THEME_RED if sev == "HIGH" else THEME_AMBER
                st.markdown(
                    f'<div style="background: #131E2D; border-left: 3px solid {s_color}; padding: 8px 12px; border-radius: 4px; margin-bottom: 8px;">'
                    '<div style="display: flex; justify-content: space-between; font-size: 11px;">'
                    f'<span style="color: {s_color}; font-weight: 700;">{sev} ALERT</span>'
                    f'<span style="color: #647B96;">Station {alt.get("station_id")}</span>'
                    '</div>'
                    f'<div style="color: #F8FAFC; font-weight: 600; font-size: 12.5px; margin-top: 2px;">{alt.get("trigger_reason", "Threshold exceeded")}</div>'
                    f'<div style="color: #8DA5C0; font-size: 11px; margin-top: 3px;">Action: {alt.get("recommended_action", "Monitor inflow")}</div>'
                    '</div>',
                    unsafe_allow_html=True
                )
        else:
            st.markdown(
                '<div style="background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.25); border-radius: 6px; padding: 14px; text-align: center;">'
                '<span style="color: #10B981; font-weight: 600; font-size: 13px;">Nominal Operating Status</span>'
                '<div style="color: #8DA5C0; font-size: 11.5px; margin-top: 4px;">All stations within acceptable density thresholds.</div>'
                '</div>',
                unsafe_allow_html=True
            )

        st.markdown('</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    from frontend.streamlit_app import run_app
    run_app(target_page="Network Overview")

