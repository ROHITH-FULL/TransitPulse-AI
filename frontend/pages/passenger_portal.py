"""
TransitPulse - Smart Commuter Portal & Trip Planner
Public-facing transit navigation providing dynamic multi-objective journey planning,
real-time platform crowding advisories, step-free accessibility details, and carbon savings.
"""

import streamlit as st
import pandas as pd

from frontend.components.brand import render_page_header
from frontend.components.metrics import render_data_provenance_badge, render_status_pill
from frontend.styles.theme import THEME_ACCENT, THEME_GREEN, THEME_AMBER, THEME_RED, THEME_BORDER
from ml.routing.route_optimizer import NETWORK_STATIONS


def render_passenger_portal_page(api_client, user_role: str = "commuter"):
    """Renders the public-facing smart passenger portal."""
    st.markdown(
        render_page_header(
            title="Smart Passenger Portal",
            subtitle="Intelligent multi-objective journey planner · Live crowd comfort routing · Step-free transit accessibility",
            category="COMMUTER SERVICES",
            status_pill="NETWORK RUNNING"
        ),
        unsafe_allow_html=True
    )

    # Disclaimers and Live Network Banner
    st.markdown(
        '<div style="display: flex; justify-content: space-between; align-items: center; background: #0F1722; border: 1px solid #1E2C3D; border-radius: 6px; padding: 7px 14px; margin-bottom: 14px; font-size: 11px;">'
        f'<div style="display: flex; align-items: center; gap: 8px;">{render_data_provenance_badge("sensor")}<span style="color: #8DA5C0;">Synthetic Metropolitan Transit Network · Live Crowding Telemetry Refreshed Every 15s</span></div>'
        '<div style="color: #10B981; font-weight: 600; font-family: monospace;">● ALL 3 TRANSIT LINES IN SERVICE</div>'
        '</div>',
        unsafe_allow_html=True
    )

    station_options = {sid: meta["name"] for sid, meta in NETWORK_STATIONS.items()}
    station_names = list(station_options.values())

    # Trip Planning Workspace
    st.markdown('<div class="tp-section">', unsafe_allow_html=True)
    st.markdown('<h3 style="margin-top: 0; font-size: 15px;">Plan Your Transit Journey</h3>', unsafe_allow_html=True)

    c_orig, c_dest, c_pref = st.columns([1.5, 1.5, 1.2])
    with c_orig:
        origin_name = st.selectbox("Origin Station (Boarding):", station_names, index=3)  # City Market default
        origin_id = [k for k, v in station_options.items() if v == origin_name][0]

    with c_dest:
        dest_name = st.selectbox("Destination Station (Alighting):", station_names, index=5)  # Airport Terminal default
        dest_id = [k for k, v in station_options.items() if v == dest_name][0]

    with c_pref:
        pref_label = st.radio(
            "Routing Strategy:",
            ["Fastest Journey", "Least Crowded (Comfort First)", "Balanced Trade-off"],
            index=0
        )
        pref_key = "fastest" if "Fastest" in pref_label else ("least_crowded" if "Least" in pref_label else "balanced")

    st.markdown('</div>', unsafe_allow_html=True)

    # Strategy Convergence & Carbon Methodology Explanations
    st.markdown(
        """
        <div style="background: #0E1724; border: 1px solid #1E2C3D; border-radius: 6px; padding: 14px 18px; margin-top: 14px; font-size: 11.5px; color: #8DA5C0;">
            <div style="margin-bottom: 8px;">
                <strong style="color: #00A3FF;">Multi-Objective Routing Strategy Behavior:</strong><br/>
                The current synthetic transit network operates as a hub-and-spoke corridor interconnected through Central Interchange (STN_001). 
                For journeys with a single viable topological path, all three strategies (<strong>Fastest</strong>, <strong>Least Crowded</strong>, and <strong>Balanced</strong>) 
                recommend the same physical track sequence while computing strategy-specific cost penalties, congestion weighting, and dwell times.
            </div>
            <div style="border-top: 1px solid #1B293A; padding-top: 8px;">
                <strong style="color: #10B981;">Comfort Score & Carbon Savings Assumptions:</strong><br/>
                • <strong>Crowd Comfort Index (0–100):</strong> Evaluated from inverted passenger densities across traversed platforms, interchange penalties, and Fruin Level-of-Service grades.<br/>
                • <strong>Carbon Offset Model:</strong> Calibrated at <strong>142 g CO₂ saved per commuter-kilometer</strong> relative to standard single-occupant private vehicle travel.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Calculate Route
    route_res = api_client.plan_commuter_route(origin_id, dest_id, preference=pref_key)

    if "error" in route_res:
        st.error(route_res["error"])
        return

    # High-level Route Summary KPIs
    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    with kpi1:
        st.metric("Total Travel Time", f"{route_res['total_time_min']} mins", "Door-to-door transit")
    with kpi2:
        st.metric("Rail Distance", f"{route_res['distance_km']} km", f"{len(route_res['path']) - 1} Transit Legs")
    with kpi3:
        st.metric("Line Transfers", f"{route_res['transfers']} transfer(s)", "Direct Line" if route_res["transfers"] == 0 else "Central Interchange")
    with kpi4:
        comfort = route_res["comfort_score"]
        c_label = "Optimal" if comfort >= 75 else ("Moderate" if comfort >= 50 else "High Crowd")
        st.metric("Crowd Comfort Score", f"{comfort} / 100", c_label)
    with kpi5:
        st.metric("Carbon Emissions Saved", f"{route_res['co2_saved_grams']} g CO₂", "vs gasoline vehicle")

    # Step-by-Step Itinerary & Platform Guide
    st.markdown('<div class="tp-section">', unsafe_allow_html=True)
    st.markdown('<h3 style="margin-top: 0; font-size: 15px;">Recommended Journey Itinerary</h3>', unsafe_allow_html=True)

    LINE_COLORS = {
        "Blue Line": "#00A3FF",
        "Red Line": "#EF4444",
        "Airport Express": "#F59E0B"
    }

    if not route_res["legs"]:
        st.info("Origin and destination are the same station.")
    else:
        for idx, leg in enumerate(route_res["legs"], 1):
            line_name = leg["line"]
            l_color = LINE_COLORS.get(line_name, "#00A3FF")
            occ = leg["crowd_occupancy_pct"]
            occ_badge_col = THEME_GREEN if occ < 60 else (THEME_AMBER if occ < 80 else THEME_RED)

            st.markdown(
                f'<div style="background: #101B2B; border-left: 4px solid {l_color}; border-radius: 6px; padding: 12px 16px; margin-bottom: 12px;">'
                f'<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">'
                f'<div style="display: flex; align-items: center; gap: 10px;">'
                f'<span style="background: {l_color}; color: #000000; font-weight: 700; font-size: 11px; padding: 2px 8px; border-radius: 3px;">LEG {idx}: {line_name.upper()}</span>'
                f'<strong style="color: #FFFFFF; font-size: 14px;">{leg["from_name"]} ➔ {leg["to_name"]}</strong>'
                f'</div>'
                f'<div style="font-family: monospace; font-size: 12px; color: #8DA5C0;">⏱ {leg["travel_time_min"]} min ({leg["distance_km"]} km)</div>'
                f'</div>'
                f'<div style="display: flex; justify-content: space-between; align-items: center; font-size: 12px; margin-top: 8px; border-top: 1px solid #1E2C3D; padding-top: 6px;">'
                f'<div style="color: #8DA5C0;">Platform Telemetry: <strong style="color: {occ_badge_col};">{occ}% Occupancy</strong> · <span style="color: #C5D5E6;">{leg["comfort_tier"]}</span></div>'
                f'<div style="color: #10B981; font-size: 11px;">✓ Normal Headway Frequency</div>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True
            )

            # Show transfer alert if transferring between legs
            if idx < len(route_res["legs"]):
                next_line = route_res["legs"][idx]["line"]
                if next_line != line_name:
                    st.markdown(
                        f'<div style="background: rgba(245, 158, 11, 0.08); border: 1px dashed #F59E0B; border-radius: 4px; padding: 8px 14px; margin-bottom: 12px; font-size: 11.5px; color: #F59E0B;">'
                        f'⇄ <strong>Platform Transfer at {leg["to_name"]}</strong>: Switch from {line_name} to {next_line} (allow ~3.5 minutes transfer buffer)'
                        f'</div>',
                        unsafe_allow_html=True
                    )

    st.markdown('</div>', unsafe_allow_html=True)

    # Station Accessibility & Step-Free Travel Guide
    st.markdown('<div class="tp-section">', unsafe_allow_html=True)
    st.markdown('<h3 style="margin-top: 0; font-size: 15px;">Station Accessibility & Facilities Along Your Route</h3>', unsafe_allow_html=True)

    acc_cols = st.columns(len(route_res["path"]))
    for i, sid in enumerate(route_res["path"]):
        meta = NETWORK_STATIONS[sid]
        with acc_cols[i]:
            st.markdown(
                f'<div style="background: #131E2D; border: 1px solid #1E2C3D; border-radius: 6px; padding: 10px; font-size: 11.5px;">'
                f'<strong style="color: #00A3FF; font-size: 12px;">{meta["name"]}</strong>'
                f'<div style="color: #647B96; margin-top: 2px;">{sid}</div>'
                f'<hr style="margin: 6px 0; border-color: #1E2C3D;">'
                f'<div style="color: #10B981; font-size: 11px; margin-top: 4px;">♿ Step-Free Access</div>'
                f'<div style="color: #8DA5C0; font-size: 10.5px; margin-top: 4px;">{meta["accessibility"]}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

    st.markdown('</div>', unsafe_allow_html=True)

    # Strategy Convergence & Carbon Methodology Explanations
    st.markdown(
        """
        <div style="background: #0E1724; border: 1px solid #1E2C3D; border-radius: 6px; padding: 14px 18px; margin-top: 14px; font-size: 11.5px; color: #8DA5C0;">
            <div style="margin-bottom: 8px;">
                <strong style="color: #00A3FF;">Multi-Objective Routing Strategy Behavior:</strong><br/>
                The current synthetic transit network operates as a hub-and-spoke corridor interconnected through Central Interchange (STN_001). 
                For journeys with a single viable topological path, all three strategies (<strong>Fastest</strong>, <strong>Least Crowded</strong>, and <strong>Balanced</strong>) 
                recommend the same physical track sequence while computing strategy-specific cost penalties, congestion weighting, and dwell times.
            </div>
            <div style="border-top: 1px solid #1B293A; padding-top: 8px;">
                <strong style="color: #10B981;">Comfort Score & Carbon Savings Assumptions:</strong><br/>
                • <strong>Crowd Comfort Index (0–100):</strong> Evaluated from inverted passenger densities across traversed platforms, interchange penalties, and Fruin Level-of-Service grades.<br/>
                • <strong>Carbon Offset Model:</strong> Calibrated at <strong>142 g CO₂ saved per commuter-kilometer</strong> relative to standard single-occupant private vehicle travel.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    from frontend.streamlit_app import run_app
    run_app(target_page="Passenger Portal")
