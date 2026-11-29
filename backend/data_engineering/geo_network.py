"""
TransitPulse AI - Real-World Geographic Transport Network Engine
Represents genuine geospatial transit networks (Bengaluru Namma Metro Phase 1 & 2),
generating interactive open-source maps and reliable offline Cartesian fallbacks.
"""

from typing import Dict, List, Any, Optional, Tuple
import plotly.graph_objects as go

# Compatible trace for Plotly 6+ (Scattermap) and Plotly 5- (Scattermapbox)
ScatterMapTrace = getattr(go, "Scattermap", getattr(go, "Scattermapbox", go.Scatter))

# Genuine Namma Metro Purple Line Stations (Kadugodi / Whitefield to Challaghatta)
BMRCL_PURPLE_LINE_STATIONS = [
    {"stop_id": "BMRCL_P01", "name": "Whitefield (Kadugodi)", "lat": 12.9961, "lon": 77.7609, "type": "elevated"},
    {"stop_id": "BMRCL_P02", "name": "Hopefarm Channasandra", "lat": 12.9841, "lon": 77.7533, "type": "elevated"},
    {"stop_id": "BMRCL_P03", "name": "Kadugodi Tree Park", "lat": 12.9882, "lon": 77.7405, "type": "elevated"},
    {"stop_id": "BMRCL_P04", "name": "Pattandur Agrahara", "lat": 12.9868, "lon": 77.7291, "type": "elevated"},
    {"stop_id": "BMRCL_P05", "name": "Sri Sathya Sai Hospital", "lat": 12.9839, "lon": 77.7208, "type": "elevated"},
    {"stop_id": "BMRCL_P06", "name": "Nallurhalli", "lat": 12.9806, "lon": 77.7128, "type": "elevated"},
    {"stop_id": "BMRCL_P07", "name": "Kundalahalli", "lat": 12.9772, "lon": 77.7042, "type": "elevated"},
    {"stop_id": "BMRCL_P08", "name": "Seetharampalya", "lat": 12.9785, "lon": 77.6938, "type": "elevated"},
    {"stop_id": "BMRCL_P09", "name": "Hoodi", "lat": 12.9918, "lon": 77.6993, "type": "elevated"},
    {"stop_id": "BMRCL_P10", "name": "Garudachar Palya", "lat": 12.9942, "lon": 77.6835, "type": "elevated"},
    {"stop_id": "BMRCL_P11", "name": "Singayyanapalya", "lat": 12.9965, "lon": 77.6710, "type": "elevated"},
    {"stop_id": "BMRCL_P12", "name": "KR Pura (KR Puram)", "lat": 12.9984, "lon": 77.6622, "type": "elevated"},
    {"stop_id": "BMRCL_P13", "name": "Benniganahalli", "lat": 12.9930, "lon": 77.6521, "type": "elevated"},
    {"stop_id": "BMRCL_P14", "name": "Baiyappanahalli", "lat": 12.9907, "lon": 77.6525, "type": "at-grade"},
    {"stop_id": "BMRCL_P15", "name": "Swami Vivekananda Road", "lat": 12.9859, "lon": 77.6447, "type": "elevated"},
    {"stop_id": "BMRCL_P16", "name": "Indiranagar", "lat": 12.9784, "lon": 77.6437, "type": "elevated"},
    {"stop_id": "BMRCL_P17", "name": "Halasuru", "lat": 12.9765, "lon": 77.6267, "type": "elevated"},
    {"stop_id": "BMRCL_P18", "name": "Trinity", "lat": 12.9729, "lon": 77.6171, "type": "elevated"},
    {"stop_id": "BMRCL_P19", "name": "MG Road", "lat": 12.9754, "lon": 77.6066, "type": "elevated"},
    {"stop_id": "BMRCL_P20", "name": "Cubbon Park", "lat": 12.9809, "lon": 77.5973, "type": "underground"},
    {"stop_id": "BMRCL_P21", "name": "Dr. B.R. Ambedkar Vidhana Soudha", "lat": 12.9796, "lon": 77.5925, "type": "underground"},
    {"stop_id": "BMRCL_P22", "name": "Sir M. Visveshwaraya Central College", "lat": 12.9744, "lon": 77.5852, "type": "underground"},
    {"stop_id": "BMRCL_INT01", "name": "Nadaprabhu Kempegowda Station, Majestic", "lat": 12.9756, "lon": 77.5728, "type": "underground", "is_interchange": True},
    {"stop_id": "BMRCL_P23", "name": "City Railway Station", "lat": 12.9772, "lon": 77.5663, "type": "underground"},
    {"stop_id": "BMRCL_P24", "name": "Magadi Road", "lat": 12.9756, "lon": 77.5552, "type": "elevated"},
    {"stop_id": "BMRCL_P25", "name": "Hosahalli", "lat": 12.9746, "lon": 77.5457, "type": "elevated"},
    {"stop_id": "BMRCL_P26", "name": "Vijayanagar", "lat": 12.9698, "lon": 77.5375, "type": "elevated"},
    {"stop_id": "BMRCL_P27", "name": "Attiguppe", "lat": 12.9622, "lon": 77.5332, "type": "elevated"},
    {"stop_id": "BMRCL_P28", "name": "Deepanjali Nagar", "lat": 12.9525, "lon": 77.5348, "type": "elevated"},
    {"stop_id": "BMRCL_P29", "name": "Mysuru Road", "lat": 12.9469, "lon": 77.5300, "type": "elevated"},
    {"stop_id": "BMRCL_P30", "name": "Nayandahalli", "lat": 12.9412, "lon": 77.5225, "type": "elevated"},
    {"stop_id": "BMRCL_P31", "name": "Rajarajeshwari Nagar", "lat": 12.9360, "lon": 77.5147, "type": "elevated"},
    {"stop_id": "BMRCL_P32", "name": "Jnanabharathi", "lat": 12.9304, "lon": 77.5028, "type": "elevated"},
    {"stop_id": "BMRCL_P33", "name": "Pattanagere", "lat": 12.9242, "lon": 77.4947, "type": "elevated"},
    {"stop_id": "BMRCL_P34", "name": "Kengeri Bus Terminal", "lat": 12.9174, "lon": 77.4851, "type": "elevated"},
    {"stop_id": "BMRCL_P35", "name": "Kengeri", "lat": 12.9095, "lon": 77.4764, "type": "elevated"},
    {"stop_id": "BMRCL_P36", "name": "Challaghatta", "lat": 12.9015, "lon": 77.4650, "type": "elevated"},
]

# Genuine Namma Metro Green Line Stations (Madavara / Nagasandra to Silk Institute)
BMRCL_GREEN_LINE_STATIONS = [
    {"stop_id": "BMRCL_G01", "name": "Madavara (BIEC)", "lat": 13.0645, "lon": 77.4852, "type": "elevated"},
    {"stop_id": "BMRCL_G02", "name": "Chikkabidarakallu", "lat": 13.0532, "lon": 77.4960, "type": "elevated"},
    {"stop_id": "BMRCL_G03", "name": "Manjunathanagar", "lat": 13.0428, "lon": 77.5038, "type": "elevated"},
    {"stop_id": "BMRCL_G04", "name": "Nagasandra", "lat": 13.0478, "lon": 77.5002, "type": "elevated"},
    {"stop_id": "BMRCL_G05", "name": "Dasarahalli", "lat": 13.0435, "lon": 77.5132, "type": "elevated"},
    {"stop_id": "BMRCL_G06", "name": "Jalahalli", "lat": 13.0390, "lon": 77.5195, "type": "elevated"},
    {"stop_id": "BMRCL_G07", "name": "Peenya Industry", "lat": 13.0360, "lon": 77.5255, "type": "elevated"},
    {"stop_id": "BMRCL_G08", "name": "Peenya", "lat": 13.0328, "lon": 77.5273, "type": "elevated"},
    {"stop_id": "BMRCL_G09", "name": "Goraguntepalya", "lat": 13.0285, "lon": 77.5412, "type": "elevated"},
    {"stop_id": "BMRCL_G10", "name": "Yeshwantpur", "lat": 13.0233, "lon": 77.5501, "type": "elevated"},
    {"stop_id": "BMRCL_G11", "name": "Sandal Soap Factory", "lat": 13.0147, "lon": 77.5540, "type": "elevated"},
    {"stop_id": "BMRCL_G12", "name": "Mahalakshmi", "lat": 13.0078, "lon": 77.5492, "type": "elevated"},
    {"stop_id": "BMRCL_G13", "name": "Rajajinagar", "lat": 13.0003, "lon": 77.5502, "type": "elevated"},
    {"stop_id": "BMRCL_G14", "name": "Mahakavi Kuvempu Road", "lat": 12.9898, "lon": 77.5562, "type": "elevated"},
    {"stop_id": "BMRCL_G15", "name": "Srirampura", "lat": 12.9965, "lon": 77.5630, "type": "elevated"},
    {"stop_id": "BMRCL_G16", "name": "Sampige Road (Mantri Square)", "lat": 12.9912, "lon": 77.5710, "type": "elevated"},
    {"stop_id": "BMRCL_INT01", "name": "Nadaprabhu Kempegowda Station, Majestic", "lat": 12.9756, "lon": 77.5728, "type": "underground", "is_interchange": True},
    {"stop_id": "BMRCL_G17", "name": "Chickpete", "lat": 12.9678, "lon": 77.5745, "type": "underground"},
    {"stop_id": "BMRCL_G18", "name": "Krishna Rajendra Market", "lat": 12.9615, "lon": 77.5752, "type": "underground"},
    {"stop_id": "BMRCL_G19", "name": "National College", "lat": 12.9510, "lon": 77.5732, "type": "elevated"},
    {"stop_id": "BMRCL_G20", "name": "Lalbagh", "lat": 12.9460, "lon": 77.5801, "type": "elevated"},
    {"stop_id": "BMRCL_G21", "name": "South End Circle", "lat": 12.9378, "lon": 77.5803, "type": "elevated"},
    {"stop_id": "BMRCL_G22", "name": "Jayanagar", "lat": 12.9301, "lon": 77.5802, "type": "elevated"},
    {"stop_id": "BMRCL_G23", "name": "Rashtreeya Vidyalaya Road", "lat": 12.9218, "lon": 77.5801, "type": "elevated"},
    {"stop_id": "BMRCL_G24", "name": "Banashankari", "lat": 12.9152, "lon": 77.5736, "type": "elevated"},
    {"stop_id": "BMRCL_G25", "name": "Jaya Prakash Nagar", "lat": 12.9075, "lon": 77.5735, "type": "elevated"},
    {"stop_id": "BMRCL_G26", "name": "Yelachenahalli", "lat": 12.8958, "lon": 77.5702, "type": "elevated"},
    {"stop_id": "BMRCL_G27", "name": "Konanakunte Cross", "lat": 12.8872, "lon": 77.5685, "type": "elevated"},
    {"stop_id": "BMRCL_G28", "name": "Doddakallasandra", "lat": 12.8765, "lon": 77.5601, "type": "elevated"},
    {"stop_id": "BMRCL_G29", "name": "Vajarahalli", "lat": 12.8682, "lon": 77.5522, "type": "elevated"},
    {"stop_id": "BMRCL_G30", "name": "Thalaghattapura", "lat": 12.8601, "lon": 77.5420, "type": "elevated"},
    {"stop_id": "BMRCL_G31", "name": "Silk Institute", "lat": 12.8510, "lon": 77.5320, "type": "elevated"},
]

BMRCL_ROUTES = [
    {
        "route_id": "BMRCL_LINE_1",
        "route_short_name": "Purple Line",
        "route_long_name": "Whitefield (Kadugodi) - Challaghatta",
        "route_color": "#7B1FA2",
        "station_count": len(BMRCL_PURPLE_LINE_STATIONS),
        "operating_hours": "05:00 - 23:30 IST",
        "peak_headway_min": 3.0,
        "offpeak_headway_min": 7.0,
    },
    {
        "route_id": "BMRCL_LINE_2",
        "route_short_name": "Green Line",
        "route_long_name": "Madavara (BIEC) - Silk Institute",
        "route_color": "#2E7D32",
        "station_count": len(BMRCL_GREEN_LINE_STATIONS),
        "operating_hours": "05:00 - 23:30 IST",
        "peak_headway_min": 4.0,
        "offpeak_headway_min": 8.0,
    },
]


def get_all_bengaluru_stations() -> List[Dict[str, Any]]:
    """Returns combined unique list of Bengaluru Metro stations."""
    seen_ids = set()
    stations = []
    for s in BMRCL_PURPLE_LINE_STATIONS:
        if s["stop_id"] not in seen_ids:
            seen_ids.add(s["stop_id"])
            item = dict(s)
            item["line"] = "Purple Line"
            item["city"] = "Bengaluru"
            stations.append(item)
    for s in BMRCL_GREEN_LINE_STATIONS:
        if s["stop_id"] not in seen_ids:
            seen_ids.add(s["stop_id"])
            item = dict(s)
            item["line"] = "Green Line"
            item["city"] = "Bengaluru"
            stations.append(item)
    return stations


def build_bengaluru_map_figure(
    selected_line: str = "All",
    highlight_station: Optional[str] = None,
    offline_fallback: bool = False
) -> go.Figure:
    """
    Creates an interactive Plotly map or an offline Cartesian fallback visualization.
    Uses open OpenStreetMap styles without paid API tokens.
    """
    if offline_fallback:
        return _build_offline_schematic_map(selected_line, highlight_station)

    fig = go.Figure()

    # 1. Purple Line Alignment
    if selected_line in ("All", "Purple Line"):
        p_lats = [s["lat"] for s in BMRCL_PURPLE_LINE_STATIONS]
        p_lons = [s["lon"] for s in BMRCL_PURPLE_LINE_STATIONS]
        p_names = [f"<b>{s['name']}</b><br>Line: Purple Line<br>Type: {s['type']}" for s in BMRCL_PURPLE_LINE_STATIONS]

        # Track line
        fig.add_trace(ScatterMapTrace(
            lat=p_lats,
            lon=p_lons,
            mode="lines",
            line=dict(width=4, color="#9C27B0"),
            name="Purple Line Alignment",
            hoverinfo="none",
        ))

        # Station markers
        fig.add_trace(ScatterMapTrace(
            lat=p_lats,
            lon=p_lons,
            mode="markers+text",
            marker=dict(size=9, color="#E1BEE7"),
            text=[s["name"] if s.get("is_interchange") else "" for s in BMRCL_PURPLE_LINE_STATIONS],
            textposition="top right",
            hovertext=p_names,
            hoverinfo="text",
            name="Purple Line Stations",
        ))

    # 2. Green Line Alignment
    if selected_line in ("All", "Green Line"):
        g_lats = [s["lat"] for s in BMRCL_GREEN_LINE_STATIONS]
        g_lons = [s["lon"] for s in BMRCL_GREEN_LINE_STATIONS]
        g_names = [f"<b>{s['name']}</b><br>Line: Green Line<br>Type: {s['type']}" for s in BMRCL_GREEN_LINE_STATIONS]

        # Track line
        fig.add_trace(ScatterMapTrace(
            lat=g_lats,
            lon=g_lons,
            mode="lines",
            line=dict(width=4, color="#4CAF50"),
            name="Green Line Alignment",
            hoverinfo="none",
        ))

        # Station markers
        fig.add_trace(ScatterMapTrace(
            lat=g_lats,
            lon=g_lons,
            mode="markers+text",
            marker=dict(size=9, color="#C8E6C9"),
            text=[s["name"] if s.get("is_interchange") else "" for s in BMRCL_GREEN_LINE_STATIONS],
            textposition="bottom left",
            hovertext=g_names,
            hoverinfo="text",
            name="Green Line Stations",
        ))

    # 3. Kempegowda Majestic Interchange marker
    majestic = BMRCL_PURPLE_LINE_STATIONS[22]
    fig.add_trace(ScatterMapTrace(
        lat=[majestic["lat"]],
        lon=[majestic["lon"]],
        mode="markers+text",
        marker=dict(size=15, color="#FFD700"),
        text=["Majestic Interchange (Lines 1 & 2)"],
        textposition="top center",
        hovertext=["<b>Kempegowda Majestic Interchange</b><br>Transfer point between Purple & Green Lines<br>Footfall: ~100k daily"],
        hoverinfo="text",
        name="Majestic Central Interchange",
    ))

    # Highlight specific station if requested
    if highlight_station:
        for s in get_all_bengaluru_stations():
            if s["name"] == highlight_station or s["stop_id"] == highlight_station:
                fig.add_trace(ScatterMapTrace(
                    lat=[s["lat"]],
                    lon=[s["lon"]],
                    mode="markers",
                    marker=dict(size=18, color="#00E5FF"),
                    hovertext=[f"<b>SELECTED: {s['name']}</b>"],
                    hoverinfo="text",
                    name="Selected Station",
                ))
                break

    # Layout using OpenStreetMap tile style (no paid tokens required)
    center_lat = 12.9756
    center_lon = 77.5728

    map_cfg = dict(
        style="open-street-map",
        center=dict(lat=center_lat, lon=center_lon),
        zoom=10.5,
    )

    layout_kwargs = dict(
        margin=dict(l=0, r=0, t=30, b=0),
        height=520,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(15, 23, 42, 0.8)",
            font=dict(color="#E2E8F0", size=11),
        ),
        paper_bgcolor="#0b0f19",
        annotations=[
            dict(
                text="Map data © OpenStreetMap contributors | BMRCL Transit Geometry via OpenCity.in",
                showarrow=False,
                xref="paper",
                yref="paper",
                x=0.01,
                y=0.01,
                font=dict(color="#94A3B8", size=9),
                bgcolor="rgba(11, 15, 25, 0.7)",
            )
        ]
    )

    if hasattr(go, "Scattermap"):
        fig.update_layout(map=map_cfg, **layout_kwargs)
    else:
        fig.update_layout(mapbox=map_cfg, **layout_kwargs)

    return fig


def _build_offline_schematic_map(selected_line: str, highlight_station: Optional[str]) -> go.Figure:
    """
    Offline fallback visualization: high-contrast Cartesian schematic network.
    Renders cleanly when tile servers or external network connections are inaccessible.
    """
    fig = go.Figure()

    if selected_line in ("All", "Purple Line"):
        p_lons = [s["lon"] for s in BMRCL_PURPLE_LINE_STATIONS]
        p_lats = [s["lat"] for s in BMRCL_PURPLE_LINE_STATIONS]
        p_labels = [s["name"] for s in BMRCL_PURPLE_LINE_STATIONS]

        fig.add_trace(go.Scatter(
            x=p_lons,
            y=p_lats,
            mode="lines+markers",
            line=dict(color="#AB47BC", width=4),
            marker=dict(size=8, color="#E1BEE7"),
            text=p_labels,
            hoverinfo="text",
            name="Purple Line (Offline Grid)",
        ))

    if selected_line in ("All", "Green Line"):
        g_lons = [s["lon"] for s in BMRCL_GREEN_LINE_STATIONS]
        g_lats = [s["lat"] for s in BMRCL_GREEN_LINE_STATIONS]
        g_labels = [s["name"] for s in BMRCL_GREEN_LINE_STATIONS]

        fig.add_trace(go.Scatter(
            x=g_lons,
            y=g_lats,
            mode="lines+markers",
            line=dict(color="#66BB6A", width=4),
            marker=dict(size=8, color="#C8E6C9"),
            text=g_labels,
            hoverinfo="text",
            name="Green Line (Offline Grid)",
        ))

    # Majestic Interchange
    majestic = BMRCL_PURPLE_LINE_STATIONS[22]
    fig.add_trace(go.Scatter(
        x=[majestic["lon"]],
        y=[majestic["lat"]],
        mode="markers+text",
        marker=dict(size=14, color="#FFD700", symbol="star"),
        text=["Majestic Interchange"],
        textposition="top right",
        hoverinfo="text",
        name="Kempegowda Majestic",
    ))

    fig.update_layout(
        title=dict(
            text="Bengaluru Metro Network — Offline Geographic Schematic Grid",
            font=dict(color="#38BDF8", size=14),
            y=0.96,
            x=0.02,
            xanchor="left",
            yanchor="top",
        ),
        xaxis=dict(title="Longitude (°E)", gridcolor="#1E293B", color="#94A3B8"),
        yaxis=dict(title="Latitude (°N)", gridcolor="#1E293B", color="#94A3B8"),
        plot_bgcolor="#0B0F19",
        paper_bgcolor="#0B0F19",
        height=540,
        margin=dict(l=50, r=30, t=80, b=60),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.04,
            xanchor="right",
            x=0.98,
            font=dict(color="#E2E8F0", size=10),
            bgcolor="rgba(15, 23, 42, 0.8)",
        ),
        annotations=[
            dict(
                text="OFFLINE DEMONSTRATION MODE: Showing accurate WGS84 Cartesian coordinates.",
                showarrow=False,
                xref="paper",
                yref="paper",
                x=0.5,
                y=-0.12,
                font=dict(color="#F59E0B", size=10),
                bgcolor="rgba(245, 158, 11, 0.15)",
                bordercolor="#F59E0B",
                borderwidth=1,
            )
        ]
    )
    return fig
