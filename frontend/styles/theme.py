"""
TransitPulse - Design System & UI Styling
Enterprise Operations Center Visual System:
- Deep navy/charcoal surfaces with high contrast readability
- Single primary brand accent: TransitPulse Cobalt (#00A3FF)
- Multi-channel semantic severity: Emerald, Amber, Orange, Crimson
- Monospace precision for telemetry metrics
- Responsive breakpoints for mobile/tablet devices
"""

# Brand Color Palette Tokens
THEME_BG = "#08101A"             # Dark canvas background
THEME_SURFACE = "#0F1724"        # Primary container surface
THEME_CARD_BG = "#131E2D"        # Card background surface
THEME_BORDER = "#1E2C3D"         # Neutral subtle border
THEME_BORDER_HOVER = "#2D4258"   # Border hover state
THEME_ACCENT = "#00A3FF"         # Primary brand accent (Cobalt)
THEME_CYAN = "#00A3FF"           # Backwards compatibility alias
THEME_BLUE = "#0077EE"
THEME_GREEN = "#10B981"          # Nominal operational status
THEME_AMBER = "#F59E0B"          # Moderate / Advisory status
THEME_ORANGE = "#F97316"         # High congestion status
THEME_RED = "#EF4444"            # Critical / Alarm status
THEME_TEXT_MAIN = "#F8FAFC"      # High contrast foreground text
THEME_TEXT_MUTED = "#8DA5C0"     # Secondary labels and descriptions
THEME_TEXT_FAINT = "#52677E"     # Footers, captions, minor metadata


def get_custom_css() -> str:
    """Returns CSS markdown string for Streamlit injection."""
    return f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,wght@0,400;0,500;0,600;0,700;1,400&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

    /* Global Typography & Canvas */
    html, body, [class*="css"] {{
        font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }}

    .stApp {{
        background-color: {THEME_BG};
        color: {THEME_TEXT_MAIN};
    }}

    /* Sidebar Restyling */
    [data-testid="stSidebar"] {{
        background-color: #0B131E;
        border-right: 1px solid {THEME_BORDER};
    }}

    /* Suppress default Streamlit multi-page sidebar navigation header */
    [data-testid="stSidebarNav"] {{
        display: none !important;
    }}

    [data-testid="stSidebar"] * {{
        color: #DDE7F3 !important;
    }}

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{
        font-size: 13px;
    }}

    /* Layout Spacing */
    .block-container {{
        padding-top: 1.2rem;
        padding-bottom: 2.2rem;
        max-width: 1580px;
    }}

    /* Headings */
    h1, h2, h3, h4 {{
        font-family: 'DM Sans', sans-serif !important;
        font-weight: 700 !important;
        color: {THEME_TEXT_MAIN} !important;
        letter-spacing: -0.3px;
    }}

    /* Industrial Metric Cards */
    .metric-card {{
        background: {THEME_CARD_BG};
        border: 1px solid {THEME_BORDER};
        border-radius: 8px;
        padding: 14px 18px;
        min-height: 98px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.20);
        transition: border-color 0.15s ease;
    }}
    .metric-card:hover {{
        border-color: {THEME_BORDER_HOVER};
    }}
    .metric-label {{
        color: {THEME_TEXT_MUTED};
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 1.1px;
        font-weight: 600;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .metric-value {{
        color: #FFFFFF;
        font-family: 'JetBrains Mono', monospace;
        font-size: 24px;
        font-weight: 700;
        margin-top: 4px;
        line-height: 1.2;
    }}
    .metric-note {{
        color: #728AA3;
        font-size: 11px;
        margin-top: 4px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}

    /* Operations Section Containers */
    .tp-section {{
        background: {THEME_SURFACE};
        border: 1px solid {THEME_BORDER};
        border-radius: 8px;
        padding: 18px 20px;
        margin-bottom: 16px;
    }}

    /* Status Pills & Multi-Channel Badges */
    .risk-badge {{
        display: inline-block;
        padding: 3px 9px;
        border-radius: 4px;
        font-size: 10.5px;
        font-weight: 700;
        letter-spacing: 0.6px;
        font-family: monospace;
        text-transform: uppercase;
    }}
    .risk-normal {{
        background: rgba(16, 185, 129, 0.12);
        color: {THEME_GREEN};
        border: 1px solid rgba(16, 185, 129, 0.35);
    }}
    .risk-moderate {{
        background: rgba(245, 158, 11, 0.12);
        color: {THEME_AMBER};
        border: 1px solid rgba(245, 158, 11, 0.35);
    }}
    .risk-high {{
        background: rgba(249, 115, 22, 0.12);
        color: {THEME_ORANGE};
        border: 1px solid rgba(249, 115, 22, 0.35);
    }}
    .risk-critical {{
        background: rgba(239, 68, 68, 0.18);
        color: {THEME_RED};
        border: 1px solid rgba(239, 68, 68, 0.60);
    }}

    /* Navigation Radio Items Styling */
    div[data-testid="stRadio"] > div {{
        gap: 3px;
    }}

    div[data-testid="stRadio"] label {{
        padding: 7px 12px !important;
        border-radius: 6px !important;
        transition: background 0.15s ease !important;
        font-size: 13px !important;
        cursor: pointer !important;
    }}

    div[data-testid="stRadio"] label:hover {{
        background: rgba(0, 163, 255, 0.10) !important;
    }}

    /* Streamlit Buttons */
    .stButton > button {{
        border-radius: 6px;
        font-weight: 600;
        font-size: 13px;
        border: 1px solid {THEME_BORDER};
        transition: all 0.15s ease;
    }}
    .stButton > button:hover {{
        border-color: {THEME_ACCENT};
    }}

    /* Dataframe tables */
    .stDataFrame {{
        border: 1px solid {THEME_BORDER};
        border-radius: 6px;
    }}

    /* Clean Dividers */
    hr {{
        border-color: {THEME_BORDER} !important;
        margin: 14px 0 !important;
    }}

    /* Responsive Breakpoints for Tablet & Mobile (max-width: 900px) */
    @media (max-width: 900px) {{
        .metric-value {{
            font-size: 20px !important;
        }}
        .metric-card {{
            padding: 10px 12px !important;
            min-height: auto !important;
        }}
        .tp-section {{
            padding: 12px 14px !important;
        }}
    }}
    </style>
    """


def get_plotly_layout_defaults() -> dict:
    """Returns dark operations-center styling dictionary for Plotly figures."""
    return dict(
        paper_bgcolor=THEME_SURFACE,
        plot_bgcolor=THEME_SURFACE,
        font=dict(color="#C9D6E5", family="DM Sans, sans-serif"),
        margin=dict(l=10, r=10, t=32, b=10),
        xaxis=dict(
            gridcolor="#182535",
            zerolinecolor="#182535",
            linecolor="#1E2C3D"
        ),
        yaxis=dict(
            gridcolor="#182535",
            zerolinecolor="#182535",
            linecolor="#1E2C3D"
        )
    )


def get_widget_width_kw(widget_fn=None, default: str = "stretch") -> dict:
    """
    Returns {'width': 'stretch'} on modern Streamlit releases where width='stretch'
    is supported and use_container_width is deprecated.
    Falls back to {'use_container_width': True} on older releases.
    """
    import inspect
    import streamlit as st
    target = widget_fn or st.image
    try:
        sig = inspect.signature(target)
        if "width" in sig.parameters:
            return {"width": default}
    except Exception:
        pass
    return {"use_container_width": True}

