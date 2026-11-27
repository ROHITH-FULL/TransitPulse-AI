"""
TransitPulse AI - Frontend Theme & CSS Styling
Provides dark operations-center theme, responsive metric cards,
risk level badges, and custom styled containers.
"""

# Color Palette Constants
THEME_BG = "#08111f"
THEME_CARD_BG = "linear-gradient(135deg, #0e1b2c, #13243a)"
THEME_BORDER = "#22364e"
THEME_CYAN = "#00d2ff"
THEME_BLUE = "#1e88e5"
THEME_GREEN = "#38c99a"
THEME_AMBER = "#f1bd62"
THEME_RED = "#ef647b"
THEME_TEXT_MAIN = "#f4f7fc"
THEME_TEXT_MUTED = "#91a6bf"


def get_custom_css() -> str:
    """Returns CSS markdown string for Streamlit injection."""
    return f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'DM Sans', sans-serif;
    }}

    .stApp {{
        background: {THEME_BG};
        color: {THEME_TEXT_MAIN};
    }}

    [data-testid="stSidebar"] {{
        background: #0d1929;
        border-right: 1px solid #1c2e44;
    }}

    [data-testid="stSidebar"] * {{
        color: #dce7f5 !important;
    }}

    .block-container {{
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        max-width: 1550px;
    }}

    h1, h2, h3, h4 {{
        font-family: 'Space Grotesk', sans-serif !important;
        color: {THEME_TEXT_MAIN} !important;
        letter-spacing: -0.3px;
    }}

    /* Metric Cards */
    .metric-card {{
        background: {THEME_CARD_BG};
        border: 1px solid {THEME_BORDER};
        border-radius: 14px;
        padding: 16px 20px;
        min-height: 110px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }}
    .metric-card:hover {{
        border-color: #3b577d;
        transform: translateY(-2px);
    }}
    .metric-label {{
        color: {THEME_TEXT_MUTED};
        font-size: 11.5px;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        font-weight: 700;
    }}
    .metric-value {{
        color: #ffffff;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 28px;
        font-weight: 700;
        margin-top: 6px;
    }}
    .metric-note {{
        color: #7d96b3;
        font-size: 11.5px;
        margin-top: 4px;
    }}

    /* Section Containers */
    .tp-section {{
        background: #0d1a2b;
        border: 1px solid {THEME_BORDER};
        border-radius: 14px;
        padding: 20px 22px;
        margin-bottom: 18px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.2);
    }}

    /* Risk Badges / Status Pills */
    .risk-badge {{
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }}
    .risk-normal {{
        background: rgba(56, 201, 154, 0.15);
        color: {THEME_GREEN};
        border: 1px solid rgba(56, 201, 154, 0.4);
    }}
    .risk-moderate {{
        background: rgba(241, 189, 98, 0.15);
        color: {THEME_AMBER};
        border: 1px solid rgba(241, 189, 98, 0.4);
    }}
    .risk-high {{
        background: rgba(239, 100, 123, 0.15);
        color: {THEME_RED};
        border: 1px solid rgba(239, 100, 123, 0.4);
    }}
    .risk-critical {{
        background: rgba(255, 60, 90, 0.25);
        color: #ff4766;
        border: 1px solid #ff4766;
        font-weight: 800;
    }}

    /* Alert Banner */
    .alert-banner {{
        border-left: 4px solid #ef647b;
        background: #1e131d;
        padding: 12px 16px;
        border-radius: 4px 10px 10px 4px;
        margin-bottom: 14px;
    }}

    /* Header Accent */
    .header-badge {{
        background: rgba(0, 210, 255, 0.12);
        color: {THEME_CYAN};
        border: 1px solid rgba(0, 210, 255, 0.3);
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 11px;
        font-weight: 700;
        margin-left: 10px;
    }}
    </style>
    """


def get_plotly_layout_defaults() -> dict:
    """Returns dark themed styling dictionary for Plotly figures."""
    return dict(
        paper_bgcolor="#0d1a2b",
        plot_bgcolor="#0d1a2b",
        font=dict(color="#dbe8f7", family="DM Sans"),
        margin=dict(l=10, r=10, t=35, b=10),
        xaxis=dict(gridcolor="#1e324a", zerolinecolor="#1e324a"),
        yaxis=dict(gridcolor="#1e324a", zerolinecolor="#1e324a")
    )
