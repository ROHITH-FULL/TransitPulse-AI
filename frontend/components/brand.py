"""
TransitPulse - Brand Identity & Header UI Components
Provides original vector branding, SVG logos, favicons, and application headers.
"""

from typing import Optional


def get_logo_svg() -> str:
    """Returns raw SVG string for the primary TransitPulse logo."""
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 64" width="230" height="46" fill="none">
<defs>
<linearGradient id="tp-pulse-grad" x1="6" y1="32" x2="58" y2="32" gradientUnits="userSpaceOnUse">
<stop offset="0%" stop-color="#00E5FF"/>
<stop offset="50%" stop-color="#0088FF"/>
<stop offset="100%" stop-color="#10B981"/>
</linearGradient>
</defs>
<g id="tp-mark">
<path d="M 32 8 L 56 22 L 56 46 L 32 58 L 8 46 L 8 22 Z" stroke="#1B3350" stroke-width="1.5" stroke-dasharray="3 3" fill="none" opacity="0.6"/>
<path d="M 12 42 L 32 18 L 52 42" stroke="#1E3A5F" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M 10 32 L 54 32" stroke="#1E3A5F" stroke-width="3" stroke-linecap="round"/>
<path d="M 8 32 Q 20 32, 24 22 T 32 18 T 40 42 T 48 32 L 56 32" stroke="url(#tp-pulse-grad)" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
<circle cx="12" cy="42" r="4.5" fill="#0B131E" stroke="#00E5FF" stroke-width="2"/>
<circle cx="12" cy="42" r="1.8" fill="#00E5FF"/>
<circle cx="32" cy="18" r="6" fill="#0B131E" stroke="#0088FF" stroke-width="2.5"/>
<circle cx="32" cy="18" r="2.5" fill="#FFFFFF"/>
<circle cx="52" cy="42" r="4.5" fill="#0B131E" stroke="#10B981" stroke-width="2"/>
<circle cx="52" cy="42" r="1.8" fill="#10B981"/>
</g>
<g id="tp-wordmark" transform="translate(72, 0)">
<text x="0" y="34" font-family="'DM Sans', 'Inter', -apple-system, sans-serif" font-weight="700" font-size="23" fill="#FFFFFF" letter-spacing="0.8">TRANSIT<tspan fill="#00A3FF">PULSE</tspan></text>
<text x="1" y="49" font-family="'DM Sans', 'Inter', -apple-system, sans-serif" font-weight="600" font-size="8.5" fill="#8DA5C0" letter-spacing="2.0">URBAN MOBILITY INTELLIGENCE</text>
</g>
</svg>"""


def get_compact_logo_svg(size: int = 36) -> str:
    """Returns compact SVG logo for sidebar collapsed view or header pill."""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="{size}" height="{size}" fill="none">
<defs>
<linearGradient id="tpc-pulse-grad" x1="6" y1="32" x2="58" y2="32" gradientUnits="userSpaceOnUse">
<stop offset="0%" stop-color="#00E5FF"/>
<stop offset="50%" stop-color="#0088FF"/>
<stop offset="100%" stop-color="#10B981"/>
</linearGradient>
</defs>
<path d="M 32 8 L 56 22 L 56 46 L 32 58 L 8 46 L 8 22 Z" stroke="#1B3350" stroke-width="1.5" stroke-dasharray="3 3" fill="none" opacity="0.6"/>
<path d="M 12 42 L 32 18 L 52 42" stroke="#1E3A5F" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M 10 32 L 54 32" stroke="#1E3A5F" stroke-width="3" stroke-linecap="round"/>
<path d="M 8 32 Q 20 32, 24 22 T 32 18 T 40 42 T 48 32 L 56 32" stroke="url(#tpc-pulse-grad)" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
<circle cx="12" cy="42" r="4.5" fill="#0B131E" stroke="#00E5FF" stroke-width="2"/>
<circle cx="12" cy="42" r="1.8" fill="#00E5FF"/>
<circle cx="32" cy="18" r="6" fill="#0B131E" stroke="#0088FF" stroke-width="2.5"/>
<circle cx="32" cy="18" r="2.5" fill="#FFFFFF"/>
<circle cx="52" cy="42" r="4.5" fill="#0B131E" stroke="#10B981" stroke-width="2"/>
<circle cx="52" cy="42" r="1.8" fill="#10B981"/>
</svg>"""


def render_page_header(
    title: str,
    subtitle: str,
    category: str = "OPERATIONS",
    status_pill: Optional[str] = None
) -> str:
    """
    Renders a unified, modern operations-center page header.
    Free of emojis, clear visual hierarchy, subtle metadata pill.
    Zero leading whitespace to prevent CommonMark code-block parsing.
    """
    pill_html = ""
    if status_pill:
        pill_html = f'<span style="background: rgba(0, 163, 255, 0.10); color: #00A3FF; border: 1px solid rgba(0, 163, 255, 0.35); font-size: 11px; font-weight: 700; padding: 3px 8px; border-radius: 4px; letter-spacing: 0.5px;">{status_pill}</span>'

    return (
        '<div style="margin-bottom: 22px; padding-bottom: 12px; border-bottom: 1px solid #162436;">'
        '<div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 4px;">'
        f'<div style="display: flex; align-items: center; gap: 10px;"><span style="font-size: 10.5px; font-weight: 700; color: #00A3FF; letter-spacing: 1.5px; text-transform: uppercase;">{category}</span>{pill_html}</div>'
        '<div style="color: #647B96; font-size: 11px; font-family: monospace;">TRANSITPULSE // OPERATIONAL CONSOLE</div>'
        '</div>'
        f'<h1 style="margin: 0; font-size: 26px; font-weight: 700; color: #FFFFFF; letter-spacing: -0.5px;">{title}</h1>'
        f'<p style="color: #8DA5C0; font-size: 13.5px; margin: 4px 0 0 0; line-height: 1.5;">{subtitle}</p>'
        '</div>'
    )
