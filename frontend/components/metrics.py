"""
TransitPulse - Reusable Telemetry & Metric Card UI Components
Provides standard operations-center cards, status pills, and data provenance tags.
Formatted with zero leading whitespace to prevent Markdown code-block escaping.
"""

from typing import Optional


def render_kpi_card(
    label: str,
    value: str,
    note: str = "",
    status: str = "nominal",
    delta: Optional[str] = None
) -> str:
    """Renders an industrial-grade KPI card."""
    color_map = {
        "nominal": "#10B981",
        "warning": "#F59E0B",
        "alert": "#EF4444",
        "accent": "#00A3FF",
        "neutral": "#FFFFFF",
        "muted": "#94A3B8"
    }
    val_color = color_map.get(status, "#FFFFFF")
    
    delta_html = ""
    if delta:
        delta_html = f'<span style="font-size: 11px; margin-left: 6px; color: #8DA5C0;">({delta})</span>'

    return (
        '<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value" style="color: {val_color};">{value} {delta_html}</div>'
        f'<div class="metric-note">{note}</div>'
        '</div>'
    )


def render_data_provenance_badge(source_type: str) -> str:
    """Renders data provenance badge."""
    configs = {
        "telemetry": {
            "label": "LIVE SENSOR TELEMETRY",
            "bg": "rgba(16, 185, 129, 0.12)",
            "border": "rgba(16, 185, 129, 0.35)",
            "color": "#10B981"
        },
        "ml": {
            "label": "XGBOOST ML INFERENCE",
            "bg": "rgba(0, 163, 255, 0.12)",
            "border": "rgba(0, 163, 255, 0.35)",
            "color": "#00A3FF"
        },
        "simulation": {
            "label": "MATHEMATICAL SIMULATION",
            "bg": "rgba(168, 85, 247, 0.12)",
            "border": "rgba(168, 85, 247, 0.35)",
            "color": "#C084FC"
        },
        "synthetic": {
            "label": "SYNTHETIC BENCHMARK",
            "bg": "rgba(245, 158, 11, 0.12)",
            "border": "rgba(245, 158, 11, 0.35)",
            "color": "#F59E0B"
        }
    }
    cfg = configs.get(source_type.lower(), configs["telemetry"])
    return (
        f'<span style="display: inline-flex; align-items: center; gap: 5px; background: {cfg["bg"]}; border: 1px solid {cfg["border"]}; color: {cfg["color"]}; padding: 3px 8px; border-radius: 4px; font-size: 10px; font-weight: 700; letter-spacing: 0.8px; font-family: monospace;">'
        f'<span style="width: 5px; height: 5px; border-radius: 50%; background: {cfg["color"]};"></span>'
        f'{cfg["label"]}'
        '</span>'
    )


def render_status_pill(status: str) -> str:
    """Renders multi-channel status pill."""
    s = str(status).upper()
    if s in ["NORMAL", "NOMINAL", "LOW"]:
        return '<span class="risk-badge risk-normal">● NORMAL</span>'
    elif s in ["MODERATE", "ADVISORY", "MEDIUM"]:
        return '<span class="risk-badge risk-moderate">▲ MODERATE</span>'
    elif s in ["HIGH"]:
        return '<span class="risk-badge risk-high">▲ HIGH</span>'
    elif s in ["CRITICAL", "ALARM"]:
        return '<span class="risk-badge risk-critical">■ CRITICAL</span>'
    else:
        return f'<span class="risk-badge" style="background: rgba(148, 163, 184, 0.15); color: #94A3B8; border: 1px solid rgba(148, 163, 184, 0.3);">○ {s}</span>'


def render_empty_state_panel(title: str, message: str) -> str:
    """Renders a clean empty state container."""
    return (
        '<div style="background: #0F1722; border: 1px dashed #243447; border-radius: 8px; padding: 24px; text-align: center; margin: 12px 0;">'
        '<div style="color: #647B96; font-size: 16px; margin-bottom: 4px;">○</div>'
        f'<div style="color: #E2E8F0; font-weight: 600; font-size: 13.5px; margin-bottom: 4px;">{title}</div>'
        f'<div style="color: #8DA5C0; font-size: 12px; max-width: 480px; margin: 0 auto; line-height: 1.5;">{message}</div>'
        '</div>'
    )
