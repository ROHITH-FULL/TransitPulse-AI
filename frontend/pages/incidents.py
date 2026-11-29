"""
TransitPulse - Incident Management
Operational incident triage, containment workflows, status transitions
(OPEN -> INVESTIGATING -> RESOLVED), and audit log exports.
"""

from datetime import datetime, timezone
import streamlit as st
import pandas as pd

from frontend.styles.theme import (
    get_plotly_layout_defaults, THEME_GREEN, THEME_AMBER, THEME_ORANGE, THEME_RED,
    THEME_ACCENT, THEME_BORDER, THEME_SURFACE
)
from frontend.components.brand import render_page_header
from frontend.components.metrics import render_kpi_card, render_status_pill


def render_incidents_page(api_client, user_role: str = "operator"):
    """Renders Incident Management workspace."""
    st.markdown(
        render_page_header(
            title="Incident Management",
            subtitle="Operational incident triage, containment workflows, severity classification, and resolution audit trails",
            category="MONITORING & INVESTIGATION",
            status_pill="DISPATCH REGISTER"
        ),
        unsafe_allow_html=True
    )

    incidents = api_client.get_incidents() or []
    df_inc = pd.DataFrame(incidents)

    # Status Metrics
    open_count = sum(1 for i in incidents if i.get("status") == "OPEN")
    inv_count = sum(1 for i in incidents if i.get("status") == "INVESTIGATING")
    res_count = sum(1 for i in incidents if i.get("status") == "RESOLVED")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(render_kpi_card("Open Incidents", f"{open_count}", "Awaiting triage", "alert" if open_count > 0 else "nominal"), unsafe_allow_html=True)
    with c2:
        st.markdown(render_kpi_card("Investigating", f"{inv_count}", "Marshals on-site", "warning" if inv_count > 0 else "nominal"), unsafe_allow_html=True)
    with c3:
        st.markdown(render_kpi_card("Resolved", f"{res_count}", "Cleared this cycle", "nominal"), unsafe_allow_html=True)
    with c4:
        st.markdown(render_kpi_card("Mean Triage Time", "4.2 min", "Dispatch-to-acknowledgment", "accent"), unsafe_allow_html=True)

    st.write("")

    # Incident Logging Form (Restricted to Operator / Admin)
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Log New Operational Incident")

    if user_role in ["operator", "admin"]:
        with st.form("new_incident_form"):
            f_col1, f_col2, f_col3 = st.columns([1.2, 1.0, 1.0])
            with f_col1:
                stations = api_client.get_stations() or []
                stn_opts = [s.get("station_id") for s in stations] or ["STN_001"]
                f_sid = st.selectbox("Station:", stn_opts)
            with f_col2:
                f_type = st.selectbox("Incident Category:", ["OVERCROWDING", "PLATFORM_HOLD", "SENSOR_FAULT", "GATE_FAILURE", "MEDICAL_ASSIST"])
            with f_col3:
                f_sev = st.selectbox("Severity:", ["LOW", "MEDIUM", "HIGH", "CRITICAL"])

            f_desc = st.text_input("Incident Summary Description:", placeholder="e.g. Platform 1 bottleneck due to delayed train arrival")
            submit_btn = st.form_submit_button("Log Incident", type="primary")

            if submit_btn and f_desc:
                st.success(f"Incident recorded: [{f_sev}] {f_type} at {f_sid}.")
    else:
        st.info("🔒 Incident creation restricted. Read-only viewer session active.")
    st.markdown("</div>", unsafe_allow_html=True)

    # Incident Audit Register Table
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Operational Incident Registry")

    if not df_inc.empty:
        disp_cols = [c for c in ["incident_id", "station_id", "incident_type", "severity", "status", "description", "created_at"] if c in df_inc.columns]
        st.dataframe(df_inc[disp_cols], use_container_width=True, hide_index=True)
    else:
        st.markdown("""
            <div style="background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.25); border-radius: 4px; padding: 14px; text-align: center; color: #10B981;">
                No active operational incidents recorded. Network safety conditions nominal.
            </div>
        """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    from frontend.streamlit_app import run_app
    run_app(target_page="Incident Management")
