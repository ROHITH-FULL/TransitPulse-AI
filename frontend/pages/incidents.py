"""
TransitPulse AI - Page 8: Incident Management
Full operational dispatch workflow: real-time incident triage, operator assignment,
status lifecycle transitions (OPEN -> INVESTIGATING -> RESOLVED), and audit exports.
"""

import streamlit as st
import pandas as pd
from datetime import datetime, timezone

from frontend.styles.theme import THEME_RED, THEME_AMBER, THEME_GREEN


def render_incidents_page(api_client, user_role: str = "operator"):
    """Renders Incident Management page."""
    st.markdown("""
        <div style="margin-bottom: 18px;">
            <h2 style="margin: 0;">Incident Management & Operations Log</h2>
            <p style="color: #91a6bf; font-size: 14px; margin-top: 4px;">
                Centralized registry for public transit crowd safety incidents, station delays, and containment workflows
            </p>
        </div>
    """, unsafe_allow_html=True)

    incidents = api_client.get_incidents() or []
    df_inc = pd.DataFrame(incidents)

    # Top Status Counts
    open_count = sum(1 for i in incidents if i.get("status") == "OPEN")
    inv_count = sum(1 for i in incidents if i.get("status") == "INVESTIGATING")
    res_count = sum(1 for i in incidents if i.get("status") == "RESOLVED")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Open Incidents</div>
                <div class="metric-value" style="color: {'#ef647b' if open_count > 0 else '#38c99a'};">{open_count}</div>
                <div class="metric-note">Immediate action required</div>
            </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Under Investigation</div>
                <div class="metric-value" style="color: #f1bd62;">{inv_count}</div>
                <div class="metric-note">Station marshals on-site</div>
            </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Resolved Incidents</div>
                <div class="metric-value" style="color: #38c99a;">{res_count}</div>
                <div class="metric-note">Cleared during shift</div>
            </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Total Logged</div>
                <div class="metric-value">{len(incidents)}</div>
                <div class="metric-note">Shift audit entries</div>
            </div>
        """, unsafe_allow_html=True)

    st.write("")

    # Interactive Incident Table & Triage Actions
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Active Incident Log & Triage")

    if not df_inc.empty:
        for idx, row in df_inc.iterrows():
            stat_color = THEME_RED if row["status"] == "OPEN" else (THEME_AMBER if row["status"] == "INVESTIGATING" else THEME_GREEN)
            sev_badge = "risk-critical" if row["severity"] == "HIGH" else "risk-moderate"

            with st.container():
                st.markdown(f"""
                    <div style="background: #111d2e; border: 1px solid #1e324a; border-radius: 8px; padding: 14px 18px; margin-bottom: 12px;">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <div>
                                <span class="risk-badge {sev_badge}">{row['severity']}</span>
                                <strong style="color: #ffffff; font-size: 15px; margin-left: 10px;">{row['incident_id']} · {row['title']}</strong>
                                <span style="color: #8da5c0; font-size: 12px; margin-left: 10px;">Station: {row['station_id']}</span>
                            </div>
                            <div>
                                <span style="color: {stat_color}; font-weight: 700; font-size: 13px; text-transform: uppercase;">
                                    ● {row['status']}
                                </span>
                            </div>
                        </div>
                        <div style="color: #dce7f5; margin-top: 8px; font-size: 13.5px;">
                            {row['description']}
                        </div>
                        <div style="color: #00d2ff; margin-top: 6px; font-size: 13px;">
                            <strong>Advisory:</strong> {row['recommended_action']}
                        </div>
                        <div style="color: #8da5c0; margin-top: 4px; font-size: 12px;">
                            Reported: {row['reported_at'][:19] if row['reported_at'] else 'N/A'} | Assigned: <strong>{row['assigned_operator'] or 'Unassigned'}</strong>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

                # Action buttons for operators and admins
                if user_role in ["operator", "admin"]:
                    b1, b2, b3 = st.columns([1, 1, 4])
                    with b1:
                        if row["status"] != "INVESTIGATING":
                            if st.button(f"🔍 Investigate", key=f"inv_{row['incident_id']}"):
                                api_client.update_incident_status(row["incident_id"], "INVESTIGATING")
                                st.rerun()
                    with b2:
                        if row["status"] != "RESOLVED":
                            if st.button(f"✅ Resolve", key=f"res_{row['incident_id']}"):
                                api_client.update_incident_status(row["incident_id"], "RESOLVED")
                                st.rerun()
    else:
        st.info("No recorded incidents in the operational log.")

    st.markdown("</div>", unsafe_allow_html=True)

    # Download Incidents CSV
    if not df_inc.empty:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Export Incident Records")
        csv_bytes = df_inc.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇ Download Complete Incident Register (CSV)",
            data=csv_bytes,
            file_name=f"transitpulse_incidents_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv"
        )
        st.markdown("</div>", unsafe_allow_html=True)
