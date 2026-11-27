"""
TransitPulse AI - Page 10: Administration & System Governance
Configures station operational capacities, crowd risk thresholds,
user role permissions, and database telemetry maintenance.
"""

import os
import json
import streamlit as st
import pandas as pd

from backend.database import SessionLocal
from backend.models.models import Station, ApplicationSetting, User


def render_administration_page(api_client, user_role: str = "admin"):
    """Renders Administration & Settings page."""
    st.markdown("""
        <div style="margin-bottom: 18px;">
            <h2 style="margin: 0;">Administration & System Governance</h2>
            <p style="color: #91a6bf; font-size: 14px; margin-top: 4px;">
                Station infrastructure parameters, crowd alert sensitivity, RBAC management, and data quality audits
            </p>
        </div>
    """, unsafe_allow_html=True)

    if user_role != "admin":
        st.warning("🔒 Administrative access restricted. You are currently viewing as **Operator** or **Viewer**. Switch your role in the sidebar to modify settings.")

    # 1. Configurable Crowd Thresholds
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Operational Crowd Threshold Sensitivity")
    st.caption("Adjust occupancy percentage boundaries for early-warning alarm triggers.")

    c1, c2, c3 = st.columns(3)
    with c1:
        mod_thresh = st.slider("Moderate Warning Level (%)", 40.0, 70.0, 60.0, 5.0, disabled=(user_role != "admin"))
    with c2:
        high_thresh = st.slider("High Alert Level (%)", 65.0, 85.0, 75.0, 5.0, disabled=(user_role != "admin"))
    with c3:
        crit_thresh = st.slider("Critical Alarm Level (%)", 80.0, 95.0, 85.0, 5.0, disabled=(user_role != "admin"))

    if user_role == "admin":
        if st.button("💾 Save Operational Thresholds", type="primary"):
            db = SessionLocal()
            try:
                # Update settings in DB
                for key, val in [("crowd_threshold_moderate", str(mod_thresh)), ("crowd_threshold_high", str(high_thresh)), ("crowd_threshold_critical", str(crit_thresh))]:
                    setting = db.query(ApplicationSetting).filter(ApplicationSetting.setting_key == key).first()
                    if setting:
                        setting.setting_value = val
                db.commit()
                st.success("Operational thresholds updated successfully.")
            finally:
                db.close()
    st.markdown("</div>", unsafe_allow_html=True)

    # 2. Station Capacity Configuration
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Station Infrastructure & Design Capacity")

    db = SessionLocal()
    try:
        stations = db.query(Station).all()
        stn_data = [{
            "Station ID": s.station_id,
            "Name": s.name,
            "Zone": s.zone,
            "Capacity": s.capacity,
            "Platforms": s.platform_count,
            "Active": s.is_active
        } for s in stations]
        st.dataframe(pd.DataFrame(stn_data), use_container_width=True, hide_index=True)
    finally:
        db.close()
    st.markdown("</div>", unsafe_allow_html=True)

    # 3. User Governance & Roles
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### User Role-Based Access Control (RBAC)")

    db = SessionLocal()
    try:
        users = db.query(User).all()
        user_table = [{
            "Username": u.username,
            "Full Name": u.full_name,
            "Email": u.email,
            "Role": u.role.upper(),
            "Active": u.is_active,
            "Created At": u.created_at.strftime("%Y-%m-%d %H:%M") if u.created_at else "N/A"
        } for u in users]
        st.dataframe(pd.DataFrame(user_table), use_container_width=True, hide_index=True)
    finally:
        db.close()
    st.markdown("</div>", unsafe_allow_html=True)

    # 4. Data Quality & Preprocessing Audit Report
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Historical Data Quality & Preprocessing Report")

    dq_path = "artifacts/data_quality_report.json"
    if os.path.exists(dq_path):
        with open(dq_path, "r") as f:
            dq = json.load(f)
        st.json(dq)
    else:
        st.info("Data quality audit report not found.")
    st.markdown("</div>", unsafe_allow_html=True)
