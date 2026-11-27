"""
TransitPulse - Administration
Infrastructure design capacity, operational alert sensitivity thresholds,
user role permissions (RBAC), and data quality validation reports.
"""

import os
import json
import streamlit as st
import pandas as pd

from backend.database import SessionLocal
from backend.models.models import Station, ApplicationSetting, User
from frontend.styles.theme import (
    get_plotly_layout_defaults, THEME_GREEN, THEME_AMBER, THEME_ORANGE, THEME_RED,
    THEME_ACCENT, THEME_BORDER, THEME_SURFACE
)
from frontend.components.brand import render_page_header
from frontend.components.metrics import render_kpi_card


def render_administration_page(api_client, user_role: str = "admin"):
    """Renders Administration & Settings page."""
    st.markdown(
        render_page_header(
            title="Administration",
            subtitle="Station design capacity, crowd alert sensitivity thresholds, RBAC permissions, and telemetry audits",
            category="SYSTEM MANAGEMENT",
            status_pill="RESTRICTED ACCESS" if user_role != "admin" else "ADMIN PRIVILEGES"
        ),
        unsafe_allow_html=True
    )

    if user_role != "admin":
        st.warning("🔒 Administrative access is read-only for your current role profile. Switch role in sidebar to modify operational settings.")

    # 1. Configurable Operational Thresholds
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Operational Alert Sensitivity Thresholds")
    st.caption("Adjust occupancy percentage triggers across station monitoring corridors.")

    c1, c2, c3 = st.columns(3)
    with c1:
        mod_thresh = st.slider("Moderate Alert Level (%)", 40.0, 70.0, 60.0, 5.0, disabled=(user_role != "admin"))
    with c2:
        high_thresh = st.slider("High Warning Level (%)", 65.0, 85.0, 75.0, 5.0, disabled=(user_role != "admin"))
    with c3:
        crit_thresh = st.slider("Critical Alarm Level (%)", 80.0, 95.0, 85.0, 5.0, disabled=(user_role != "admin"))

    if user_role == "admin":
        if st.button("Save Operational Thresholds", type="primary"):
            db = SessionLocal()
            try:
                for key, val in [("crowd_threshold_moderate", str(mod_thresh)), ("crowd_threshold_high", str(high_thresh)), ("crowd_threshold_critical", str(crit_thresh))]:
                    setting = db.query(ApplicationSetting).filter(ApplicationSetting.setting_key == key).first()
                    if setting:
                        setting.setting_value = val
                db.commit()
                st.success("Operational thresholds saved to system database.")
            finally:
                db.close()
    st.markdown("</div>", unsafe_allow_html=True)

    # 2. Station Infrastructure Directory
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Station Infrastructure & Design Capacity")

    db = SessionLocal()
    try:
        stations = db.query(Station).all()
        stn_data = [{
            "Station ID": s.station_id,
            "Name": s.name,
            "Zone": s.zone,
            "Design Capacity": f"{s.capacity:,} pax",
            "Platforms": s.platform_count,
            "Status": "ACTIVE" if s.is_active else "INACTIVE"
        } for s in stations]
        if stn_data:
            st.dataframe(pd.DataFrame(stn_data), use_container_width=True, hide_index=True)
    finally:
        db.close()
    st.markdown("</div>", unsafe_allow_html=True)

    # 3. User Governance & RBAC
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Role-Based Access Control (RBAC) Accounts")

    db = SessionLocal()
    try:
        users = db.query(User).all()
        user_table = [{
            "Username": u.username,
            "Full Name": u.full_name or "N/A",
            "Email": u.email,
            "Role Profile": u.role.upper(),
            "Account Status": "ACTIVE" if u.is_active else "DISABLED",
            "Registered": u.created_at.strftime("%Y-%m-%d %H:%M UTC") if u.created_at else "N/A"
        } for u in users]
        if user_table:
            st.dataframe(pd.DataFrame(user_table), use_container_width=True, hide_index=True)
    finally:
        db.close()
    st.markdown("</div>", unsafe_allow_html=True)

    # 4. Data Quality Audit
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Telemetry Data Quality Audit Report")
    dq_path = "artifacts/data_quality_report.json"
    if os.path.exists(dq_path):
        with open(dq_path, "r") as f:
            dq = json.load(f)
        st.json(dq)
    else:
        st.info("Data quality audit report not found.")
    st.markdown("</div>", unsafe_allow_html=True)
