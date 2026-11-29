"""
TransitPulse - Operations Copilot Workspace
Grounded analytical assistant backed by database telemetry, multi-horizon ML models,
TreeSHAP feature attributions, scenario simulations, and RBAC safety enforcement.
"""

import streamlit as st
from frontend.components.brand import render_page_header
from frontend.components.metrics import render_data_provenance_badge


SUGGESTED_PROMPTS = [
    "Which station is busiest now and which will become overcrowded in 30 minutes?",
    "Which station is the busiest right now?",
    "What is the 30-minute forecast for STN_001?",
    "Explain STN_001 +30m forecast with SHAP",
    "Simulate Heavy Rain impact on Tech Park",
    "Compare XGBoost vs Random Forest and conformal coverage",
    "Show active incidents and advisories for STN_001",
    "What is the evacuation time for Central Interchange?",
]


def render_operations_copilot_page(api_client, user_role: str = "operator"):
    """Renders the grounded Operations Copilot page."""
    st.markdown(
        render_page_header(
            title="Operations Copilot",
            subtitle="Deterministic analytical assistant strictly grounded in telemetry, XGBoost/Conformal forecasts, TreeSHAP, and simulation engines",
            category="OPERATIONS",
            status_pill=f"ROLE: {user_role.upper()}"
        ),
        unsafe_allow_html=True
    )

    st.markdown(f"""
        <div style="display: flex; justify-content: space-between; align-items: center; background: #0F1722; border: 1px solid #1E2C3D; border-radius: 6px; padding: 7px 14px; margin-bottom: 14px; font-size: 11px;">
            <div style="display: flex; align-items: center; gap: 8px;">
                {render_data_provenance_badge("ml")}
                <span style="color: #8DA5C0;">Zero hallucinated metrics · Multi-intent queries, contextual memory, and predictive ranking computed deterministically.</span>
            </div>
            <div style="color: #10B981; font-family: monospace;">RBAC GUARD: {user_role.upper()}</div>
        </div>
    """, unsafe_allow_html=True)

    if "copilot_history" not in st.session_state:
        st.session_state["copilot_history"] = []
    if "copilot_context" not in st.session_state:
        st.session_state["copilot_context"] = {}

    # Quick analytical query buttons
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    st.markdown("### Quick Operational Prompts")
    q_cols = st.columns(4)
    selected_prompt = None
    for idx, prompt_text in enumerate(SUGGESTED_PROMPTS[:4]):
        with q_cols[idx]:
            if st.button(prompt_text, key=f"cp_quick_{idx}", use_container_width=True):
                selected_prompt = prompt_text

    q_cols2 = st.columns(4)
    for idx, prompt_text in enumerate(SUGGESTED_PROMPTS[4:8]):
        with q_cols2[idx]:
            if st.button(prompt_text, key=f"cp_quick2_{idx}", use_container_width=True):
                selected_prompt = prompt_text
    st.markdown("</div>", unsafe_allow_html=True)

    # Free-text query form
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    with st.form("copilot_query_form", clear_on_submit=True):
        c_in, c_btn = st.columns([4, 1])
        with c_in:
            user_input = st.text_input(
                "Ask Operations Copilot:",
                placeholder="e.g., Which station is busiest now and which will become overcrowded in 30 minutes? or What about Tech Park?"
            )
        with c_btn:
            st.write("")
            submitted = st.form_submit_button("Run Query", type="primary", use_container_width=True)

    active_query = selected_prompt or (user_input.strip() if submitted and user_input else None)
    if active_query:
        query_fn = getattr(api_client, "query_copilot", None)
        curr_ctx = st.session_state.get("copilot_context", {})
        res = query_fn(active_query, context=curr_ctx, user_role=user_role) if query_fn else {
            "query": active_query,
            "intent": "UNAVAILABLE",
            "answer": "Copilot client method unavailable.",
            "data_provenance": {},
            "metrics": {},
            "suggested_followups": [],
        }
        st.session_state["copilot_history"].insert(0, res)

        # Update contextual memory
        m = res.get("metrics", {})
        prov = res.get("data_provenance", {})
        resolved_sid = m.get("station_id") or m.get("top_station_id") or prov.get("station_id")
        if resolved_sid:
            st.session_state["copilot_context"]["last_station_id"] = resolved_sid
        if "horizon_minutes" in prov:
            st.session_state["copilot_context"]["last_horizon"] = prov["horizon_minutes"]
        st.session_state["copilot_context"]["last_intent"] = res.get("intent")

    if not st.session_state["copilot_history"]:
        query_fn = getattr(api_client, "query_copilot", None)
        if query_fn:
            st.session_state["copilot_history"].append(query_fn("help", user_role=user_role))

    for idx, entry in enumerate(st.session_state["copilot_history"][:6]):
        st.markdown(
            f"<div style='background:#0F1722; border:1px solid #1E2C3D; border-left:3px solid #00A3FF; border-radius:6px; padding:12px 16px; margin-top:10px;'>"
            f"<div style='font-size:11px; color:#647B96; font-family:monospace;'>QUERY #{len(st.session_state['copilot_history']) - idx} · INTENT: {entry.get('intent', 'UNKNOWN')}</div>"
            f"<div style='color:#FFFFFF; font-weight:600; margin-top:3px;'>{entry.get('query', '')}</div>"
            f"</div>",
            unsafe_allow_html=True
        )
        st.markdown(entry.get("answer", ""))
        prov = entry.get("data_provenance", {})
        if prov:
            with st.expander("Verified Data Provenance & Tool Payload"):
                st.json({"provenance": prov, "metrics": entry.get("metrics", {})})
    st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    from frontend.streamlit_app import run_app
    run_app(target_page="Operations Copilot")

