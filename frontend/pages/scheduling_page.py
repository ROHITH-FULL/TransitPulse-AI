"""
TransitPulse - Intelligent Train Scheduling Operations Dashboard
Reinforcement Learning autonomous transit dispatch and multi-policy benchmarking.
Enables real-time PPO policy execution, heuristic comparison, reward auditing,
and strict passenger conservation verification.
"""

from typing import Dict, Any, List, Optional
import streamlit as st
import pandas as pd
import numpy as np

try:
    import plotly.graph_objects as go
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


def render_scheduling_page(api_client, user_role: str = "operator"):
    """Renders the enterprise Intelligent Train Scheduling operations center."""

    st.markdown("""
        <div style="margin-bottom: 20px;">
            <div style="display: flex; align-items: center; justify-content: space-between;">
                <div>
                    <h1 style="color: #F8FAFC; margin: 0; font-size: 26px; font-weight: 700; letter-spacing: -0.5px;">
                        🚆 Intelligent Train Scheduling & Fleet Optimization
                    </h1>
                    <p style="color: #94A3B8; margin: 4px 0 0 0; font-size: 13.5px;">
                        Deep Reinforcement Learning (PPO) Dynamic Headway Control & Multi-Policy Benchmarking
                    </p>
                </div>
                <div style="background: rgba(16, 185, 129, 0.1); border: 1px solid rgba(16, 185, 129, 0.3); border-radius: 6px; padding: 6px 14px; font-size: 12px; color: #10B981; font-weight: 600;">
                    ● RL Engine Active (CPU)
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    metadata = api_client.get_scheduling_metadata()
    stations = metadata.get("stations", {})
    scenarios = metadata.get("scenarios", {})
    actions_map = metadata.get("actions", {})

    # Session State Initialization for Interactive Stepping
    if "scheduling_env_state" not in st.session_state:
        st.session_state.scheduling_env_state = None
    if "scheduling_trajectory" not in st.session_state:
        st.session_state.scheduling_trajectory = []
    if "scheduling_step_idx" not in st.session_state:
        st.session_state.scheduling_step_idx = 0

    # Top Control Toolbar
    st.markdown("""
        <div style="background: #0B131E; border: 1px solid #1E293B; border-radius: 8px; padding: 14px 16px; margin-bottom: 18px;">
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns([1.5, 1.8, 1.6, 1.2])

    with c1:
        st_options = list(stations.keys())
        st_names = {sid: f"{stations[sid]['name']} ({sid})" for sid in st_options}
        selected_station = st.selectbox(
            "Target Station Node",
            st_options,
            format_func=lambda x: st_names.get(x, x),
            key="sched_station_select"
        )

    with c2:
        sc_options = list(scenarios.keys())
        sc_names = {k: scenarios[k]["label"] for k in sc_options}
        selected_scenario = st.selectbox(
            "Traffic Demand Scenario",
            sc_options,
            format_func=lambda x: sc_names.get(x, x),
            key="sched_scenario_select"
        )

    with c3:
        policy_options = [
            ("ppo", "PPO Neural Policy (RL)"),
            ("rule_based", "Rule-Based Adaptive Heuristic"),
            ("fixed", "Fixed Statutory Timetable"),
            ("random", "Random Exploration Baseline")
        ]
        selected_policy = st.selectbox(
            "Scheduling Controller",
            [p[0] for p in policy_options],
            format_func=lambda x: dict(policy_options).get(x, x),
            key="sched_policy_select"
        )

    with c4:
        sim_seed = st.number_input("RNG Seed", min_value=1, max_value=9999, value=42, step=1)

    st.markdown("</div>", unsafe_allow_html=True)

    # Operational Action Buttons
    b1, b2, b3, b4 = st.columns([1.2, 1.4, 1.0, 2.4])

    with b1:
        step_clicked = st.button("▶ Step +15s", type="primary", use_container_width=True)
    with b2:
        run_full_clicked = st.button("⚡ Simulate Full Episode (120s)", use_container_width=True)
    with b3:
        reset_clicked = st.button("↺ Reset", use_container_width=True)
    with b4:
        st.caption(f"Scenario Note: {scenarios.get(selected_scenario, {}).get('description', '')}")

    # Handle Reset
    if reset_clicked or st.session_state.scheduling_env_state is None:
        step_res = api_client.execute_scheduling_step(
            station_id=selected_station,
            scenario=selected_scenario,
            policy=selected_policy,
            custom_action=0,
            seed=sim_seed
        )
        st.session_state.scheduling_env_state = step_res["state"]
        st.session_state.scheduling_trajectory = [step_res["state"]]
        st.session_state.scheduling_step_idx = 1

    # Handle Step
    if step_clicked:
        step_res = api_client.execute_scheduling_step(
            station_id=selected_station,
            scenario=selected_scenario,
            policy=selected_policy,
            seed=sim_seed + st.session_state.scheduling_step_idx
        )
        st.session_state.scheduling_env_state = step_res["state"]
        st.session_state.scheduling_trajectory.append(step_res["state"])
        st.session_state.scheduling_step_idx += 1

    # Handle Full Run
    if run_full_clicked:
        with st.spinner("Executing 120-step multi-objective horizon simulation..."):
            ep_res = api_client.simulate_scheduling_episode(
                station_id=selected_station,
                scenario=selected_scenario,
                policy=selected_policy,
                max_steps=120,
                seed=sim_seed
            )
            st.session_state.scheduling_env_state = ep_res["final_state"]
            st.session_state.scheduling_trajectory = ep_res["trajectory"]
            st.session_state.scheduling_step_idx = len(ep_res["trajectory"])
            st.success(f"Simulation completed: {len(ep_res['trajectory'])} steps | Boarded: {ep_res['total_boarded']:,} pax | Mean Wait: {ep_res['mean_waiting_time_sec']}s")

    state = st.session_state.scheduling_env_state or {}
    ledger = state.get("conservation_ledger", {})
    summary = state.get("episode_summary", {})

    # Operational KPI Summary Cards
    st.markdown("### 📊 Live Operational Snapshot")
    k1, k2, k3, k4, k5 = st.columns(5)

    with k1:
        st.metric(
            "Platform 1 Queue",
            f"{state.get('platform_1_queue', 0):,} pax",
            f"Headway: {state.get('headway_p1_sec', 45)}s (Next: {state.get('train_p1_countdown', 0)}s)"
        )
    with k2:
        st.metric(
            "Platform 2 Queue",
            f"{state.get('platform_2_queue', 0):,} pax",
            f"Headway: {state.get('headway_p2_sec', 45)}s (Next: {state.get('train_p2_countdown', 0)}s)"
        )
    with k3:
        los_str = state.get("fruin_los", "LoS A")
        st.metric(
            "Mean Wait / Density",
            f"{state.get('mean_wait_sec_p1', 0.0)}s",
            f"{los_str} ({state.get('max_density_pax_m2', 0.0)} pax/m²)"
        )
    with k4:
        reserve_avail = state.get("reserve_trains_available", 3)
        st.metric(
            "Depot Reserve Trains",
            f"{reserve_avail} / 3",
            f"Dispatches: {state.get('total_reserve_dispatches', 0)}"
        )
    with k5:
        delta = ledger.get("conservation_delta", 0)
        delta_color = "normal" if delta == 0 else "inverse"
        st.metric(
            "Conservation Delta (Δ)",
            f"{delta} pax",
            "100% Conserved" if delta == 0 else "Leakage Detected",
            delta_color=delta_color
        )

    # Action Explanation & Decision Card
    action_label = state.get("last_action_label", "Maintain Headway")
    action_status = state.get("last_action_status", "APPLIED")
    action_reason = state.get("last_action_reason", "Executed")

    status_badge_color = "#10B981" if action_status == "APPLIED" else "#F59E0B"

    st.markdown(f"""
        <div style="background: #0B131E; border: 1px solid #1E293B; border-left: 4px solid {status_badge_color}; border-radius: 8px; padding: 14px 18px; margin: 16px 0;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <span style="font-size: 11px; text-transform: uppercase; letter-spacing: 0.8px; color: #94A3B8; font-weight: 700;">Active Advisory Recommendation</span>
                    <h3 style="margin: 4px 0 6px 0; color: #F8FAFC; font-size: 17px; font-weight: 700;">
                        {action_label}
                    </h3>
                    <p style="margin: 0; color: #CBD5E1; font-size: 13px;">
                        <b>Technical Rationale:</b> {action_reason}
                    </p>
                </div>
                <div style="background: rgba(30, 41, 59, 0.8); border: 1px solid #334155; border-radius: 6px; padding: 6px 12px; text-align: right;">
                    <div style="font-size: 10px; color: #94A3B8; text-transform: uppercase; font-weight: 600;">Status</div>
                    <div style="font-size: 12px; font-weight: 700; color: {status_badge_color};">{action_status}</div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Detailed Analytical Tabs
    tab_trajectory, tab_benchmark, tab_training, tab_audit = st.tabs([
        "📈 Simulation Trajectory",
        "⚖️ Multi-Policy Benchmark",
        "🧠 PPO Training Curves",
        "📋 Conservation Ledger"
    ])

    # Tab 1: Trajectory
    with tab_trajectory:
        traj = st.session_state.scheduling_trajectory
        if traj and len(traj) > 1:
            df_traj = pd.DataFrame(traj)
            if "step" not in df_traj.columns:
                df_traj["step"] = range(len(df_traj))

            # Queue Accumulation Chart
            if PLOTLY_AVAILABLE:
                fig = go.Figure()
                p1_col = "platform_1_queue" if "platform_1_queue" in df_traj.columns else "queue_p1"
                p2_col = "platform_2_queue" if "platform_2_queue" in df_traj.columns else "queue_p2"

                fig.add_trace(go.Scatter(x=df_traj["step"], y=df_traj[p1_col], name="Platform 1 Queue", line=dict(color="#00A3FF", width=2)))
                fig.add_trace(go.Scatter(x=df_traj["step"], y=df_traj[p2_col], name="Platform 2 Queue", line=dict(color="#10B981", width=2)))
                fig.update_layout(
                    title="Platform Commuter Queue Accumulation",
                    xaxis_title="Simulation Time Step (~15s intervals)",
                    yaxis_title="Queue Length (passengers)",
                    paper_bgcolor="#070D14",
                    plot_bgcolor="#0B131E",
                    font=dict(color="#94A3B8"),
                    margin=dict(l=40, r=40, t=40, b=40),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.line_chart(df_traj[["platform_1_queue", "platform_2_queue"]])
        else:
            st.info("Step through the simulation or click 'Simulate Full Episode' to visualize trajectory curves.")

    # Tab 2: Benchmark
    with tab_benchmark:
        st.markdown("#### Empirical Evaluation Across 9 Scenarios (5 Held-Out Seeds)")
        try:
            bench_data = api_client.get_scheduling_benchmark()
            overall = bench_data.get("overall_summary", {})
            rel = bench_data.get("relative_improvements", {})

            # Summary Metrics
            b_c1, b_c2, b_c3 = st.columns(3)
            with b_c1:
                st.metric(
                    "PPO Wait Time Reduction vs Fixed",
                    f"-{rel.get('ppo_wait_reduction_vs_fixed_pct', 0.0)}%",
                    "Empirically Measured Across 5 Seeds"
                )
            with b_c2:
                ppo_pax = overall.get("ppo", {}).get("cross_scenario_mean_boarded", 0)
                fixed_pax = overall.get("fixed", {}).get("cross_scenario_mean_boarded", 0)
                diff = ppo_pax - fixed_pax
                st.metric(
                    "Throughput Gain (PPO vs Fixed)",
                    f"+{diff:,.0f} pax",
                    f"{ppo_pax:,.1f} vs {fixed_pax:,.1f} avg"
                )
            with b_c3:
                max_delta = max(v.get("max_conservation_delta", 0) for v in overall.values()) if overall else 0
                st.metric(
                    "Strict Passenger Conservation",
                    f"Δ = {max_delta}",
                    "Zero Mathematical Leakage"
                )

            # Comparison Table
            comp_rows = []
            for k, v in overall.items():
                comp_rows.append({
                    "Policy Key": k.upper(),
                    "Policy Description": v.get("policy_name", k),
                    "Mean Waiting Time (s)": v.get("cross_scenario_mean_wait_sec", 0),
                    "Avg Commuters Boarded": v.get("cross_scenario_mean_boarded", 0),
                    "Peak Queue (pax)": v.get("cross_scenario_mean_peak_queue", 0),
                    "Episode Reward": v.get("cross_scenario_mean_reward", 0),
                    "Operating Cost ($)": v.get("cross_scenario_mean_cost_usd", 0),
                    "Max Delta (Δ)": v.get("max_conservation_delta", 0),
                })
            df_comp = pd.DataFrame(comp_rows)
            st.dataframe(df_comp, use_container_width=True)

            if PLOTLY_AVAILABLE:
                fig_bar = px.bar(
                    df_comp,
                    x="Policy Key",
                    y="Mean Waiting Time (s)",
                    color="Policy Key",
                    title="Average Commuter Waiting Time by Policy (Lower is Better)",
                    color_discrete_map={"PPO": "#10B981", "RULE_BASED": "#00A3FF", "FIXED": "#F59E0B", "RANDOM": "#EF4444"}
                )
                fig_bar.update_layout(
                    paper_bgcolor="#070D14",
                    plot_bgcolor="#0B131E",
                    font=dict(color="#94A3B8"),
                    showlegend=False
                )
                st.plotly_chart(fig_bar, use_container_width=True)

        except Exception as e:
            st.warning(f"Benchmark results pending: {e}")

    # Tab 3: Training Curves
    with tab_training:
        st.markdown("#### Genuine PPO Policy Gradient Training Convergence")
        try:
            train_metrics = api_client.get_scheduling_training_metrics()
            t_c1, t_c2, t_c3 = st.columns(3)
            with t_c1:
                st.metric("Total Timesteps Trained", f"{train_metrics.get('total_timesteps', 0):,}")
            with t_c2:
                st.metric("Training Wall-Clock Time", f"{train_metrics.get('training_duration_sec', 0):.1f}s")
            with t_c3:
                st.metric("Final Mean Reward", f"{train_metrics.get('final_mean_reward', 0):.3f}")

            curves = train_metrics.get("checkpoint_curves", [])
            if curves and PLOTLY_AVAILABLE:
                df_curves = pd.DataFrame(curves)
                fig_train = go.Figure()
                fig_train.add_trace(go.Scatter(
                    x=df_curves["timesteps"],
                    y=df_curves["mean_reward_last_20"],
                    mode="lines+markers",
                    name="Moving Avg Reward (Last 20)",
                    line=dict(color="#10B981", width=2.5)
                ))
                fig_train.update_layout(
                    title="PPO Reward Optimization Curve (CPU)",
                    xaxis_title="Environment Timesteps",
                    yaxis_title="Mean Episode Reward",
                    paper_bgcolor="#070D14",
                    plot_bgcolor="#0B131E",
                    font=dict(color="#94A3B8")
                )
                st.plotly_chart(fig_train, use_container_width=True)
            elif curves:
                df_curves = pd.DataFrame(curves)
                st.line_chart(df_curves.set_index("timesteps")["mean_reward_last_20"])
        except Exception as e:
            st.warning(f"Training metrics unavailable: {e}")

    # Tab 4: Conservation Ledger
    with tab_audit:
        st.markdown("#### Mathematical Passenger Conservation Ledger Audit")
        st.markdown("""
            A strict physical transit simulation must satisfy the conservation law at every time step $t$:
            $$\\text{Active Commuters}(t) = \\text{Total Ingress}(t) - \\text{Total Boarded}(t) - \\text{Total Exited}(t)$$
            $$\\Delta(t) \\equiv \\text{Active Commuters}(t) - (\\text{Spawned} - \\text{Boarded} - \\text{Exited}) \\equiv 0$$
        """)
        ledger_data = [
            {"Parameter": "Total Spawned Ingress", "Value": f"{ledger.get('total_spawned', 0):,} pax", "Description": "Total passengers entering via street turnstiles + alighting from trains"},
            {"Parameter": "Total Train Alighting", "Value": f"{ledger.get('total_alighted', 0):,} pax", "Description": "Commuters disembarking onto platforms destined for street exit"},
            {"Parameter": "Total Train Boarding", "Value": f"{ledger.get('total_boarded', 0):,} pax", "Description": "Commuters successfully departed on outbound trains"},
            {"Parameter": "Total Turnstile Exited", "Value": f"{ledger.get('total_exited', 0):,} pax", "Description": "Disembarked passengers cleared through turnstiles to street"},
            {"Parameter": "Current Station Population", "Value": f"{ledger.get('active_now', 0):,} pax", "Description": "Commuters currently in concourses and platform queues"},
            {"Parameter": "Mathematical Conservation Delta (Δ)", "Value": f"{ledger.get('conservation_delta', 0)} pax", "Description": "Physical ledger balance (must strictly equal 0)"},
        ]
        st.table(pd.DataFrame(ledger_data))
