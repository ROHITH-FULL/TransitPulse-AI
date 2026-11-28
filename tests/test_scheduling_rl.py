"""
TransitPulse - Automated Regression Test Suite for RL Intelligent Train Scheduling
Covers Gymnasium environment, observation spaces, operational constraints,
passenger conservation, PPO neural policy, baseline controllers, API endpoints,
and Copilot decision grounding.
"""

import os
import pytest
import numpy as np
from fastapi.testclient import TestClient

from backend.main import app
from backend.simulation.scheduling_env import (
    TransitSchedulingEnv,
    STATION_METADATA_REGISTRY,
    SCENARIO_CONFIGS,
    GYMNASIUM_AVAILABLE
)
from backend.simulation.scheduling_policies import (
    FixedSchedulePolicy,
    RuleBasedAdaptivePolicy,
    RandomPolicy,
    PPOSchedulingPolicy,
    get_policy
)
from backend.simulation.benchmark import evaluate_policy_on_scenario
from backend.services.copilot_engine import copilot_engine


def test_gymnasium_env_interface():
    """Verifies standard Gymnasium spaces, reset return shapes, and step return signatures."""
    env = TransitSchedulingEnv(station_id="STN_001", seed=42)
    assert env.action_space.contains(0)
    assert env.action_space.contains(5)
    assert not env.action_space.contains(6)

    obs, info = env.reset(seed=42)
    assert isinstance(obs, np.ndarray)
    assert obs.shape == (10,)
    assert obs.dtype == np.float32
    assert np.all(obs >= 0.0) and np.all(obs <= 1.0)
    assert "station_id" in info
    assert info["station_id"] == "STN_001"
    assert "conservation_ledger" in info


def test_deterministic_seeds():
    """Verifies that two independent environments with identical seeds generate identical trajectories."""
    env1 = TransitSchedulingEnv(station_id="STN_002", seed=99)
    env2 = TransitSchedulingEnv(station_id="STN_002", seed=99)

    obs1, _ = env1.reset(seed=99)
    obs2, _ = env2.reset(seed=99)
    np.testing.assert_allclose(obs1, obs2, atol=1e-5)

    for action in [0, 1, 3, 5, 0]:
        o1, r1, t1, tr1, i1 = env1.step(action)
        o2, r2, t2, tr2, i2 = env2.step(action)
        np.testing.assert_allclose(o1, o2, atol=1e-5)
        assert r1 == pytest.approx(r2, abs=1e-4)
        assert i1["platform_1_queue"] == i2["platform_1_queue"]


def test_operational_headway_bounds():
    """Enforces safety signalling minimum headway (20s) and maximum SLA headway (120s)."""
    env = TransitSchedulingEnv(station_id="STN_001", seed=42)
    env.reset(seed=42)
    env.headway_p1 = 20  # Set to minimum bound

    # Attempt to compress below min headway
    obs, reward, terminated, truncated, info = env.step(TransitSchedulingEnv.ACTION_COMPRESS_P1)
    assert env.headway_p1 == 20
    assert info["action_status"] == "REJECTED_CONSTRAINT"
    assert "minimum safety headway" in info["rejection_reason"]
    assert info["step_reward"] < 0

    # Test maximum bound
    env.headway_p2 = 120
    obs, reward, terminated, truncated, info = env.step(TransitSchedulingEnv.ACTION_EXTEND_P2)
    assert env.headway_p2 == 120
    assert info["action_status"] == "REJECTED_CONSTRAINT"
    assert "maximum SLA headway" in info["rejection_reason"]


def test_reserve_train_availability_and_cooldown():
    """Tests reserve train dispatch, fleet exhaustion, and turnaround cooldown enforcement."""
    env = TransitSchedulingEnv(station_id="STN_001", reserve_trains=1, seed=42)
    env.reset(seed=42)
    assert env.reserve_trains_available == 1

    # First dispatch -> Success
    obs, reward, terminated, truncated, info = env.step(TransitSchedulingEnv.ACTION_DISPATCH_RESERVE)
    assert info["action_status"] == "APPLIED"
    assert env.reserve_trains_available == 0
    assert env.reserve_cooldown == TransitSchedulingEnv.RESERVE_COOLDOWN_STEPS

    # Second dispatch -> Rejected due to exhausted fleet
    obs, reward, terminated, truncated, info = env.step(TransitSchedulingEnv.ACTION_DISPATCH_RESERVE)
    assert info["action_status"] == "REJECTED_EXHAUSTED"
    assert "No reserve trains available" in info["rejection_reason"]


def test_strict_passenger_conservation():
    """Asserts that the physical conservation delta is strictly zero across diverse actions and surges."""
    for scenario in ["normal", "morning_peak", "festival_surge", "rain_disruption"]:
        env = TransitSchedulingEnv(station_id="STN_001", scenario=scenario, max_steps=40, seed=77)
        obs, info = env.reset(seed=77)
        assert info["conservation_ledger"]["conservation_delta"] == 0

        for step in range(35):
            action = step % 6
            obs, reward, terminated, truncated, info = env.step(action)
            ledger = info["conservation_ledger"]
            delta = ledger["conservation_delta"]
            assert delta == 0, f"Conservation leak detected in scenario '{scenario}' at step {step}: delta={delta}"


def test_reward_weights_and_breakdown():
    """Verifies that multi-objective reward function provides transparent, documented breakdown."""
    env = TransitSchedulingEnv(station_id="STN_001", seed=42)
    env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(0)

    breakdown = info["reward_breakdown"]
    assert "r_wait" in breakdown
    assert "r_queue" in breakdown
    assert "r_crowd" in breakdown
    assert "r_throughput" in breakdown
    assert "r_dispatch_cost" in breakdown
    assert "total_reward" in breakdown
    assert breakdown["total_reward"] == pytest.approx(reward, abs=1e-4)


def test_all_scenarios_configured():
    """Verifies that all 9 operational scenarios initialize with valid parameters."""
    for sc_name, sc_cfg in SCENARIO_CONFIGS.items():
        assert "label" in sc_cfg
        assert "arrival_multiplier" in sc_cfg
        env = TransitSchedulingEnv(scenario=sc_name, seed=42)
        obs, info = env.reset(seed=42)
        assert info["scenario"] == sc_name
        assert obs.shape == (10,)


def test_baseline_policies():
    """Tests that Fixed, RuleBased, and Random policies output legal actions."""
    fixed = FixedSchedulePolicy()
    rule = RuleBasedAdaptivePolicy()
    rand = RandomPolicy(seed=42)

    obs = np.zeros(10, dtype=np.float32)
    info = {"station_capacity": 1800, "platform_1_queue": 800, "platform_2_queue": 200, "reserve_trains_available": 2, "reserve_cooldown": 0}

    assert fixed.predict(obs, info) == 0
    # Queue is critical on P1 -> rule-based should trigger action 5 (reserve) or 1 (compress P1)
    action_rule = rule.predict(obs, info)
    assert action_rule in [1, 5]
    action_rand = rand.predict(obs, info)
    assert 0 <= action_rand <= 5


def test_ppo_policy_inference():
    """Verifies PPO agent loading and deterministic prediction."""
    policy = PPOSchedulingPolicy()
    obs = np.random.uniform(0.1, 0.8, size=(10,)).astype(np.float32)
    action = policy.predict(obs)
    assert 0 <= action <= 5
    explanation = policy.explain_action(action, {"platform_1_queue": 150, "max_density_pax_m2": 0.5})
    assert len(explanation) > 10


def test_scenario_benchmarking_evaluation():
    """Executes small benchmarking evaluation and asserts valid aggregate outputs."""
    policy = FixedSchedulePolicy()
    agg = evaluate_policy_on_scenario(policy, scenario="normal", seeds=[101, 102], max_steps=20)
    assert "mean_waiting_time_sec" in agg
    assert "mean_throughput_boarded" in agg
    assert agg["max_conservation_delta"] == 0


def test_backend_scheduling_routes():
    """Verifies FastAPI REST scheduling endpoints."""
    from backend.routes.scheduling import get_scheduling_metadata, execute_scheduling_step, SchedulingStepRequest

    # Test metadata
    meta = get_scheduling_metadata()
    assert meta["status"] == "ready"
    assert "stations" in meta
    assert "scenarios" in meta
    assert "actions" in meta

    # Test step execution
    req = SchedulingStepRequest(station_id="STN_001", scenario="normal", policy="rule_based", seed=42)
    res = execute_scheduling_step(req=req, current_user=None)
    assert "action" in res
    assert "reward" in res
    assert "state" in res
    assert res["state"]["conservation_ledger"]["conservation_delta"] == 0


def test_copilot_train_scheduling_grounding():
    """Verifies that Operations Copilot correctly answers the 5 grounded scheduling inquiries."""
    queries = [
        ("What scheduling action is recommended for City Market?", "TRAIN_SCHEDULING"),
        ("Compare PPO and fixed scheduling performance.", "TRAIN_SCHEDULING"),
        ("Why was a reserve train dispatched?", "TRAIN_SCHEDULING"),
        ("Which station has the longest simulated passenger waiting time?", "TRAIN_SCHEDULING"),
        ("What happens if train frequency increases during peak demand?", "TRAIN_SCHEDULING")
    ]
    for q, expected_intent in queries:
        res = copilot_engine.execute_query(q)
        assert expected_intent in res["intent"], f"Query '{q}' failed intent detection. Got: {res['intent']}"
        assert len(res["answer"]) > 50
        assert "data_provenance" in res
