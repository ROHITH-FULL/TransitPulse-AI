"""
TransitPulse AI - Intelligent Train Scheduling API Routes
Exposes RL-driven train scheduling, multi-policy benchmark results,
reproducible training curves, and operational advisory endpoints.
"""

import os
import json
from typing import Dict, Any, List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from backend.lazy import LazyProxy
from backend.simulation.scheduling_env import (
    STATION_METADATA_REGISTRY,
    SCENARIO_CONFIGS
)
from backend.security.security import get_current_user_optional, require_role
from backend.models.models import User

# Deferred proxy to prevent eager simulation/RL loading during startup
TransitSchedulingEnv = LazyProxy(
    lambda: __import__("backend.simulation.scheduling_env", fromlist=["TransitSchedulingEnv"]).TransitSchedulingEnv
)
get_policy = LazyProxy(
    lambda: __import__("backend.simulation.scheduling_policies", fromlist=["get_policy"]).get_policy
)

router = APIRouter(prefix="/scheduling", tags=["Reinforcement Learning Scheduling"])

# Artifacts paths
ARTIFACTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "artifacts", "models", "ppo_scheduling"
)


class SchedulingStepRequest(BaseModel):
    station_id: str = Field("STN_001", description="Target station ID")
    scenario: str = Field("normal", description="Traffic/surge scenario")
    policy: str = Field("ppo", description="Scheduling policy: 'ppo', 'rule_based', 'fixed', or 'random'")
    custom_action: Optional[int] = Field(None, ge=0, le=5, description="Optional manual override action (0-5)")
    seed: Optional[int] = Field(42, description="Simulation seed for reproducibility")


class EpisodeSimulationRequest(BaseModel):
    station_id: str = Field("STN_001", description="Target station ID")
    scenario: str = Field("normal", description="Traffic/surge scenario")
    policy: str = Field("ppo", description="Scheduling policy")
    max_steps: int = Field(120, ge=10, le=300, description="Episode horizon steps (~15s per step)")
    seed: int = Field(42, description="Random seed")


@router.get("/metadata", response_model=Dict[str, Any])
def get_scheduling_metadata():
    """Returns static operational metadata, scenario profiles, action spaces, and model checkpoint info."""
    model_path = os.path.join(ARTIFACTS_DIR, "ppo_scheduling_agent.zip")
    config_path = os.path.join(ARTIFACTS_DIR, "training_config.json")

    training_config = {}
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                training_config = json.load(f)
        except Exception:
            pass

    return {
        "status": "ready",
        "stations": STATION_METADATA_REGISTRY,
        "scenarios": SCENARIO_CONFIGS,
        "actions": TransitSchedulingEnv.ACTION_LABELS,
        "reward_weights": TransitSchedulingEnv.REWARD_WEIGHTS,
        "bounds": {
            "min_headway_sec": TransitSchedulingEnv.MIN_HEADWAY_SEC,
            "max_headway_sec": TransitSchedulingEnv.MAX_HEADWAY_SEC,
            "default_reserve_trains": TransitSchedulingEnv.DEFAULT_MAX_RESERVE_TRAINS,
            "reserve_cooldown_steps": TransitSchedulingEnv.RESERVE_COOLDOWN_STEPS
        },
        "model_status": {
            "trained_model_exists": os.path.exists(model_path),
            "model_path": model_path if os.path.exists(model_path) else None,
            "hyperparameters": training_config
        }
    }


@router.post("/step", response_model=Dict[str, Any])
def execute_scheduling_step(
    req: SchedulingStepRequest,
    current_user: Optional[User] = Depends(get_current_user_optional)
):
    """
    Executes a single operational time step in the scheduling environment.
    Applies either the designated policy recommendation or an authorized manual action.
    """
    if req.station_id not in STATION_METADATA_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Invalid station_id: {req.station_id}")
    if req.scenario not in SCENARIO_CONFIGS:
        raise HTTPException(status_code=400, detail=f"Invalid scenario: {req.scenario}")

    env = TransitSchedulingEnv(
        station_id=req.station_id,
        scenario=req.scenario,
        seed=req.seed
    )
    obs, info = env.reset(seed=req.seed)

    if req.custom_action is not None:
        action = req.custom_action
    else:
        policy = get_policy(req.policy)
        action = policy.predict(obs, info)

    obs, reward, terminated, truncated, info = env.step(action)
    policy_instance = get_policy(req.policy)
    explanation = policy_instance.explain_action(action, info)

    return {
        "action": action,
        "action_label": TransitSchedulingEnv.ACTION_LABELS.get(action, "Unknown"),
        "explanation": explanation,
        "reward": round(reward, 4),
        "terminated": terminated,
        "truncated": truncated,
        "state": info,
        "operator": current_user.username if current_user else "anonymous_operator"
    }


@router.post("/simulate-episode", response_model=Dict[str, Any])
def simulate_full_episode(
    req: EpisodeSimulationRequest,
    current_user: Optional[User] = Depends(get_current_user_optional)
):
    """
    Simulates a full horizon episode under the selected policy and demand scenario.
    Returns complete trajectory diagnostics and conservation audit ledger.
    """
    if req.station_id not in STATION_METADATA_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Invalid station_id: {req.station_id}")
    if req.scenario not in SCENARIO_CONFIGS:
        raise HTTPException(status_code=400, detail=f"Invalid scenario: {req.scenario}")

    env = TransitSchedulingEnv(
        station_id=req.station_id,
        scenario=req.scenario,
        max_steps=req.max_steps,
        seed=req.seed
    )
    obs, info = env.reset(seed=req.seed)
    policy = get_policy(req.policy)

    trajectory = []
    total_reward = 0.0
    wait_times = []
    queues = []

    done = False
    while not done:
        action = policy.predict(obs, info)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated

        wait_times.append((info["mean_wait_sec_p1"] + info["mean_wait_sec_p2"]) / 2.0)
        queues.append(info["platform_1_queue"] + info["platform_2_queue"])

        trajectory.append({
            "step": info["step"],
            "action": action,
            "action_label": info["last_action_label"],
            "action_status": info["last_action_status"],
            "queue_p1": info["platform_1_queue"],
            "queue_p2": info["platform_2_queue"],
            "concourse": info["concourse_passengers"],
            "headway_p1": info["headway_p1_sec"],
            "headway_p2": info["headway_p2_sec"],
            "mean_wait_sec": round((info["mean_wait_sec_p1"] + info["mean_wait_sec_p2"]) / 2.0, 1),
            "density": info["max_density_pax_m2"],
            "fruin_los": info["fruin_los"],
            "step_reward": round(reward, 3),
        })

    ledger = info["conservation_ledger"]
    summary = info["episode_summary"]

    return {
        "station_id": req.station_id,
        "scenario": req.scenario,
        "policy": req.policy,
        "total_steps": len(trajectory),
        "total_reward": round(total_reward, 3),
        "mean_waiting_time_sec": round(float(sum(wait_times) / max(1, len(wait_times))), 1),
        "peak_queue": int(max(queues) if queues else 0),
        "total_boarded": ledger["total_boarded"],
        "unserved_passengers": ledger["active_now"],
        "reserve_dispatches": info["total_reserve_dispatches"],
        "los_violations": summary["los_violation_steps"],
        "invalid_actions": summary["invalid_action_count"],
        "conservation_delta": ledger["conservation_delta"],
        "trajectory": trajectory,
        "final_state": info
    }


@router.get("/benchmark", response_model=Dict[str, Any])
def get_benchmark_results():
    """Returns empirical multi-policy benchmark results from held-out evaluation seeds."""
    bench_path = os.path.join(ARTIFACTS_DIR, "benchmark_results.json")
    if not os.path.exists(bench_path):
        raise HTTPException(
            status_code=404,
            detail="Benchmark results not found. Run benchmark.py to generate."
        )

    try:
        with open(bench_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read benchmark results: {str(e)}")


@router.get("/training-metrics", response_model=Dict[str, Any])
def get_training_metrics():
    """Returns genuine PPO training curves and hyperparameter metadata."""
    metrics_path = os.path.join(ARTIFACTS_DIR, "training_metrics.json")
    if not os.path.exists(metrics_path):
        raise HTTPException(
            status_code=404,
            detail="Training metrics not found. Model has not been trained yet."
        )

    try:
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read training metrics: {str(e)}")
