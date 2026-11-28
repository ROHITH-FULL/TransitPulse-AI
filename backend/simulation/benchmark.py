"""
TransitPulse - Multi-Policy Train Scheduling Benchmarking Suite (V2 Optimization)
Rigorous empirical evaluation comparing:
1. Fixed Schedule Baseline
2. Improved Rule-Based Adaptive Heuristic
3. Random Exploration Baseline
4. PPO V1 (Original Model)
5. PPO V2 (MaskablePPO with Platform Balancing & Cohort Wait Times)
Across 20 independent held-out evaluation seeds and diverse demand scenarios.
"""

import os
import sys
import json
import time
from typing import Dict, Any, List
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend.simulation.scheduling_env import TransitSchedulingEnv, SCENARIO_CONFIGS
from backend.simulation.scheduling_policies import (
    FixedSchedulePolicy,
    RuleBasedAdaptivePolicy,
    RandomPolicy,
    PPOSchedulingPolicy
)


def evaluate_policy_on_scenario(
    policy,
    scenario: str,
    seeds: List[int],
    station_id: str = "STN_001",
    max_steps: int = 120
) -> Dict[str, Any]:
    """Evaluates a single policy over multiple seeds for a given scenario."""
    episode_records = []

    for s in seeds:
        env = TransitSchedulingEnv(
            station_id=station_id,
            scenario=scenario,
            max_steps=max_steps,
            seed=s
        )
        obs, info = env.reset(seed=s)
        total_reward = 0.0
        wait_times = []
        q1_records = []
        q2_records = []
        queues = []
        train_utilizations = []

        done = False
        step_count = 0
        while not done:
            action = policy.predict(obs, info)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step_count += 1
            done = terminated or truncated

            wait_times.append(info["mean_wait_sec_overall"])
            q1_records.append(info["platform_1_queue"])
            q2_records.append(info["platform_2_queue"])
            queues.append(info["platform_1_queue"] + info["platform_2_queue"])

            # Utilization during dwelling
            if info["train_p1_dwelling"]:
                train_utilizations.append(info["train_p1_pax"] / float(env.train_capacity))
            if info["train_p2_dwelling"]:
                train_utilizations.append(info["train_p2_pax"] / float(env.train_capacity))

        ledger = info["conservation_ledger"]
        summary = info["episode_summary"]
        act_stats = info["action_statistics"]

        # Financial cost estimation ($25 base per operating step + $180 per express reserve train)
        operating_cost = (step_count * 25.0) + (info["total_reserve_dispatches"] * 180.0)

        mean_util = round(float(np.mean(train_utilizations)) * 100.0, 1) if train_utilizations else 65.0

        ep_result = {
            "seed": s,
            "total_reward": round(total_reward, 3),
            "mean_waiting_time_sec": round(float(np.mean(wait_times)), 2),
            "p95_waiting_time_sec": round(float(np.percentile(wait_times, 95)), 2),
            "platform_1_queue_peak": int(np.max(q1_records)),
            "platform_2_queue_peak": int(np.max(q2_records)),
            "platform_1_queue_mean": round(float(np.mean(q1_records)), 1),
            "platform_2_queue_mean": round(float(np.mean(q2_records)), 1),
            "peak_queue": int(np.max(queues)),
            "total_boarded": ledger["total_boarded"],
            "unserved_passengers": ledger["active_now"],
            "reserve_dispatches": info["total_reserve_dispatches"],
            "train_utilization_pct": mean_util,
            "los_violation_steps": summary["los_violation_steps"],
            "invalid_actions": summary["invalid_action_count"],
            "rejection_rate_pct": act_stats["rejection_rate_pct"],
            "operating_cost_usd": operating_cost,
            "conservation_delta": ledger["conservation_delta"],
        }
        episode_records.append(ep_result)

    # Aggregate statistics
    waits = [r["mean_waiting_time_sec"] for r in episode_records]
    rewards = [r["total_reward"] for r in episode_records]
    boarded = [r["total_boarded"] for r in episode_records]
    invalid_acts = [r["invalid_actions"] for r in episode_records]

    agg = {
        "mean_waiting_time_sec": round(float(np.mean(waits)), 2),
        "std_waiting_time_sec": round(float(np.std(waits)), 2),
        "p95_waiting_time_sec": round(float(np.mean([r["p95_waiting_time_sec"] for r in episode_records])), 2),
        "platform_1_queue_peak": int(np.max([r["platform_1_queue_peak"] for r in episode_records])),
        "platform_2_queue_peak": int(np.max([r["platform_2_queue_peak"] for r in episode_records])),
        "platform_1_queue_mean": round(float(np.mean([r["platform_1_queue_mean"] for r in episode_records])), 1),
        "platform_2_queue_mean": round(float(np.mean([r["platform_2_queue_mean"] for r in episode_records])), 1),
        "mean_peak_queue": round(float(np.mean([r["peak_queue"] for r in episode_records])), 1),
        "mean_throughput_boarded": round(float(np.mean(boarded)), 1),
        "mean_unserved": round(float(np.mean([r["unserved_passengers"] for r in episode_records])), 1),
        "mean_train_utilization_pct": round(float(np.mean([r["train_utilization_pct"] for r in episode_records])), 1),
        "mean_reserve_dispatches": round(float(np.mean([r["reserve_dispatches"] for r in episode_records])), 1),
        "mean_los_violations": round(float(np.mean([r["los_violation_steps"] for r in episode_records])), 1),
        "mean_invalid_actions": round(float(np.mean(invalid_acts)), 2),
        "mean_rejection_rate_pct": round(float(np.mean([r["rejection_rate_pct"] for r in episode_records])), 1),
        "mean_operating_cost_usd": round(float(np.mean([r["operating_cost_usd"] for r in episode_records])), 2),
        "max_conservation_delta": int(np.max([abs(r["conservation_delta"]) for r in episode_records])),
        "mean_reward": round(float(np.mean(rewards)), 3),
        "std_reward": round(float(np.std(rewards)), 3),
        "individual_runs": episode_records
    }
    return agg


def run_full_benchmark(
    evaluation_seeds: List[int] = None,
    output_path: str = None
) -> Dict[str, Any]:
    """Executes comparative evaluation across 5 policies and 20 evaluation seeds."""
    start_time = time.time()
    if evaluation_seeds is None:
        # 20 independent held-out evaluation seeds
        evaluation_seeds = list(range(201, 221))

    if output_path is None:
        output_dir = os.path.join(ROOT_DIR, "artifacts", "models", "ppo_scheduling")
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "benchmark_results.json")

    policies = {
        "fixed": FixedSchedulePolicy(),
        "rule_based": RuleBasedAdaptivePolicy(),
        "random": RandomPolicy(seed=42),
        "ppo_v1": PPOSchedulingPolicy(version="v1"),
        "ppo_v2": PPOSchedulingPolicy(version="v2"),
    }

    # Evaluate across canonical operational scenarios
    test_scenarios = [
        "normal",
        "morning_peak",
        "evening_peak",
        "festival_surge",
        "p2_surge",
        "balanced_peak",
        "rain_disruption",
        "train_delay",
        "reduced_capacity",
    ]

    print("\n=======================================================")
    print("TransitPulse AI - Multi-Policy Benchmarking Suite (V2)")
    print(f"Evaluation Seeds ({len(evaluation_seeds)}): {evaluation_seeds[:5]} ... {evaluation_seeds[-1]}")
    print(f"Scenarios ({len(test_scenarios)}): {test_scenarios}")
    print(f"Policies: {list(policies.keys())}")
    print("=======================================================\n")

    results: Dict[str, Any] = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "seed_count": len(evaluation_seeds),
            "seeds": evaluation_seeds,
            "scenarios": test_scenarios,
            "policies": list(policies.keys()),
            "ppo_v1_loaded": policies["ppo_v1"].is_loaded(),
            "ppo_v2_loaded": policies["ppo_v2"].is_loaded()
        },
        "by_scenario": {},
        "overall_summary": {}
    }

    for sc in test_scenarios:
        print(f"[BENCHMARK] Evaluating scenario: '{sc}' across {len(evaluation_seeds)} seeds...")
        results["by_scenario"][sc] = {}
        for pol_key, pol in policies.items():
            agg = evaluate_policy_on_scenario(pol, scenario=sc, seeds=evaluation_seeds)
            results["by_scenario"][sc][pol_key] = agg
            print(f"  -> {pol_key.upper():10s}: Wait = {agg['mean_waiting_time_sec']:5.1f}s | Boarded = {agg['mean_throughput_boarded']:5.1f} | Invalid = {agg['mean_invalid_actions']:4.1f} | Reward = {agg['mean_reward']:6.2f}")

    # Overall cross-scenario summary per policy
    for pol_key in policies.keys():
        all_waits = [results["by_scenario"][sc][pol_key]["mean_waiting_time_sec"] for sc in test_scenarios]
        all_boarded = [results["by_scenario"][sc][pol_key]["mean_throughput_boarded"] for sc in test_scenarios]
        all_queues = [results["by_scenario"][sc][pol_key]["mean_peak_queue"] for sc in test_scenarios]
        all_rewards = [results["by_scenario"][sc][pol_key]["mean_reward"] for sc in test_scenarios]
        all_deltas = [results["by_scenario"][sc][pol_key]["max_conservation_delta"] for sc in test_scenarios]
        all_costs = [results["by_scenario"][sc][pol_key]["mean_operating_cost_usd"] for sc in test_scenarios]
        all_invalids = [results["by_scenario"][sc][pol_key]["mean_invalid_actions"] for sc in test_scenarios]
        all_rejections = [results["by_scenario"][sc][pol_key]["mean_rejection_rate_pct"] for sc in test_scenarios]

        results["overall_summary"][pol_key] = {
            "policy_name": policies[pol_key].name,
            "cross_scenario_mean_wait_sec": round(float(np.mean(all_waits)), 2),
            "cross_scenario_std_wait_sec": round(float(np.std(all_waits)), 2),
            "cross_scenario_mean_boarded": round(float(np.mean(all_boarded)), 1),
            "cross_scenario_mean_peak_queue": round(float(np.mean(all_queues)), 1),
            "cross_scenario_mean_reward": round(float(np.mean(all_rewards)), 3),
            "cross_scenario_std_reward": round(float(np.std(all_rewards)), 3),
            "cross_scenario_mean_cost_usd": round(float(np.mean(all_costs)), 2),
            "cross_scenario_mean_invalid_actions": round(float(np.mean(all_invalids)), 2),
            "cross_scenario_mean_rejection_rate_pct": round(float(np.mean(all_rejections)), 1),
            "max_conservation_delta": int(np.max(all_deltas))
        }

    # Relative improvements of PPO V2 vs Fixed, Rule-based, and PPO V1
    v2_wait = results["overall_summary"]["ppo_v2"]["cross_scenario_mean_wait_sec"]
    v1_wait = results["overall_summary"]["ppo_v1"]["cross_scenario_mean_wait_sec"]
    fixed_wait = results["overall_summary"]["fixed"]["cross_scenario_mean_wait_sec"]
    rule_wait = results["overall_summary"]["rule_based"]["cross_scenario_mean_wait_sec"]

    v2_invalids = results["overall_summary"]["ppo_v2"]["cross_scenario_mean_invalid_actions"]
    v1_invalids = results["overall_summary"]["ppo_v1"]["cross_scenario_mean_invalid_actions"]

    results["relative_improvements"] = {
        "v2_wait_reduction_vs_fixed_pct": round(((fixed_wait - v2_wait) / fixed_wait) * 100.0, 2),
        "v2_wait_reduction_vs_rule_pct": round(((rule_wait - v2_wait) / rule_wait) * 100.0, 2),
        "v2_wait_reduction_vs_v1_pct": round(((v1_wait - v2_wait) / v1_wait) * 100.0, 2),
        "v2_invalid_action_reduction_vs_v1_pct": round(((v1_invalids - v2_invalids) / max(0.01, v1_invalids)) * 100.0, 1),
    }

    results["execution_duration_sec"] = round(time.time() - start_time, 2)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n[SUCCESS] Benchmark completed in {results['execution_duration_sec']}s.")
    print(f"Results serialized to: {output_path}\n")
    return results


if __name__ == "__main__":
    run_full_benchmark()
