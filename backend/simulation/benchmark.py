"""
TransitPulse - Multi-Policy Train Scheduling Benchmarking Suite
Evaluates and compares:
1. Fixed Schedule Baseline
2. Rule-Based Adaptive Heuristic
3. Random Exploration Baseline
4. PPO Deep Reinforcement Learning Policy
Across multiple evaluation seeds and demand scenarios.
Generates genuine empirical performance tables and conservation audits.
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
        queues = []

        done = False
        step_count = 0
        while not done:
            action = policy.predict(obs, info)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step_count += 1
            done = terminated or truncated

            wait_times.append((info["mean_wait_sec_p1"] + info["mean_wait_sec_p2"]) / 2.0)
            queues.append(info["platform_1_queue"] + info["platform_2_queue"])

        ledger = info["conservation_ledger"]
        summary = info["episode_summary"]

        # Financial cost estimation ($25 base per operating step + $180 per express reserve train)
        operating_cost = (step_count * 25.0) + (info["total_reserve_dispatches"] * 180.0)

        ep_result = {
            "seed": s,
            "total_reward": round(total_reward, 3),
            "mean_waiting_time_sec": round(float(np.mean(wait_times)), 2),
            "p95_waiting_time_sec": round(float(np.percentile(wait_times, 95)), 2),
            "peak_queue": int(np.max(queues)),
            "total_boarded": ledger["total_boarded"],
            "unserved_passengers": ledger["active_now"],
            "reserve_dispatches": info["total_reserve_dispatches"],
            "los_violation_steps": summary["los_violation_steps"],
            "invalid_actions": summary["invalid_action_count"],
            "operating_cost_usd": operating_cost,
            "conservation_delta": ledger["conservation_delta"],
        }
        episode_records.append(ep_result)

    # Aggregate statistics
    agg = {
        "mean_waiting_time_sec": round(float(np.mean([r["mean_waiting_time_sec"] for r in episode_records])), 2),
        "std_waiting_time_sec": round(float(np.std([r["mean_waiting_time_sec"] for r in episode_records])), 2),
        "p95_waiting_time_sec": round(float(np.mean([r["p95_waiting_time_sec"] for r in episode_records])), 2),
        "mean_peak_queue": round(float(np.mean([r["peak_queue"] for r in episode_records])), 1),
        "mean_throughput_boarded": round(float(np.mean([r["total_boarded"] for r in episode_records])), 1),
        "mean_unserved": round(float(np.mean([r["unserved_passengers"] for r in episode_records])), 1),
        "mean_reserve_dispatches": round(float(np.mean([r["reserve_dispatches"] for r in episode_records])), 1),
        "mean_los_violations": round(float(np.mean([r["los_violation_steps"] for r in episode_records])), 1),
        "mean_invalid_actions": round(float(np.mean([r["invalid_actions"] for r in episode_records])), 1),
        "mean_operating_cost_usd": round(float(np.mean([r["operating_cost_usd"] for r in episode_records])), 2),
        "max_conservation_delta": int(np.max([abs(r["conservation_delta"]) for r in episode_records])),
        "mean_reward": round(float(np.mean([r["total_reward"] for r in episode_records])), 3),
        "individual_runs": episode_records
    }
    return agg


def run_full_benchmark(
    evaluation_seeds: List[int] = None,
    output_path: str = None
) -> Dict[str, Any]:
    """Executes comparative evaluation across policies and scenarios."""
    start_time = time.time()
    if evaluation_seeds is None:
        evaluation_seeds = [101, 102, 103, 104, 105]

    if output_path is None:
        output_dir = os.path.join(ROOT_DIR, "artifacts", "models", "ppo_scheduling")
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "benchmark_results.json")

    policies = {
        "fixed": FixedSchedulePolicy(),
        "rule_based": RuleBasedAdaptivePolicy(),
        "random": RandomPolicy(seed=42),
        "ppo": PPOSchedulingPolicy()
    }

    scenarios = list(SCENARIO_CONFIGS.keys())

    print("\n=======================================================")
    print("TransitPulse AI - Multi-Policy Benchmarking Suite")
    print(f"Evaluation Seeds: {evaluation_seeds}")
    print(f"Scenarios ({len(scenarios)}): {scenarios}")
    print("=======================================================\n")

    results: Dict[str, Any] = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "seeds": evaluation_seeds,
            "scenarios": scenarios,
            "ppo_model_loaded": policies["ppo"].is_loaded()
        },
        "by_scenario": {},
        "overall_summary": {}
    }

    for sc in scenarios:
        print(f"[BENCHMARK] Evaluating scenario: '{sc}'...")
        results["by_scenario"][sc] = {}
        for pol_key, pol in policies.items():
            agg = evaluate_policy_on_scenario(pol, scenario=sc, seeds=evaluation_seeds)
            results["by_scenario"][sc][pol_key] = agg
            print(f"  -> {pol_key.upper():12s}: Wait = {agg['mean_waiting_time_sec']}s | Boarded = {agg['mean_throughput_boarded']} | Reward = {agg['mean_reward']}")

    # Overall cross-scenario summary per policy
    for pol_key in policies.keys():
        all_waits = [results["by_scenario"][sc][pol_key]["mean_waiting_time_sec"] for sc in scenarios]
        all_boarded = [results["by_scenario"][sc][pol_key]["mean_throughput_boarded"] for sc in scenarios]
        all_queues = [results["by_scenario"][sc][pol_key]["mean_peak_queue"] for sc in scenarios]
        all_rewards = [results["by_scenario"][sc][pol_key]["mean_reward"] for sc in scenarios]
        all_deltas = [results["by_scenario"][sc][pol_key]["max_conservation_delta"] for sc in scenarios]
        all_costs = [results["by_scenario"][sc][pol_key]["mean_operating_cost_usd"] for sc in scenarios]

        results["overall_summary"][pol_key] = {
            "policy_name": policies[pol_key].name,
            "cross_scenario_mean_wait_sec": round(float(np.mean(all_waits)), 2),
            "cross_scenario_mean_boarded": round(float(np.mean(all_boarded)), 1),
            "cross_scenario_mean_peak_queue": round(float(np.mean(all_queues)), 1),
            "cross_scenario_mean_reward": round(float(np.mean(all_rewards)), 3),
            "cross_scenario_mean_cost_usd": round(float(np.mean(all_costs)), 2),
            "max_conservation_delta": int(np.max(all_deltas))
        }

    # Relative improvement of PPO vs Fixed and Rule-based
    ppo_wait = results["overall_summary"]["ppo"]["cross_scenario_mean_wait_sec"]
    fixed_wait = results["overall_summary"]["fixed"]["cross_scenario_mean_wait_sec"]
    rule_wait = results["overall_summary"]["rule_based"]["cross_scenario_mean_wait_sec"]

    wait_reduction_vs_fixed_pct = round(((fixed_wait - ppo_wait) / fixed_wait) * 100.0, 2)
    wait_reduction_vs_rule_pct = round(((rule_wait - ppo_wait) / rule_wait) * 100.0, 2)

    results["relative_improvements"] = {
        "ppo_wait_reduction_vs_fixed_pct": wait_reduction_vs_fixed_pct,
        "ppo_wait_reduction_vs_rule_pct": wait_reduction_vs_rule_pct,
    }

    results["execution_duration_sec"] = round(time.time() - start_time, 2)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n[SUCCESS] Benchmark completed in {results['execution_duration_sec']}s.")
    print(f"Results serialized to: {output_path}\n")
    return results


if __name__ == "__main__":
    run_full_benchmark()
