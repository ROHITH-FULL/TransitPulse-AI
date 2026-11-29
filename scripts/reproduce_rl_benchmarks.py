import os
import sys
import json
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.simulation.benchmark import evaluate_policy_on_scenario
from backend.simulation.scheduling_policies import (
    FixedSchedulePolicy,
    RuleBasedAdaptivePolicy,
    RandomPolicy,
    PPOSchedulingPolicy
)

print("=" * 80)
print("TransitPulse AI — Reinforcement Learning Benchmark Reproduction Audit")
print("Evaluating 5 Policies across 20 Held-Out Evaluation Seeds (201-220)")
print("=" * 80)

evaluation_seeds = list(range(201, 221))

policies = {
    "Fixed Schedule": FixedSchedulePolicy(),
    "Rule-Based Adaptive": RuleBasedAdaptivePolicy(),
    "Random Baseline": RandomPolicy(seed=42),
    "PPO V1 (Original)": PPOSchedulingPolicy(version="v1"),
    "PPO V2 (MaskablePPO)": PPOSchedulingPolicy(version="v2"),
}

scenarios = ["normal", "festival_surge", "p2_surge", "morning_peak"]
benchmark_data = {}

for scn in scenarios:
    print(f"\n==================== Scenario: {scn.upper()} ====================")
    print(f"{'Policy Name':24s} | {'Mean Wait':>10s} | {'P95 Wait':>10s} | {'P1 Peak Q':>10s} | {'P2 Peak Q':>10s} | {'Invalid Acts':>12s} | {'Boarded':>10s}")
    print("-" * 92)
    benchmark_data[scn] = {}

    for name, pol in policies.items():
        t0 = time.time()
        res = evaluate_policy_on_scenario(
            policy=pol,
            scenario=scn,
            seeds=evaluation_seeds,
            station_id="STN_001",
            max_steps=120
        )
        elapsed = time.time() - t0
        benchmark_data[scn][name] = res

        print(
            f"{name:24s} | "
            f"{res['mean_waiting_time_sec']:9.1f}s | "
            f"{res['p95_waiting_time_sec']:9.1f}s | "
            f"{res['platform_1_queue_peak']:10d} | "
            f"{res['platform_2_queue_peak']:10d} | "
            f"{res['mean_invalid_actions']:12.2f} | "
            f"{res['mean_throughput_boarded']:10.1f}"
        )

out_file = os.path.join("verification", "final_audit", "ml_benchmarks", "rl_benchmark_audit.json")
with open(out_file, "w", encoding="utf-8") as f:
    json.dump(benchmark_data, f, indent=2)

print(f"\nSuccessfully saved RL benchmark audit to: {out_file}")
