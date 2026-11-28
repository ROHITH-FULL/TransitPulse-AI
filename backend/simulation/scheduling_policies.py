"""
TransitPulse - Scheduling Policies Registry
Provides comparison baselines:
1. FixedSchedulePolicy: Rigid timetable adhering to base headway.
2. RuleBasedAdaptivePolicy: Operational heuristic adjusting headways based on platform thresholds.
3. RandomPolicy: Uniform diagnostic baseline.
4. PPOSchedulingPolicy: Neural policy trained via Proximal Policy Optimization.
"""

import os
from typing import Dict, Any, Optional
import numpy as np

# Safe import for stable_baselines3
try:
    from stable_baselines3 import PPO
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False


class BaseSchedulingPolicy:
    """Abstract interface for transit dispatch policies."""

    def __init__(self, name: str):
        self.name = name

    def predict(self, observation: np.ndarray, info: Optional[Dict[str, Any]] = None) -> int:
        raise NotImplementedError

    def explain_action(self, action: int, info: Dict[str, Any]) -> str:
        return f"Policy '{self.name}' selected action {action}."


class FixedSchedulePolicy(BaseSchedulingPolicy):
    """
    Fixed timetable scheduling baseline.
    Never alters headways or dispatches reserve trains regardless of passenger congestion.
    """

    def __init__(self):
        super().__init__("Fixed Timetable Baseline")

    def predict(self, observation: np.ndarray, info: Optional[Dict[str, Any]] = None) -> int:
        # Action 0: Maintain existing headway
        return 0

    def explain_action(self, action: int, info: Dict[str, Any]) -> str:
        return "Fixed Schedule Policy: Headway maintained according to fixed statutory timetable."


class RuleBasedAdaptivePolicy(BaseSchedulingPolicy):
    """
    Industry rule-based heuristic controller.
    Monitors platform threshold levels and triggers headway adjustments or reserve dispatches.
    """

    def __init__(self, high_queue_pct: float = 0.65, critical_queue_pct: float = 0.82):
        super().__init__("Rule-Based Adaptive Heuristic")
        self.high_queue_pct = high_queue_pct
        self.critical_queue_pct = critical_queue_pct

    def predict(self, observation: np.ndarray, info: Optional[Dict[str, Any]] = None) -> int:
        if info is None:
            # Fall back to reading normalized observation:
            # obs[0] = p1_q, obs[1] = p2_q, obs[3] = cd1, obs[4] = cd2, obs[10] = reserve
            p1_q = observation[0]
            p2_q = observation[1]
            reserve_avail = observation[10] > 0.1

            if max(p1_q, p2_q) > 0.80 and reserve_avail:
                return 5  # Dispatch reserve
            if p1_q > 0.55 and observation[5] > 0.20:
                return 1  # Compress P1
            if p2_q > 0.55 and observation[6] > 0.20:
                return 3  # Compress P2
            if p1_q < 0.15 and observation[5] < 0.60:
                return 2  # Extend P1
            if p2_q < 0.15 and observation[6] < 0.60:
                return 4  # Extend P2
            return 0

        # Rich info evaluation
        station_cap = float(info.get("station_capacity", 1800))
        platform_cap = station_cap * 0.35  # Approx safe platform threshold
        q1 = float(info.get("platform_1_queue", 0))
        q2 = float(info.get("platform_2_queue", 0))
        hw1 = float(info.get("headway_p1_sec", 45))
        hw2 = float(info.get("headway_p2_sec", 45))
        cd1 = float(info.get("train_p1_countdown", 30))
        cd2 = float(info.get("train_p2_countdown", 30))
        reserve_avail = int(info.get("reserve_trains_available", 0)) > 0
        cooldown = int(info.get("reserve_cooldown", 0)) == 0

        # Critical surge -> Dispatch reserve train
        if (q1 > platform_cap * self.critical_queue_pct or q2 > platform_cap * self.critical_queue_pct) and reserve_avail and cooldown:
            return 5  # ACTION_DISPATCH_RESERVE

        # Elevated queue on Platform 1 -> Compress P1 headway
        if q1 > platform_cap * self.high_queue_pct and hw1 > 20 and cd1 > 15:
            return 1  # ACTION_COMPRESS_P1

        # Elevated queue on Platform 2 -> Compress P2 headway
        if q2 > platform_cap * self.high_queue_pct and hw2 > 20 and cd2 > 15:
            return 3  # ACTION_COMPRESS_P2

        # Low queue on Platform 1 -> Extend P1 headway to conserve energy
        if q1 < platform_cap * 0.20 and hw1 < 60:
            return 2  # ACTION_EXTEND_P1

        # Low queue on Platform 2 -> Extend P2 headway
        if q2 < platform_cap * 0.20 and hw2 < 60:
            return 4  # ACTION_EXTEND_P2

        return 0  # ACTION_MAINTAIN

    def explain_action(self, action: int, info: Dict[str, Any]) -> str:
        q1 = info.get("platform_1_queue", 0)
        q2 = info.get("platform_2_queue", 0)
        if action == 5:
            return f"Rule-Based Policy: Platform queue critical (P1={q1}, P2={q2}) exceeding {int(self.critical_queue_pct*100)}% capacity; reserve train dispatched."
        elif action in (1, 3):
            target = "Platform 1" if action == 1 else "Platform 2"
            return f"Rule-Based Policy: Elevated queue on {target}; compressed headway by 10s to increase clearance frequency."
        elif action in (2, 4):
            target = "Platform 1" if action == 2 else "Platform 2"
            return f"Rule-Based Policy: Low crowd density on {target}; extended headway by 10s for energy conservation."
        return "Rule-Based Policy: Passenger loads within normal operational bounds; maintaining standard headway."


class RandomPolicy(BaseSchedulingPolicy):
    """Uniform random baseline for diagnostic sanity checking."""

    def __init__(self, seed: Optional[int] = 42):
        super().__init__("Random Diagnostic Baseline")
        self.rng = np.random.default_rng(seed)

    def predict(self, observation: np.ndarray, info: Optional[Dict[str, Any]] = None) -> int:
        return int(self.rng.integers(0, 6))

    def explain_action(self, action: int, info: Dict[str, Any]) -> str:
        return f"Random Diagnostic Policy: Uniform pseudo-random action {action} sampled."


class PPOSchedulingPolicy(BaseSchedulingPolicy):
    """
    Proximal Policy Optimization (PPO) Deep Reinforcement Learning Agent.
    Evaluates normalized observation vectors via trained neural actor network.
    """

    def __init__(self, model_path: Optional[str] = None):
        super().__init__("PPO Reinforcement Learning Policy")
        self.model = None
        self.model_path = model_path
        self._fallback_policy = RuleBasedAdaptivePolicy()

        default_model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "artifacts", "models", "ppo_scheduling", "ppo_scheduling_agent.zip"
        )
        target_path = model_path or default_model_path

        if SB3_AVAILABLE and os.path.exists(target_path):
            try:
                self.model = PPO.load(target_path, device="cpu")
                self.model_path = target_path
            except Exception as e:
                print(f"[WARN] Failed to load PPO model from {target_path}: {e}")
                self.model = None

    def is_loaded(self) -> bool:
        return self.model is not None

    def predict(self, observation: np.ndarray, info: Optional[Dict[str, Any]] = None) -> int:
        if self.model is not None:
            try:
                action, _states = self.model.predict(observation, deterministic=True)
                return int(action)
            except Exception:
                pass
        # Fallback to rule-based policy if model is not loaded
        return self._fallback_policy.predict(observation, info)

    def explain_action(self, action: int, info: Dict[str, Any]) -> str:
        status = "Trained Neural Policy" if self.model is not None else "Rule-Based Fallback (Model Not Loaded)"
        mean_wait = info.get("episode_summary", {}).get("mean_waiting_time_sec", info.get("mean_wait_sec_p1", 0))
        density = info.get("max_density_pax_m2", 0.0)

        action_names = {
            0: "Maintain Headway",
            1: "Compress Headway P1 (-10s)",
            2: "Extend Headway P1 (+10s)",
            3: "Compress Headway P2 (-10s)",
            4: "Extend Headway P2 (+10s)",
            5: "Dispatch Express Reserve Train",
        }
        action_name = action_names.get(action, f"Action {action}")

        return (
            f"PPO Policy ({status}): Selected '{action_name}'. "
            f"Optimizing multi-objective reward across waiting time ({mean_wait}s), "
            f"spatial density ({density} pax/m²), and fleet operational costs."
        )


def get_policy(policy_type: str = "ppo", model_path: Optional[str] = None) -> BaseSchedulingPolicy:
    """Factory helper to instantiate scheduling policies."""
    ptype = policy_type.lower().strip()
    if ptype in ("ppo", "rl", "ai"):
        return PPOSchedulingPolicy(model_path=model_path)
    elif ptype in ("rule", "rule_based", "adaptive", "heuristic"):
        return RuleBasedAdaptivePolicy()
    elif ptype in ("random",):
        return RandomPolicy()
    else:
        return FixedSchedulePolicy()
