"""
TransitPulse - Scheduling Policies Registry
Provides comparison baselines:
1. FixedSchedulePolicy: Rigid timetable adhering to base headway.
2. RuleBasedAdaptivePolicy: Operational heuristic balancing platforms and respecting bounds.
3. RandomPolicy: Uniform diagnostic baseline.
4. PPOSchedulingPolicy: Neural policy trained via Proximal Policy Optimization (supports V1 and V2).
"""

import os
from typing import Dict, Any, Optional, List
import numpy as np

# Lazy imports for stable_baselines3 and sb3_contrib to defer ~200MB PyTorch overhead on startup
PPO = None
MaskablePPO = None
_SB3_CHECKED = False
_MASKABLE_CHECKED = False


def _get_maskable_ppo():
    global MaskablePPO, _MASKABLE_CHECKED
    if not _MASKABLE_CHECKED:
        try:
            from sb3_contrib import MaskablePPO as _MPPO
            MaskablePPO = _MPPO
        except ImportError:
            MaskablePPO = None
        _MASKABLE_CHECKED = True
    return MaskablePPO


def _get_ppo():
    global PPO, _SB3_CHECKED
    if not _SB3_CHECKED:
        try:
            from stable_baselines3 import PPO as _PPO
            PPO = _PPO
        except ImportError:
            PPO = None
        _SB3_CHECKED = True
    return PPO


def is_sb3_available():
    return _get_ppo() is not None


def is_maskable_available():
    return _get_maskable_ppo() is not None


# Backwards compatibility flags
SB3_AVAILABLE = True
MASKABLE_AVAILABLE = True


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
        return 0

    def explain_action(self, action: int, info: Dict[str, Any]) -> str:
        return "Fixed Schedule Policy: Headway maintained according to fixed statutory timetable."


class RuleBasedAdaptivePolicy(BaseSchedulingPolicy):
    """
    Industry rule-based heuristic controller.
    Monitors platform threshold levels, enforces action validity, and balances asymmetrical surges.
    """

    def __init__(self, high_queue_pct: float = 0.60, critical_queue_pct: float = 0.80):
        super().__init__("Rule-Based Adaptive Heuristic")
        self.high_queue_pct = high_queue_pct
        self.critical_queue_pct = critical_queue_pct

    def predict(self, observation: np.ndarray, info: Optional[Dict[str, Any]] = None) -> int:
        # Default parameter reading
        station_cap = float(info.get("station_capacity", 1800)) if info else 1800.0
        platform_cap = station_cap * 0.35
        q1 = float(info.get("platform_1_queue", observation[0] * platform_cap * 2.0)) if info else float(observation[0] * 600.0)
        q2 = float(info.get("platform_2_queue", observation[1] * platform_cap * 2.0)) if info else float(observation[1] * 600.0)
        hw1 = float(info.get("headway_p1_sec", 45)) if info else 45.0
        hw2 = float(info.get("headway_p2_sec", 45)) if info else 45.0
        reserve_avail = int(info.get("reserve_trains_available", 1)) > 0 if info else (observation[9] > 0.1)
        cooldown = int(info.get("reserve_cooldown", 0)) == 0 if info else True

        # Check action mask if provided
        action_mask = info.get("action_mask", [True] * 6) if info else [True] * 6

        # Critical surge on either platform -> Dispatch reserve train if valid
        if (q1 > platform_cap * self.critical_queue_pct or q2 > platform_cap * self.critical_queue_pct) and reserve_avail and cooldown and action_mask[5]:
            return 5  # ACTION_DISPATCH_RESERVE

        # Platform 1 has heavy surge -> Prioritize Platform 1 compression
        if q1 > platform_cap * self.high_queue_pct and hw1 > 20 and action_mask[1]:
            return 1  # ACTION_COMPRESS_P1

        # Platform 2 has heavy surge -> Prioritize Platform 2 compression
        if q2 > platform_cap * self.high_queue_pct and hw2 > 20 and action_mask[3]:
            return 3  # ACTION_COMPRESS_P2

        # Low queue on Platform 1 -> Extend P1 headway to conserve fleet energy
        if q1 < platform_cap * 0.20 and hw1 < 60 and action_mask[2]:
            return 2  # ACTION_EXTEND_P1

        # Low queue on Platform 2 -> Extend P2 headway
        if q2 < platform_cap * 0.20 and hw2 < 60 and action_mask[4]:
            return 4  # ACTION_EXTEND_P2

        return 0  # ACTION_MAINTAIN

    def explain_action(self, action: int, info: Dict[str, Any]) -> str:
        q1 = info.get("platform_1_queue", 0)
        q2 = info.get("platform_2_queue", 0)
        if action == 5:
            return f"Rule-Based Policy: Platform congestion critical (P1={q1}, P2={q2}); dispatched reserve train."
        elif action == 1:
            return f"Rule-Based Policy: Elevated queue on Platform 1 ({q1} pax); compressed headway by 10s."
        elif action == 3:
            return f"Rule-Based Policy: Elevated queue on Platform 2 ({q2} pax); compressed headway by 10s."
        elif action in (2, 4):
            plat = "Platform 1" if action == 2 else "Platform 2"
            return f"Rule-Based Policy: Low demand on {plat}; extended headway for energy conservation."
        return "Rule-Based Policy: Operational queues within nominal safety envelope; maintaining schedule."


class RandomPolicy(BaseSchedulingPolicy):
    """Uniform random baseline for diagnostic sanity checking."""

    def __init__(self, seed: Optional[int] = 42):
        super().__init__("Random Diagnostic Baseline")
        self.rng = np.random.default_rng(seed)

    def predict(self, observation: np.ndarray, info: Optional[Dict[str, Any]] = None) -> int:
        return int(self.rng.integers(0, 6))

    def explain_action(self, action: int, info: Dict[str, Any]) -> str:
        return f"Random Diagnostic Policy: Uniform random action {action} sampled."


class PPOSchedulingPolicy(BaseSchedulingPolicy):
    """
    Proximal Policy Optimization (PPO) Deep Reinforcement Learning Agent.
    Supports PPO V1 and PPO V2 with action-feasibility checking.
    """

    def __init__(self, model_path: Optional[str] = None, version: str = "v2"):
        name_str = f"PPO {version.upper()} Reinforcement Learning Policy"
        super().__init__(name_str)
        self.version = version.lower()
        self.model = None
        self.model_path = None
        self.is_maskable = False
        self._fallback_policy = RuleBasedAdaptivePolicy()

        base_artifacts = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "artifacts", "models", "ppo_scheduling"
        )

        if model_path:
            target_path = model_path
        elif self.version == "v1":
            target_path = os.path.join(base_artifacts, "v1", "ppo_scheduling_agent_v1.zip")
            if not os.path.exists(target_path):
                target_path = os.path.join(base_artifacts, "ppo_scheduling_agent.zip")
        else:
            # Default V2 path
            target_path = os.path.join(base_artifacts, "ppo_scheduling_agent_v2.zip")
            if not os.path.exists(target_path):
                # Fall back to root agent if v2 not yet written
                target_path = os.path.join(base_artifacts, "ppo_scheduling_agent.zip")

        self.model_path = target_path if os.path.exists(target_path) else None
        self._load_attempted = False

    def _ensure_loaded(self):
        """Loads PyTorch/SB3 weights lazily on first prediction request to save startup RAM."""
        if self._load_attempted:
            return
        self._load_attempted = True

        if self.model_path and os.path.exists(self.model_path):
            try:
                m_ppo = _get_maskable_ppo()
                if m_ppo is not None:
                    try:
                        self.model = m_ppo.load(self.model_path, device="cpu")
                        self.is_maskable = True
                    except Exception:
                        self.model = None

                if self.model is None:
                    s_ppo = _get_ppo()
                    if s_ppo is not None:
                        try:
                            self.model = s_ppo.load(self.model_path, device="cpu")
                            self.is_maskable = False
                        except Exception:
                            self.model = None
            except Exception as e:
                print(f"[WARN] Failed to load {self.version.upper()} model from {self.model_path}: {e}")
                self.model = None

    def is_loaded(self) -> bool:
        self._ensure_loaded()
        return self.model is not None

    def predict(self, observation: np.ndarray, info: Optional[Dict[str, Any]] = None) -> int:
        self._ensure_loaded()
        action_mask = None
        if info and "action_mask" in info:
            action_mask = np.array(info["action_mask"], dtype=bool)

        if self.model is not None:
            try:
                if self.is_maskable and action_mask is not None:
                    action, _ = self.model.predict(observation, action_masks=action_mask, deterministic=True)
                    return int(action)
                else:
                    action, _ = self.model.predict(observation, deterministic=True)
                    action = int(action)

                    # Constrained action selection: if the predicted action is invalid, fallback safely
                    if action_mask is not None and not action_mask[action]:
                        # Fallback to rule-based policy to prevent repeating impossible action
                        return self._fallback_policy.predict(observation, info)
                    return action
            except Exception:
                pass
        return self._fallback_policy.predict(observation, info)

    def explain_action(self, action: int, info: Dict[str, Any]) -> str:
        status = f"Trained Neural Policy ({self.version.upper()})" if self.model is not None else "Rule-Based Fallback"
        wait = info.get("mean_wait_sec_overall", info.get("mean_wait_sec_p1", 0.0))
        density = info.get("max_density_pax_m2", 0.0)
        action_name = info.get("last_action_label", f"Action {action}")

        return (
            f"{self.name} ({status}): Selected '{action_name}'. "
            f"Optimizing multi-objective reward across true cohort wait time ({wait}s), "
            f"density ({density} pax/m²), and platform service balance."
        )


def get_policy(policy_type: str = "ppo", model_path: Optional[str] = None, version: str = "v2") -> BaseSchedulingPolicy:
    """Factory helper to instantiate scheduling policies."""
    ptype = policy_type.lower().strip()
    if ptype in ("ppo", "rl", "ai", "ppo_v2", "v2"):
        return PPOSchedulingPolicy(model_path=model_path, version="v2")
    elif ptype in ("ppo_v1", "v1"):
        return PPOSchedulingPolicy(model_path=model_path, version="v1")
    elif ptype in ("rule", "rule_based", "adaptive", "heuristic"):
        return RuleBasedAdaptivePolicy()
    elif ptype in ("random",):
        return RandomPolicy()
    else:
        return FixedSchedulePolicy()
