"""
TransitPulse - Reinforcement Learning Train Scheduling Simulation Environment
Gymnasium-compatible simulation interface for autonomous transit dispatch optimization.
Decoupled from 3D/2D visual rendering engines to support headless high-throughput training.
Enforces strict passenger conservation, operational constraints, and multi-objective rewards.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np

# Gymnasium Integration with Graceful Duck-Typing Fallback
try:
    import gymnasium as gym
    from gymnasium import spaces
    GYMNASIUM_AVAILABLE = True
    ENV_BASE_CLASS = gym.Env
except ImportError:
    GYMNASIUM_AVAILABLE = False
    ENV_BASE_CLASS = object

    class Space:
        pass

    class Discrete(Space):
        def __init__(self, n: int):
            self.n = int(n)

        def sample(self, rng=None) -> int:
            if rng is not None:
                return int(rng.integers(0, self.n))
            return int(np.random.randint(0, self.n))

        def contains(self, x: Any) -> bool:
            return isinstance(x, (int, np.integer)) and 0 <= x < self.n

    class Box(Space):
        def __init__(self, low: float, high: float, shape: Tuple[int, ...], dtype=np.float32):
            self.low = float(low)
            self.high = float(high)
            self.shape = shape
            self.dtype = dtype

        def sample(self, rng=None) -> np.ndarray:
            if rng is not None:
                return rng.uniform(self.low, self.high, size=self.shape).astype(self.dtype)
            return np.random.uniform(self.low, self.high, size=self.shape).astype(self.dtype)

        def contains(self, x: Any) -> bool:
            if not isinstance(x, np.ndarray) or x.shape != self.shape:
                return False
            return bool(np.all(x >= self.low) and np.all(x <= self.high))


# Canonical Station Capacities from authoritative metadata
STATION_METADATA_REGISTRY = {
    "STN_001": {"name": "Central Interchange", "capacity": 1800, "base_headway": 45, "platforms": 2},
    "STN_002": {"name": "Tech Park", "capacity": 1200, "base_headway": 40, "platforms": 2},
    "STN_003": {"name": "City Market", "capacity": 950, "base_headway": 50, "platforms": 2},
    "STN_004": {"name": "University Road", "capacity": 850, "base_headway": 55, "platforms": 2},
    "STN_005": {"name": "Airport Terminal", "capacity": 1500, "base_headway": 60, "platforms": 2},
    "STN_006": {"name": "Riverfront", "capacity": 700, "base_headway": 60, "platforms": 2},
}

# Operating Scenarios and Demand Multipliers
SCENARIO_CONFIGS = {
    "normal": {
        "label": "Normal Weekday Baseline",
        "arrival_multiplier": 1.0,
        "p1_ratio": 0.52,
        "capacity_multiplier": 1.0,
        "description": "Standard steady-state diurnal commute pattern."
    },
    "morning_peak": {
        "label": "Morning Inbound Peak",
        "arrival_multiplier": 2.2,
        "p1_ratio": 0.65,
        "capacity_multiplier": 1.0,
        "description": "Heavy inbound passenger surge directed toward commercial center (P1 bias)."
    },
    "evening_peak": {
        "label": "Evening Outbound Peak",
        "arrival_multiplier": 2.0,
        "p1_ratio": 0.35,
        "capacity_multiplier": 1.0,
        "description": "Heavy outward commute with high Platform 2 loading."
    },
    "weekend": {
        "label": "Weekend Leisure",
        "arrival_multiplier": 0.65,
        "p1_ratio": 0.50,
        "capacity_multiplier": 1.0,
        "description": "Moderate leisure traffic with evenly distributed dwell times."
    },
    "festival_surge": {
        "label": "Festival Crowd Surge",
        "arrival_multiplier": 3.2,
        "p1_ratio": 0.70,
        "capacity_multiplier": 1.0,
        "description": "Extreme influx exceeding normal station throughput; tests queue dissipation."
    },
    "rain_disruption": {
        "label": "Heavy Rain Weather Disruption",
        "arrival_multiplier": 1.5,
        "p1_ratio": 0.55,
        "capacity_multiplier": 0.85,
        "description": "Elevated platform waiting due to street-level transport failure and reduced speeds."
    },
    "train_delay": {
        "label": "Upstream Train Delay",
        "arrival_multiplier": 1.2,
        "p1_ratio": 0.50,
        "capacity_multiplier": 1.0,
        "delay_platform": 2,
        "description": "Platform 2 experienced an upstream signaling fault, delaying train arrival."
    },
    "reduced_capacity": {
        "label": "Reduced Rolling Stock Capacity",
        "arrival_multiplier": 1.3,
        "p1_ratio": 0.50,
        "capacity_multiplier": 0.50,
        "description": "Rolling stock consist reduced from 6 cars to 3 cars (50% capacity)."
    },
    "sudden_surge": {
        "label": "Sudden Concourse Surge",
        "arrival_multiplier": 1.0,
        "shock_step": 30,
        "shock_multiplier": 3.0,
        "p1_ratio": 0.60,
        "capacity_multiplier": 1.0,
        "description": "Abrupt step-function passenger shock arriving at step 30."
    }
}


class TransitSchedulingEnv(ENV_BASE_CLASS):
    """
    Gymnasium-compatible Transit Operations & Train Scheduling Environment.
    Models platform queues, passenger ingress/egress, train arrival/departure dynamics,
    Fruin Level-of-Service congestion penalties, and strict passenger conservation.
    """

    # Operational Action Mappings
    ACTION_MAINTAIN = 0
    ACTION_COMPRESS_P1 = 1
    ACTION_EXTEND_P1 = 2
    ACTION_COMPRESS_P2 = 3
    ACTION_EXTEND_P2 = 4
    ACTION_DISPATCH_RESERVE = 5

    ACTION_LABELS = {
        0: "Maintain Headway",
        1: "Compress Headway P1 (-10s)",
        2: "Extend Headway P1 (+10s)",
        3: "Compress Headway P2 (-10s)",
        4: "Extend Headway P2 (+10s)",
        5: "Dispatch Express Reserve Train",
    }

    # Operational Bounds
    MIN_HEADWAY_SEC = 20
    MAX_HEADWAY_SEC = 120
    DEFAULT_MAX_RESERVE_TRAINS = 3
    RESERVE_COOLDOWN_STEPS = 4  # 4 steps * 15s = 60s turnaround cooldown

    # Multi-Objective Reward Weights & Units
    # Documented transparently for auditing:
    REWARD_WEIGHTS = {
        "w_wait": 0.30,          # Weight for mean waiting time penalty (normalized by 180s)
        "w_queue": 0.25,         # Weight for total platform queue penalty (normalized by 60% capacity)
        "w_crowd": 0.20,         # Weight for Fruin LoS E/F crush density penalty (> 1.08 pax/m2)
        "w_throughput": 0.15,    # Bonus for boarded passengers (normalized by train capacity)
        "w_dispatch_cost": 0.15, # Operational energy/crew cost per reserve dispatch
        "w_stability": 0.05,     # Penalty for unnecessary headway modifications during low load
        "w_invalid": 0.10,       # Penalty for attempting an operationally disallowed action
    }

    def __init__(
        self,
        station_id: str = "STN_001",
        scenario: str = "normal",
        max_steps: int = 120,
        train_capacity: int = 240,
        reserve_trains: int = DEFAULT_MAX_RESERVE_TRAINS,
        seed: Optional[int] = 42,
    ):
        super().__init__()
        self.station_id = station_id if station_id in STATION_METADATA_REGISTRY else "STN_001"
        self.meta = STATION_METADATA_REGISTRY[self.station_id]
        self.station_capacity = self.meta["capacity"]
        self.scenario = scenario if scenario in SCENARIO_CONFIGS else "normal"
        self.scenario_cfg = SCENARIO_CONFIGS[self.scenario]

        self.max_steps = max_steps
        self.nominal_train_capacity = train_capacity
        self.train_capacity = int(train_capacity * self.scenario_cfg.get("capacity_multiplier", 1.0))
        self.initial_reserve_trains = reserve_trains
        self.initial_seed = seed

        # Gymnasium Spaces (10-dim normalized observation vector, 6 discrete actions)
        if GYMNASIUM_AVAILABLE:
            self.action_space = spaces.Discrete(6)
            self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(10,), dtype=np.float32)
        else:
            self.action_space = Discrete(6)
            self.observation_space = Box(low=0.0, high=1.0, shape=(10,), dtype=np.float32)

        self.rng = np.random.default_rng(seed)
        self.current_step = 0

        # Operational state
        self.headway_p1 = self.meta["base_headway"]
        self.headway_p2 = self.meta["base_headway"]
        self.countdown_p1 = self.headway_p1
        self.countdown_p2 = self.headway_p2

        self.queue_p1 = 0
        self.queue_p2 = 0
        self.concourse_pax = 0

        self.train_p1_pax = 0
        self.train_p2_pax = 0
        self.train_p1_dwelling = False
        self.train_p2_dwelling = False

        self.reserve_trains_available = self.initial_reserve_trains
        self.reserve_cooldown = 0
        self.total_reserve_dispatches = 0

        self.mean_wait_sec_p1 = 0.0
        self.mean_wait_sec_p2 = 0.0
        self.max_density = 0.0
        self.last_action = self.ACTION_MAINTAIN
        self.last_action_status = "INITIALIZED"
        self.last_action_reason = "System initialized"

        # Passenger conservation ledger
        self.total_spawned = 0
        self.total_boarded = 0
        self.total_alighted = 0
        self.total_exited = 0

        # Performance accumulation across episode
        self.cumulative_boarded = 0
        self.cumulative_wait_sec = 0.0
        self.peak_queue = 0
        self.los_violation_steps = 0
        self.invalid_action_count = 0

        self.reset(seed=seed)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Resets the environment state deterministically for a new episodic simulation run."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.initial_seed = seed

        if options and "scenario" in options and options["scenario"] in SCENARIO_CONFIGS:
            self.scenario = options["scenario"]
            self.scenario_cfg = SCENARIO_CONFIGS[self.scenario]
            self.train_capacity = int(self.nominal_train_capacity * self.scenario_cfg.get("capacity_multiplier", 1.0))

        if options and "station_id" in options and options["station_id"] in STATION_METADATA_REGISTRY:
            self.station_id = options["station_id"]
            self.meta = STATION_METADATA_REGISTRY[self.station_id]
            self.station_capacity = self.meta["capacity"]

        self.current_step = 0
        self.headway_p1 = self.meta["base_headway"]
        self.headway_p2 = self.meta["base_headway"]
        self.countdown_p1 = max(10, int(self.rng.integers(10, self.headway_p1 + 1)))
        self.countdown_p2 = max(10, int(self.rng.integers(10, self.headway_p2 + 1)))

        # Scenario-specific delay initialization
        if self.scenario == "train_delay":
            self.countdown_p2 += 40

        # Initial realistic commuter queues based on station capacity and scenario
        base_occupancy = self.rng.uniform(0.30, 0.42)
        if self.scenario in ("morning_peak", "festival_surge"):
            base_occupancy = self.rng.uniform(0.45, 0.60)
        elif self.scenario == "weekend":
            base_occupancy = self.rng.uniform(0.20, 0.30)

        initial_pax = int(self.station_capacity * base_occupancy)
        p1_ratio = self.scenario_cfg.get("p1_ratio", 0.52)
        platform_pax = int(initial_pax * 0.75)

        self.queue_p1 = int(platform_pax * p1_ratio)
        self.queue_p2 = platform_pax - self.queue_p1
        self.concourse_pax = initial_pax - platform_pax

        self.train_p1_pax = 0
        self.train_p2_pax = 0
        self.train_p1_dwelling = False
        self.train_p2_dwelling = False

        self.reserve_trains_available = self.initial_reserve_trains
        self.reserve_cooldown = 0
        self.total_reserve_dispatches = 0

        self.mean_wait_sec_p1 = 45.0
        self.mean_wait_sec_p2 = 45.0
        self.max_density = 0.45
        self.last_action = self.ACTION_MAINTAIN
        self.last_action_status = "RESET"
        self.last_action_reason = "Episode initialized"

        # Initialize conservation ledger
        self.total_spawned = initial_pax
        self.total_boarded = 0
        self.total_alighted = 0
        self.total_exited = 0

        self.cumulative_boarded = 0
        self.cumulative_wait_sec = 0.0
        self.peak_queue = self.queue_p1 + self.queue_p2
        self.los_violation_steps = 0
        self.invalid_action_count = 0

        obs = self.get_observation()
        info = self.get_state_dict()
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Executes one discrete operational time step (~15 seconds real-world interval).
        Enforces operational safety constraints, updates arrivals and train dynamics,
        calculates multi-objective rewards, and verifies passenger conservation.
        Returns: (observation, reward, terminated, truncated, info).
        """
        action = int(action)
        if not self.action_space.contains(action):
            action = self.ACTION_MAINTAIN

        self.current_step += 1
        dispatch_reserve = False
        action_status = "APPLIED"
        rejection_reason = "Executed successfully"
        action_penalty = 0.0

        # Decrement reserve turnaround cooldown
        if self.reserve_cooldown > 0:
            self.reserve_cooldown -= 1

        # 1. Operational Constraint Checking & Action Execution
        if action == self.ACTION_MAINTAIN:
            pass  # No change to headways

        elif action == self.ACTION_COMPRESS_P1:
            if self.headway_p1 <= self.MIN_HEADWAY_SEC:
                action_status = "REJECTED_CONSTRAINT"
                rejection_reason = f"Platform 1 already at minimum safety headway ({self.MIN_HEADWAY_SEC}s)"
                action_penalty = self.REWARD_WEIGHTS["w_invalid"]
                self.invalid_action_count += 1
            else:
                self.headway_p1 = max(self.MIN_HEADWAY_SEC, self.headway_p1 - 10)
                rejection_reason = f"Platform 1 headway compressed to {self.headway_p1}s"

        elif action == self.ACTION_EXTEND_P1:
            if self.headway_p1 >= self.MAX_HEADWAY_SEC:
                action_status = "REJECTED_CONSTRAINT"
                rejection_reason = f"Platform 1 already at maximum SLA headway ({self.MAX_HEADWAY_SEC}s)"
                action_penalty = self.REWARD_WEIGHTS["w_invalid"]
                self.invalid_action_count += 1
            else:
                self.headway_p1 = min(self.MAX_HEADWAY_SEC, self.headway_p1 + 10)
                rejection_reason = f"Platform 1 headway extended to {self.headway_p1}s"

        elif action == self.ACTION_COMPRESS_P2:
            if self.headway_p2 <= self.MIN_HEADWAY_SEC:
                action_status = "REJECTED_CONSTRAINT"
                rejection_reason = f"Platform 2 already at minimum safety headway ({self.MIN_HEADWAY_SEC}s)"
                action_penalty = self.REWARD_WEIGHTS["w_invalid"]
                self.invalid_action_count += 1
            else:
                self.headway_p2 = max(self.MIN_HEADWAY_SEC, self.headway_p2 - 10)
                rejection_reason = f"Platform 2 headway compressed to {self.headway_p2}s"

        elif action == self.ACTION_EXTEND_P2:
            if self.headway_p2 >= self.MAX_HEADWAY_SEC:
                action_status = "REJECTED_CONSTRAINT"
                rejection_reason = f"Platform 2 already at maximum SLA headway ({self.MAX_HEADWAY_SEC}s)"
                action_penalty = self.REWARD_WEIGHTS["w_invalid"]
                self.invalid_action_count += 1
            else:
                self.headway_p2 = min(self.MAX_HEADWAY_SEC, self.headway_p2 + 10)
                rejection_reason = f"Platform 2 headway extended to {self.headway_p2}s"

        elif action == self.ACTION_DISPATCH_RESERVE:
            if self.reserve_trains_available <= 0:
                action_status = "REJECTED_EXHAUSTED"
                rejection_reason = "No reserve trains available in depot (fleet exhausted)"
                action_penalty = self.REWARD_WEIGHTS["w_invalid"]
                self.invalid_action_count += 1
            elif self.reserve_cooldown > 0:
                action_status = "REJECTED_COOLDOWN"
                rejection_reason = f"Reserve siding in turnaround cooldown ({self.reserve_cooldown} steps remaining)"
                action_penalty = self.REWARD_WEIGHTS["w_invalid"]
                self.invalid_action_count += 1
            else:
                # Valid reserve dispatch
                dispatch_reserve = True
                self.reserve_trains_available -= 1
                self.reserve_cooldown = self.RESERVE_COOLDOWN_STEPS
                self.total_reserve_dispatches += 1

                # Route reserve train to platform with highest waiting queue
                if self.queue_p1 >= self.queue_p2:
                    self.countdown_p1 = 1
                    rejection_reason = f"Reserve train dispatched to Platform 1 (Remaining reserve: {self.reserve_trains_available})"
                else:
                    self.countdown_p2 = 1
                    rejection_reason = f"Reserve train dispatched to Platform 2 (Remaining reserve: {self.reserve_trains_available})"

        self.last_action = action
        self.last_action_status = action_status
        self.last_action_reason = rejection_reason

        # 2. Ingress & Concourse Transfer Dynamics (Poisson arrivals based on scenario)
        base_arrival_rate = (self.station_capacity / 120.0) * 0.25
        arr_mult = self.scenario_cfg.get("arrival_multiplier", 1.0)

        # Check for sudden surge shock
        if self.scenario == "sudden_surge" and self.current_step >= self.scenario_cfg.get("shock_step", 30):
            arr_mult = self.scenario_cfg.get("shock_multiplier", 3.0)

        nominal_arrival_rate = base_arrival_rate * arr_mult
        actual_arrivals = int(self.rng.poisson(lam=max(0.5, nominal_arrival_rate)))
        self.total_spawned += actual_arrivals

        # Commuters allocate to platforms based on scenario routing
        p1_share = self.scenario_cfg.get("p1_ratio", 0.52)
        p1_incoming = int(actual_arrivals * p1_share)
        p2_incoming = actual_arrivals - p1_incoming

        self.queue_p1 += p1_incoming
        self.queue_p2 += p2_incoming

        # 3. Platform 1 Train Cycle
        self.countdown_p1 -= 1
        p1_boarded = 0
        p1_alighted = 0
        if self.countdown_p1 <= 0:
            self.train_p1_dwelling = True
            self.countdown_p1 = self.headway_p1

            # Train alighting (passengers exiting train into concourse)
            p1_alighted = int(self.rng.integers(15, 45))
            self.total_alighted += p1_alighted
            self.total_spawned += p1_alighted  # Alighting commuters become active station pedestrians
            self.concourse_pax += p1_alighted

            # Train boarding
            avail_capacity = max(0, self.train_capacity - int(self.rng.integers(80, 140)))
            p1_boarded = min(self.queue_p1, avail_capacity)
            self.queue_p1 -= p1_boarded
            self.total_boarded += p1_boarded
            self.train_p1_pax = p1_boarded
        else:
            self.train_p1_dwelling = False

        # 4. Platform 2 Train Cycle
        self.countdown_p2 -= 1
        p2_boarded = 0
        p2_alighted = 0
        if self.countdown_p2 <= 0:
            self.train_p2_dwelling = True
            self.countdown_p2 = self.headway_p2

            # Train alighting
            p2_alighted = int(self.rng.integers(15, 45))
            self.total_alighted += p2_alighted
            self.total_spawned += p2_alighted
            self.concourse_pax += p2_alighted

            # Train boarding
            avail_capacity = max(0, self.train_capacity - int(self.rng.integers(80, 140)))
            p2_boarded = min(self.queue_p2, avail_capacity)
            self.queue_p2 -= p2_boarded
            self.total_boarded += p2_boarded
            self.train_p2_pax = p2_boarded
        else:
            self.train_p2_dwelling = False

        # Cumulative boarding tracking
        step_boarded = p1_boarded + p2_boarded
        self.cumulative_boarded += step_boarded

        # 5. Concourse Egress Flow (commuters exiting through turnstiles to street)
        exiting_pax = int(min(self.concourse_pax, self.rng.poisson(lam=max(1.0, nominal_arrival_rate * 0.95))))
        self.concourse_pax -= exiting_pax
        self.total_exited += exiting_pax

        # 6. Waiting Time Estimation (Little's Law W = L / lambda)
        effective_lambda_p1 = max(0.1, (nominal_arrival_rate * p1_share) / 15.0)
        effective_lambda_p2 = max(0.1, (nominal_arrival_rate * (1 - p1_share)) / 15.0)
        self.mean_wait_sec_p1 = round(min(600.0, self.queue_p1 / effective_lambda_p1), 1)
        self.mean_wait_sec_p2 = round(min(600.0, self.queue_p2 / effective_lambda_p2), 1)
        mean_wait_combined = (self.mean_wait_sec_p1 + self.mean_wait_sec_p2) / 2.0
        self.cumulative_wait_sec += mean_wait_combined

        # 7. Spatial Density (Fruin LoS pax/m2)
        p1_density = self.queue_p1 / 1100.0
        p2_density = self.queue_p2 / 1100.0
        concourse_density = self.concourse_pax / 1872.0
        self.max_density = round(max(p1_density, p2_density, concourse_density), 3)
        if self.max_density >= 1.08:  # Fruin LoS D threshold
            self.los_violation_steps += 1

        total_queue = self.queue_p1 + self.queue_p2
        if total_queue > self.peak_queue:
            self.peak_queue = total_queue

        # 8. Multi-Objective Reward Function
        # Components:
        r_wait = -self.REWARD_WEIGHTS["w_wait"] * min(1.0, mean_wait_combined / 180.0)
        r_queue = -self.REWARD_WEIGHTS["w_queue"] * min(1.0, total_queue / max(100.0, self.station_capacity * 0.6))
        r_crowd = -self.REWARD_WEIGHTS["w_crowd"] * max(0.0, (self.max_density - 1.08) * 2.0)
        r_throughput = self.REWARD_WEIGHTS["w_throughput"] * min(1.0, step_boarded / float(self.train_capacity))
        r_dispatch_cost = -self.REWARD_WEIGHTS["w_dispatch_cost"] if dispatch_reserve else 0.0

        # Schedule stability penalty (penalize changing headway back-and-forth during low load)
        r_stability = 0.0
        if action in (self.ACTION_COMPRESS_P1, self.ACTION_EXTEND_P1, self.ACTION_COMPRESS_P2, self.ACTION_EXTEND_P2):
            if total_queue < (self.station_capacity * 0.20):
                r_stability = -self.REWARD_WEIGHTS["w_stability"]

        reward = float(r_wait + r_queue + r_crowd + r_throughput + r_dispatch_cost + r_stability - action_penalty)

        # 9. Termination Conditions
        terminated = False  # Fixed-horizon episodic formulation
        truncated = self.current_step >= self.max_steps

        obs = self.get_observation()
        info = self.get_state_dict()
        info["step_reward"] = reward
        info["reward_breakdown"] = {
            "r_wait": round(r_wait, 4),
            "r_queue": round(r_queue, 4),
            "r_crowd": round(r_crowd, 4),
            "r_throughput": round(r_throughput, 4),
            "r_dispatch_cost": round(r_dispatch_cost, 4),
            "r_stability": round(r_stability, 4),
            "action_penalty": round(action_penalty, 4),
            "total_reward": round(reward, 4),
        }
        info["action_applied"] = self.ACTION_LABELS[action]
        info["action_status"] = action_status
        info["rejection_reason"] = rejection_reason

        return obs, reward, terminated, truncated, info

    def get_observation(self) -> np.ndarray:
        """
        Constructs a normalized (10,) float32 state vector for RL agents.
        All features normalized to [0.0, 1.0] without future demand lookahead.
        """
        p1_q_norm = np.clip(self.queue_p1 / 600.0, 0.0, 1.0)
        p2_q_norm = np.clip(self.queue_p2 / 600.0, 0.0, 1.0)
        conc_norm = np.clip(self.concourse_pax / 1200.0, 0.0, 1.0)

        cd1_norm = np.clip(self.countdown_p1 / float(self.MAX_HEADWAY_SEC), 0.0, 1.0)
        cd2_norm = np.clip(self.countdown_p2 / float(self.MAX_HEADWAY_SEC), 0.0, 1.0)

        hw1_norm = np.clip(self.headway_p1 / float(self.MAX_HEADWAY_SEC), 0.0, 1.0)
        hw2_norm = np.clip(self.headway_p2 / float(self.MAX_HEADWAY_SEC), 0.0, 1.0)

        wait_norm = np.clip(((self.mean_wait_sec_p1 + self.mean_wait_sec_p2) / 2.0) / 300.0, 0.0, 1.0)
        density_norm = np.clip(self.max_density / 2.5, 0.0, 1.0)
        reserve_norm = np.clip(self.reserve_trains_available / float(self.DEFAULT_MAX_RESERVE_TRAINS), 0.0, 1.0)

        return np.array([
            p1_q_norm, p2_q_norm, conc_norm,
            cd1_norm, cd2_norm,
            hw1_norm, hw2_norm,
            wait_norm, density_norm, reserve_norm
        ], dtype=np.float32)

    def get_state_dict(self) -> Dict[str, Any]:
        """Provides full operational metrics, queue lengths, and conservation diagnostics."""
        active_now = self.queue_p1 + self.queue_p2 + self.concourse_pax
        expected_active = self.total_spawned - self.total_boarded - self.total_exited
        conservation_delta = active_now - expected_active

        # Fruin Level of Service Classification
        if self.max_density < 0.31:
            los = "LoS A (Free Flow)"
        elif self.max_density < 0.43:
            los = "LoS B (Comfortable)"
        elif self.max_density < 0.72:
            los = "LoS C (Normal Flow)"
        elif self.max_density < 1.08:
            los = "LoS D (Restricted Flow)"
        elif self.max_density < 2.17:
            los = "LoS E (Severe Queueing)"
        else:
            los = "LoS F (Crush Density)"

        return {
            "step": self.current_step,
            "station_id": self.station_id,
            "station_name": self.meta["name"],
            "station_capacity": self.station_capacity,
            "scenario": self.scenario,
            "scenario_label": self.scenario_cfg["label"],
            "active_passengers": active_now,
            "occupancy_pct": round((active_now / float(self.station_capacity)) * 100.0, 1),
            "platform_1_queue": self.queue_p1,
            "platform_2_queue": self.queue_p2,
            "concourse_passengers": self.concourse_pax,
            "headway_p1_sec": self.headway_p1,
            "headway_p2_sec": self.headway_p2,
            "train_p1_countdown": self.countdown_p1,
            "train_p2_countdown": self.countdown_p2,
            "train_p1_dwelling": self.train_p1_dwelling,
            "train_p2_dwelling": self.train_p2_dwelling,
            "mean_wait_sec_p1": self.mean_wait_sec_p1,
            "mean_wait_sec_p2": self.mean_wait_sec_p2,
            "max_density_pax_m2": self.max_density,
            "fruin_los": los,
            "reserve_trains_available": self.reserve_trains_available,
            "reserve_cooldown": self.reserve_cooldown,
            "total_reserve_dispatches": self.total_reserve_dispatches,
            "last_action": self.last_action,
            "last_action_label": self.ACTION_LABELS.get(self.last_action, "Unknown"),
            "last_action_status": self.last_action_status,
            "last_action_reason": self.last_action_reason,
            "conservation_ledger": {
                "total_spawned": self.total_spawned,
                "total_alighted": self.total_alighted,
                "total_boarded": self.total_boarded,
                "total_exited": self.total_exited,
                "active_now": active_now,
                "conservation_delta": conservation_delta,
            },
            "episode_summary": {
                "cumulative_boarded": self.cumulative_boarded,
                "mean_waiting_time_sec": round(self.cumulative_wait_sec / max(1, self.current_step), 1),
                "peak_queue": self.peak_queue,
                "los_violation_steps": self.los_violation_steps,
                "invalid_action_count": self.invalid_action_count,
            }
        }
