"""
TransitPulse - Reinforcement Learning Train Scheduling Simulation Environment
Gymnasium-compatible simulation interface for autonomous transit dispatch optimization.
Decoupled from 3D/2D visual rendering engines to support headless high-throughput training.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np

# Canonical Station Capacities from authoritative metadata
STATION_METADATA_REGISTRY = {
    "STN_001": {"name": "Central Interchange", "capacity": 1800, "base_headway": 45, "platforms": 2},
    "STN_002": {"name": "Tech Park", "capacity": 1200, "base_headway": 40, "platforms": 2},
    "STN_003": {"name": "City Market", "capacity": 950, "base_headway": 50, "platforms": 2},
    "STN_004": {"name": "University Road", "capacity": 850, "base_headway": 55, "platforms": 2},
    "STN_005": {"name": "Airport Terminal", "capacity": 1500, "base_headway": 60, "platforms": 2},
    "STN_006": {"name": "Riverfront", "capacity": 700, "base_headway": 60, "platforms": 2},
}


class Space:
    """Lightweight duck-typed space compatible with Gymnasium spaces."""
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


class TransitSchedulingEnv:
    """
    Gymnasium-compatible Transit Operations & Train Scheduling Environment.
    Models platform queues, passenger ingress/egress, train arrival/departure dynamics,
    Fruin Level-of-Service congestion penalties, and strict passenger conservation.
    """

    # Action mappings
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

    def __init__(
        self,
        station_id: str = "STN_001",
        max_steps: int = 120,
        train_capacity: int = 240,
        seed: Optional[int] = 42,
    ):
        self.station_id = station_id if station_id in STATION_METADATA_REGISTRY else "STN_001"
        self.meta = STATION_METADATA_REGISTRY[self.station_id]
        self.station_capacity = self.meta["capacity"]
        self.max_steps = max_steps
        self.train_capacity = train_capacity
        self.initial_seed = seed

        # Spaces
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

        self.mean_wait_sec_p1 = 0.0
        self.mean_wait_sec_p2 = 0.0
        self.max_density = 0.0

        # Passenger conservation ledger
        self.total_spawned = 0
        self.total_boarded = 0
        self.total_alighted = 0
        self.total_exited = 0

        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Resets the environment state for a new episodic simulation run."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.initial_seed = seed

        self.current_step = 0
        self.headway_p1 = self.meta["base_headway"]
        self.headway_p2 = self.meta["base_headway"]
        self.countdown_p1 = max(10, self.rng.integers(10, self.headway_p1 + 1))
        self.countdown_p2 = max(10, self.rng.integers(10, self.headway_p2 + 1))

        # Initial realistic commuter queues based on station capacity
        base_occupancy = self.rng.uniform(0.30, 0.45)
        initial_pax = int(self.station_capacity * base_occupancy)

        self.queue_p1 = int(initial_pax * 0.40)
        self.queue_p2 = int(initial_pax * 0.35)
        self.concourse_pax = initial_pax - self.queue_p1 - self.queue_p2

        self.train_p1_pax = 0
        self.train_p2_pax = 0
        self.train_p1_dwelling = False
        self.train_p2_dwelling = False

        self.mean_wait_sec_p1 = 45.0
        self.mean_wait_sec_p2 = 45.0
        self.max_density = 0.45

        # Initialize conservation ledger
        self.total_spawned = initial_pax
        self.total_boarded = 0
        self.total_alighted = 0
        self.total_exited = 0

        obs = self.get_observation()
        info = self.get_state_dict()
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Executes one discrete operational time step (~15 seconds real-world interval).
        Returns: (observation, reward, terminated, truncated, info).
        """
        if not self.action_space.contains(action):
            action = self.ACTION_MAINTAIN

        self.current_step += 1
        dispatch_reserve = False

        # 1. Apply Scheduling Action
        if action == self.ACTION_COMPRESS_P1:
            self.headway_p1 = max(20, self.headway_p1 - 10)
        elif action == self.ACTION_EXTEND_P1:
            self.headway_p1 = min(120, self.headway_p1 + 10)
        elif action == self.ACTION_COMPRESS_P2:
            self.headway_p2 = max(20, self.headway_p2 - 10)
        elif action == self.ACTION_EXTEND_P2:
            self.headway_p2 = min(120, self.headway_p2 + 10)
        elif action == self.ACTION_DISPATCH_RESERVE:
            dispatch_reserve = True
            # Direct reserve train to platform with highest queue
            if self.queue_p1 >= self.queue_p2:
                self.countdown_p1 = 1
            else:
                self.countdown_p2 = 1

        # 2. Ingress & Concourse Transfer Dynamics (Poisson arrivals)
        nominal_arrival_rate = (self.station_capacity / 120.0) * 0.25
        actual_arrivals = int(self.rng.poisson(lam=nominal_arrival_rate))
        self.total_spawned += actual_arrivals

        # Commuters allocate to platforms based on current load
        p1_share = 0.52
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
            # Train alighting
            p1_alighted = int(self.rng.integers(15, 45))
            self.total_alighted += p1_alighted
            self.total_spawned += p1_alighted  # Alighting commuters become active station pedestrians
            self.concourse_pax += p1_alighted

            # Train boarding
            avail_capacity = max(0, self.train_capacity - self.rng.integers(80, 140))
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
            avail_capacity = max(0, self.train_capacity - self.rng.integers(80, 140))
            p2_boarded = min(self.queue_p2, avail_capacity)
            self.queue_p2 -= p2_boarded
            self.total_boarded += p2_boarded
            self.train_p2_pax = p2_boarded
        else:
            self.train_p2_dwelling = False

        # 5. Concourse Egress Flow (commuters exiting through turnstiles to street)
        exiting_pax = int(min(self.concourse_pax, self.rng.poisson(lam=max(1.0, nominal_arrival_rate * 0.95))))
        self.concourse_pax -= exiting_pax
        self.total_exited += exiting_pax

        # 6. Little's Law Waiting Time Estimation (W = L / lambda)
        effective_lambda_p1 = max(0.1, (nominal_arrival_rate * p1_share) / 15.0)  # pax/sec
        effective_lambda_p2 = max(0.1, (nominal_arrival_rate * (1 - p1_share)) / 15.0)
        self.mean_wait_sec_p1 = round(min(600.0, self.queue_p1 / effective_lambda_p1), 1)
        self.mean_wait_sec_p2 = round(min(600.0, self.queue_p2 / effective_lambda_p2), 1)

        # 7. Spatial Density (Fruin LoS pax/m2)
        # Platform 1 Area = 1100 m2, Platform 2 Area = 1100 m2
        p1_density = self.queue_p1 / 1100.0
        p2_density = self.queue_p2 / 1100.0
        concourse_density = self.concourse_pax / 1872.0
        self.max_density = round(max(p1_density, p2_density, concourse_density), 3)

        # 8. Multi-Objective Reward Function
        # Penalizes queue length, excessive wait times, overcrowding (Fruin LoS E/F), and energy cost of reserve dispatch
        wait_penalty = ((self.mean_wait_sec_p1 + self.mean_wait_sec_p2) / 2.0) / 120.0
        queue_penalty = (self.queue_p1 + self.queue_p2) / max(100.0, self.station_capacity * 0.5)
        crowd_penalty = max(0.0, (self.max_density - 1.08) * 3.0)  # LoS D threshold
        energy_penalty = 1.5 if dispatch_reserve else 0.0

        reward = -float(0.35 * wait_penalty + 0.35 * queue_penalty + 0.20 * crowd_penalty + 0.10 * energy_penalty)

        # 9. Termination Conditions
        terminated = False
        truncated = self.current_step >= self.max_steps

        obs = self.get_observation()
        info = self.get_state_dict()
        info["step_reward"] = reward
        info["action_applied"] = self.ACTION_LABELS[action]

        return obs, reward, terminated, truncated, info

    def get_observation(self) -> np.ndarray:
        """Constructs a normalized (10,) float32 state vector for RL agents."""
        p1_q_norm = np.clip(self.queue_p1 / 600.0, 0.0, 1.0)
        p2_q_norm = np.clip(self.queue_p2 / 600.0, 0.0, 1.0)
        conc_norm = np.clip(self.concourse_pax / 1200.0, 0.0, 1.0)

        cd1_norm = np.clip(self.countdown_p1 / 120.0, 0.0, 1.0)
        cd2_norm = np.clip(self.countdown_p2 / 120.0, 0.0, 1.0)

        hw1_norm = np.clip(self.headway_p1 / 120.0, 0.0, 1.0)
        hw2_norm = np.clip(self.headway_p2 / 120.0, 0.0, 1.0)

        wait_norm = np.clip(((self.mean_wait_sec_p1 + self.mean_wait_sec_p2) / 2.0) / 300.0, 0.0, 1.0)
        density_norm = np.clip(self.max_density / 2.5, 0.0, 1.0)
        occ_ratio = np.clip((self.queue_p1 + self.queue_p2 + self.concourse_pax) / self.station_capacity, 0.0, 1.0)

        return np.array([
            p1_q_norm, p2_q_norm, conc_norm,
            cd1_norm, cd2_norm,
            hw1_norm, hw2_norm,
            wait_norm, density_norm, occ_ratio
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
            "active_passengers": active_now,
            "occupancy_pct": round((active_now / self.station_capacity) * 100.0, 1),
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
            "conservation_ledger": {
                "total_spawned": self.total_spawned,
                "total_alighted": self.total_alighted,
                "total_boarded": self.total_boarded,
                "total_exited": self.total_exited,
                "active_now": active_now,
                "conservation_delta": conservation_delta,
            }
        }
