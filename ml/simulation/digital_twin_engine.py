"""
TransitPulse - Advanced Station Digital Twin Simulation Engine 2.0
Simulates microscopic agent-based commuter kinematics, train arrival/boarding dynamics,
Fruin Level-of-Service (LoS) density modeling, queue accumulation, and emergency evacuation drills
across all 6 transit network stations with guaranteed passenger conservation.
"""

from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd


# Station Layout Coordinate Bounds (meters)
STATION_WIDTH = 140.0
STATION_HEIGHT = 80.0

# Fruin Pedestrian Level of Service (LoS) Standards (John J. Fruin, 1971 & TCQSM 3rd Ed.)
# Circulation / Walkway Thresholds (pax / m²)
FRUIN_WALKWAY_LOS = {
    "LoS A": {"max_density": 0.31, "label": "Free Flow", "color": "#10B981"},
    "LoS B": {"max_density": 0.43, "label": "Comfortable Circulation", "color": "#10B981"},
    "LoS C": {"max_density": 0.72, "label": "Normal Flow", "color": "#F59E0B"},
    "LoS D": {"max_density": 1.08, "label": "Restricted Flow", "color": "#F97316"},
    "LoS E": {"max_density": 2.17, "label": "Severe Queueing", "color": "#EF4444"},
    "LoS F": {"max_density": 99.0, "label": "Crush Density", "color": "#991B1B"}
}

# Platform Standing Area Thresholds (pax / m²)
FRUIN_STANDING_LOS = {
    "LoS A": {"max_density": 0.80, "label": "Comfortable Standing", "color": "#10B981"},
    "LoS B": {"max_density": 1.20, "label": "Moderate Standing", "color": "#10B981"},
    "LoS C": {"max_density": 1.80, "label": "Constrained Standing", "color": "#F59E0B"},
    "LoS D": {"max_density": 2.50, "label": "Heavy Queueing", "color": "#F97316"},
    "LoS E": {"max_density": 3.50, "label": "Extreme Congestion", "color": "#EF4444"},
    "LoS F": {"max_density": 99.0, "label": "Crush Hazard", "color": "#991B1B"}
}

# Base Architectural Layout Definitions for all 6 Stations
STATION_ARCHITECTURES = {
    "STN_001": {
        "name": "Central Interchange",
        "type": "Dual-Level Grand Interchange",
        "description": "High-capacity network hub connecting Blue and Red lines with 2 island platforms and 4 tracks.",
        "platform_count": 2,
        "tracks": ["Track 1 (Northbound)", "Track 2 (Southbound)", "Track 3 (East Loop)", "Track 4 (West Loop)"],
        "gate_count": 8,
        "escalator_count": 4,
        "has_mezzanine": True,
        "has_luggage_conveyor": False
    },
    "STN_002": {
        "name": "Tech Park",
        "type": "Elevated Rapid Commuter Hub",
        "description": "High-throughput commuter station featuring elevated concourse, dual side platforms, and bypass express track.",
        "platform_count": 2,
        "tracks": ["Track 1 (Mainline)", "Track 2 (Mainline)", "Track 3 (Express Bypass)"],
        "gate_count": 6,
        "escalator_count": 3,
        "has_mezzanine": True,
        "has_luggage_conveyor": False
    },
    "STN_003": {
        "name": "City Market",
        "type": "Surface Terminus Plaza",
        "description": "Historic market terminal with wide street plaza, high-capacity turnstile banks, and stub-end tracks with bumper stops.",
        "platform_count": 2,
        "tracks": ["Track 1 (Bay A)", "Track 2 (Bay B)"],
        "gate_count": 10,
        "escalator_count": 2,
        "has_mezzanine": False,
        "has_luggage_conveyor": False
    },
    "STN_004": {
        "name": "University Road",
        "type": "Deep Underground Island Station",
        "description": "Compact subterranean station with single wide island platform serving bidirectional student flows.",
        "platform_count": 2,
        "tracks": ["Track 1 (Inbound)", "Track 2 (Outbound)"],
        "gate_count": 4,
        "escalator_count": 2,
        "has_mezzanine": False,
        "has_luggage_conveyor": False
    },
    "STN_005": {
        "name": "Airport Terminal",
        "type": "Airport Express Terminal",
        "description": "Dedicated airport link terminal with wide luggage turnstiles, direct check-in kiosks, and extended boarding platform.",
        "platform_count": 2,
        "tracks": ["Track 1 (Express Spur 1)", "Track 2 (Express Spur 2)"],
        "gate_count": 6,
        "escalator_count": 4,
        "has_mezzanine": True,
        "has_luggage_conveyor": True
    },
    "STN_006": {
        "name": "Riverfront",
        "type": "Linear Scenic Mezzanine",
        "description": "Scenic station along the river corridor with glass concourse, twin side platforms, and natural ventilation corridors.",
        "platform_count": 2,
        "tracks": ["Track 1 (Riverside)", "Track 2 (Cityside)"],
        "gate_count": 5,
        "escalator_count": 2,
        "has_mezzanine": True,
        "has_luggage_conveyor": False
    }
}

# Standard Architectural Zones (meter bounds)
ZONES_METADATA = {
    "ENTRANCE_STREET": {"x_range": (0.0, 24.0), "y_range": (26.0, 54.0), "label": "South Mezzanine & Entrance", "area_m2": 672.0},
    "INBOUND_GATES": {"x_range": (25.0, 29.0), "y_range": (40.0, 54.0), "label": "Turnstiles (Entry)", "area_m2": 56.0},
    "OUTBOUND_GATES": {"x_range": (25.0, 29.0), "y_range": (26.0, 38.0), "label": "Turnstiles (Exit)", "area_m2": 48.0},
    "MAIN_CONCOURSE": {"x_range": (31.0, 70.0), "y_range": (16.0, 64.0), "label": "Central Concourse", "area_m2": 1872.0},
    "TICKETING_AREA": {"x_range": (6.0, 20.0), "y_range": (28.0, 38.0), "label": "Ticketing & Info Kiosks", "area_m2": 140.0},
    "ESCALATOR_P1": {"x_range": (72.0, 86.0), "y_range": (48.0, 58.0), "label": "Escalator to Platform 1", "area_m2": 140.0},
    "ESCALATOR_P2": {"x_range": (72.0, 86.0), "y_range": (22.0, 32.0), "label": "Escalator to Platform 2", "area_m2": 140.0},
    "PLATFORM_1": {"x_range": (88.0, 138.0), "y_range": (46.0, 68.0), "label": "Platform 1 (Northbound)", "area_m2": 1100.0},
    "PLATFORM_2": {"x_range": (88.0, 138.0), "y_range": (12.0, 34.0), "label": "Platform 2 (Southbound)", "area_m2": 1100.0},
    "TRACK_1": {"x_range": (88.0, 138.0), "y_range": (69.0, 76.0), "label": "Track 1 (Northbound)", "area_m2": 350.0},
    "TRACK_2": {"x_range": (88.0, 138.0), "y_range": (4.0, 11.0), "label": "Track 2 (Southbound)", "area_m2": 350.0}
}

EMERGENCY_EXITS = [
    {"id": "EX_1", "x": 2.0, "y": 40.0, "name": "Street Main Exit West", "width_m": 3.2},
    {"id": "EX_2", "x": 50.0, "y": 78.0, "name": "Concourse North Exit", "width_m": 2.6},
    {"id": "EX_3", "x": 138.0, "y": 57.0, "name": "Platform 1 Emergency Stair East", "width_m": 2.2},
    {"id": "EX_4", "x": 138.0, "y": 23.0, "name": "Platform 2 Emergency Stair East", "width_m": 2.2}
]


class PassengerAgent:
    """Represents an individual commuter agent moving through the virtual metro station."""

    def __init__(
        self,
        agent_id: int,
        x: float,
        y: float,
        target_platform: str = "PLATFORM_1",
        is_alighting: bool = False,
        speed: float = 1.25,
        spawn_step: int = 0
    ):
        self.agent_id = agent_id
        self.x = float(x)
        self.y = float(y)
        self.target_platform = target_platform
        self.is_alighting = is_alighting
        self.base_speed = float(speed)
        self.speed = float(speed)
        self.dwell_timer = 0
        self.evacuating = False
        self.spawn_step = spawn_step
        self.in_queue = False
        self.queue_wait_steps = 0

        if is_alighting:
            self.state = "ALIGHTING"
            esc_y = 53.0 if target_platform == "PLATFORM_1" else 27.0
            self.waypoints = [
                (78.0, esc_y),
                (50.0, 32.0),
                (27.0, 32.0),  # Outbound turnstiles
                (6.0, 40.0)    # Street exit
            ]
        else:
            self.state = "ENTERING"
            esc_y = 53.0 if target_platform == "PLATFORM_1" else 27.0
            plat_y = 57.0 if target_platform == "PLATFORM_1" else 23.0
            self.waypoints = [
                (20.0, 45.0),  # Ticketing hall
                (27.0, 45.0),  # Inbound turnstiles
                (50.0, 45.0),  # Concourse
                (78.0, esc_y), # Escalator
                (112.0, plat_y) # Platform waiting area
            ]

        self.current_wp_idx = 0


class TrainState:
    """Tracks dynamic train arrival, dwelling, boarding, and departure on a platform."""

    def __init__(self, platform: str, headway_steps: int = 40):
        self.platform = platform
        self.headway_steps = headway_steps
        self.state = "EN_ROUTE"  # EN_ROUTE | ARRIVING | DWELLING | DEPARTING
        self.countdown = headway_steps
        self.dwell_timer = 0
        self.train_capacity = 220
        self.train_x = -60.0  # Offscreen
        self.passengers_boarded = 0
        self.passengers_alighted = 0

    def step(self) -> Tuple[str, int, int]:
        """Advances train lifecycle. Returns (state, alighted_pax, boarded_pax)."""
        alighted = 0
        boarded = 0

        if self.state == "EN_ROUTE":
            self.countdown -= 1
            if self.countdown <= 0:
                self.state = "ARRIVING"
                self.train_x = 20.0
        elif self.state == "ARRIVING":
            self.train_x += 12.0
            if self.train_x >= 88.0:
                self.train_x = 88.0
                self.state = "DWELLING"
                self.dwell_timer = 12  # Dwell for 12 steps (~18s)
                alighted = np.random.randint(15, 35)
        elif self.state == "DWELLING":
            self.dwell_timer -= 1
            if self.dwell_timer <= 0:
                self.state = "DEPARTING"
        elif self.state == "DEPARTING":
            self.train_x += 15.0
            if self.train_x > 180.0:
                self.state = "EN_ROUTE"
                self.countdown = self.headway_steps
                self.train_x = -60.0

        return self.state, alighted, boarded


class StationDigitalTwinSimulation:
    """
    Advanced microscopic agent-based and spatial density simulation of a transit station.
    Features passenger conservation, train boarding/alighting cycles, and Fruin LoS standards.
    """

    def __init__(self, station_id: str = "STN_001", station_capacity: int = 1800, seed: int = 42):
        self.station_id = station_id
        self.architecture = STATION_ARCHITECTURES.get(station_id, STATION_ARCHITECTURES["STN_001"])
        self.capacity = max(100, station_capacity)
        self.rng = np.random.default_rng(seed)
        self.agents: List[PassengerAgent] = []
        self.step_count = 0

        # Passenger conservation ledger
        self.total_spawned = 0
        self.total_boarded = 0
        self.total_alighted = 0
        self.total_exited = 0
        self.total_evacuated = 0

        # Evacuation state
        self.evacuation_mode = False
        self.evacuation_start_step = None
        self.evacuation_clearance_time_sec = None

        # Train controllers for Platform 1 & Platform 2
        self.train_p1 = TrainState(platform="PLATFORM_1", headway_steps=35)
        self.train_p2 = TrainState(platform="PLATFORM_2", headway_steps=45)

        # Spatial grid for density calculation
        self.grid_nx = 35
        self.grid_ny = 20
        self.dx = STATION_WIDTH / self.grid_nx
        self.dy = STATION_HEIGHT / self.grid_ny

        self.reset()

    def reset(self, initial_passenger_count: Optional[int] = None):
        """Resets simulation to initial station load with full conservation tracking."""
        self.agents.clear()
        self.step_count = 0
        self.total_spawned = 0
        self.total_boarded = 0
        self.total_alighted = 0
        self.total_exited = 0
        self.total_evacuated = 0
        self.evacuation_mode = False
        self.evacuation_start_step = None
        self.evacuation_clearance_time_sec = None
        self.train_p1 = TrainState(platform="PLATFORM_1", headway_steps=35)
        self.train_p2 = TrainState(platform="PLATFORM_2", headway_steps=45)

        target_pop = initial_passenger_count if initial_passenger_count is not None else int(self.capacity * 0.45)
        sim_agents_count = min(320, max(40, target_pop // 4))

        for i in range(sim_agents_count):
            plat = "PLATFORM_1" if self.rng.random() < 0.52 else "PLATFORM_2"
            loc_choice = self.rng.random()
            if loc_choice < 0.25:
                x = self.rng.uniform(6.0, 26.0)
                y = self.rng.uniform(32.0, 50.0)
            elif loc_choice < 0.55:
                x = self.rng.uniform(32.0, 70.0)
                y = self.rng.uniform(20.0, 60.0)
            else:
                if plat == "PLATFORM_1":
                    x = self.rng.uniform(90.0, 135.0)
                    y = self.rng.uniform(48.0, 66.0)
                else:
                    x = self.rng.uniform(90.0, 135.0)
                    y = self.rng.uniform(14.0, 32.0)

            speed = self.rng.uniform(1.0, 1.4)
            agent = PassengerAgent(agent_id=i, x=x, y=y, target_platform=plat, speed=speed, spawn_step=0)
            self.agents.append(agent)

        self.total_spawned = len(self.agents)

    def trigger_evacuation(self):
        """Activates emergency evacuation protocol."""
        self.evacuation_mode = True
        self.evacuation_start_step = self.step_count

        for a in self.agents:
            a.evacuating = True
            best_ex = min(
                EMERGENCY_EXITS,
                key=lambda ex: (ex["x"] - a.x) ** 2 + (ex["y"] - a.y) ** 2
            )
            a.waypoints = [(best_ex["x"], best_ex["y"])]
            a.current_wp_idx = 0
            a.speed = a.base_speed * 1.30  # Emergency egress velocity

    def step(self, spawn_multiplier: float = 1.0) -> Dict[str, Any]:
        """Advances simulation by 1 discrete time step (approx 1.5 seconds real-time)."""
        self.step_count += 1
        active_agents = []

        # 1. Update train cycles
        p1_state, p1_alighted, _ = self.train_p1.step()
        p2_state, p2_alighted, _ = self.train_p2.step()

        # Spawn alighting passengers from dwelling trains
        if p1_alighted > 0 and not self.evacuation_mode:
            self.total_alighted += p1_alighted
            self.total_spawned += p1_alighted
            for j in range(p1_alighted):
                a_id = 900000 + self.step_count * 100 + j
                alight_agent = PassengerAgent(
                    agent_id=a_id,
                    x=self.rng.uniform(92.0, 130.0),
                    y=self.rng.uniform(50.0, 64.0),
                    target_platform="PLATFORM_1",
                    is_alighting=True,
                    speed=self.rng.uniform(1.1, 1.35),
                    spawn_step=self.step_count
                )
                self.agents.append(alight_agent)

        if p2_alighted > 0 and not self.evacuation_mode:
            self.total_alighted += p2_alighted
            self.total_spawned += p2_alighted
            for j in range(p2_alighted):
                a_id = 950000 + self.step_count * 100 + j
                alight_agent = PassengerAgent(
                    agent_id=a_id,
                    x=self.rng.uniform(92.0, 130.0),
                    y=self.rng.uniform(16.0, 30.0),
                    target_platform="PLATFORM_2",
                    is_alighting=True,
                    speed=self.rng.uniform(1.1, 1.35),
                    spawn_step=self.step_count
                )
                self.agents.append(alight_agent)

        # 2. Update existing agents with Fruin density speed decay & turnstile/escalator queueing
        # Precompute coarse zone densities for Fruin speed decay
        gate_density = sum(1 for ag in self.agents if 22.0 <= ag.x <= 32.0) / 104.0
        esc_density = sum(1 for ag in self.agents if 70.0 <= ag.x <= 88.0) / 280.0
        concourse_density = sum(1 for ag in self.agents if 31.0 <= ag.x <= 70.0) / 1872.0

        for a in self.agents:
            if a.current_wp_idx < len(a.waypoints):
                target_x, target_y = a.waypoints[a.current_wp_idx]
                dx = target_x - a.x
                dy = target_y - a.y
                dist = np.hypot(dx, dy)

                # Local density lookup for Fruin speed decay: v(D) = v0 * max(0.15, 1 - D/D_jam)
                if 22.0 <= a.x <= 32.0:
                    local_d = gate_density * 2.5
                elif 70.0 <= a.x <= 88.0:
                    local_d = esc_density * 2.0
                else:
                    local_d = concourse_density

                decay_factor = max(0.15, 1.0 - (local_d / 3.0))
                a.speed = round(a.base_speed * decay_factor, 3)
                a.in_queue = (not a.evacuating) and (decay_factor < 0.78) and (22.0 <= a.x <= 32.0 or 70.0 <= a.x <= 88.0)
                if a.in_queue:
                    a.queue_wait_steps += 1

                if dist < 2.5:
                    a.current_wp_idx += 1
                    if a.current_wp_idx >= len(a.waypoints):
                        if a.evacuating:
                            self.total_evacuated += 1
                            continue  # Evacuated off-site
                        elif a.is_alighting:
                            self.total_exited += 1
                            continue  # Exited station to street
                        else:
                            a.state = "PLATFORM_WAIT"
                            a.in_queue = False
                else:
                    move_dist = min(dist, a.speed * 1.5)
                    angle = np.arctan2(dy, dx) + self.rng.normal(0, 0.05)
                    a.x += np.cos(angle) * move_dist
                    a.y += np.sin(angle) * move_dist
                    a.x = np.clip(a.x, 2.0, 138.0)
                    a.y = np.clip(a.y, 6.0, 74.0)

                active_agents.append(a)
            elif a.state == "PLATFORM_WAIT" and not a.evacuating:
                # Platform dwell and train boarding check
                can_board = False
                if a.target_platform == "PLATFORM_1" and self.train_p1.state == "DWELLING":
                    can_board = True
                elif a.target_platform == "PLATFORM_2" and self.train_p2.state == "DWELLING":
                    can_board = True

                if can_board and self.rng.random() < 0.35:
                    self.total_boarded += 1
                    continue  # Boarded the train

                # Wander slightly while waiting
                a.x += self.rng.normal(0, 0.12)
                a.y += self.rng.normal(0, 0.12)
                if a.target_platform == "PLATFORM_1":
                    a.x = np.clip(a.x, 90.0, 136.0)
                    a.y = np.clip(a.y, 48.0, 66.0)
                else:
                    a.x = np.clip(a.x, 90.0, 136.0)
                    a.y = np.clip(a.y, 14.0, 32.0)

                active_agents.append(a)

        self.agents = active_agents

        # 3. Spawn new inbound commuters (if not in evacuation)
        if not self.evacuation_mode and len(self.agents) < 380:
            spawn_prob = 0.65 * spawn_multiplier
            if self.rng.random() < spawn_prob:
                plat = "PLATFORM_1" if self.rng.random() < 0.52 else "PLATFORM_2"
                new_a = PassengerAgent(
                    agent_id=self.step_count * 100 + len(self.agents),
                    x=self.rng.uniform(2.0, 8.0),
                    y=self.rng.uniform(36.0, 48.0),
                    target_platform=plat,
                    speed=self.rng.uniform(1.0, 1.4),
                    spawn_step=self.step_count
                )
                self.agents.append(new_a)
                self.total_spawned += 1

        # 4. Check evacuation completion
        if self.evacuation_mode and len(self.agents) == 0 and self.evacuation_clearance_time_sec is None:
            elapsed_steps = self.step_count - self.evacuation_start_step
            self.evacuation_clearance_time_sec = round(elapsed_steps * 1.5, 1)

        return self.get_state_metrics()

    def get_state_metrics(self) -> Dict[str, Any]:
        """
        Calculates platform loads, bottlenecks, Fruin LoS tiers,
        and passenger conservation ledger.
        """
        p1_count = sum(1 for a in self.agents if 88.0 <= a.x <= 138.0 and 46.0 <= a.y <= 68.0)
        p2_count = sum(1 for a in self.agents if 88.0 <= a.x <= 138.0 and 12.0 <= a.y <= 34.0)
        concourse_count = sum(1 for a in self.agents if 31.0 <= a.x <= 70.0 and 16.0 <= a.y <= 64.0)
        gates_count = sum(1 for a in self.agents if 20.0 <= a.x <= 30.0)

        # 2D Density Grid (agents / m²)
        grid_counts = np.zeros((self.grid_ny, self.grid_nx), dtype=float)
        for a in self.agents:
            gx = int(np.clip(a.x / self.dx, 0, self.grid_nx - 1))
            gy = int(np.clip(a.y / self.dy, 0, self.grid_ny - 1))
            grid_counts[gy, gx] += 1.0

        cell_area_m2 = self.dx * self.dy
        density_matrix = grid_counts / max(1.0, cell_area_m2)

        # Fruin-Calibrated Hotspot Identification
        hotspots = []
        if len(self.agents) > 0:
            flat_indices = np.argsort(density_matrix.ravel())[::-1][:4]
            for idx in flat_indices:
                density_val = float(density_matrix.ravel()[idx])
                gy, gx = divmod(idx, self.grid_nx)
                center_x = (gx + 0.5) * self.dx
                center_y = (gy + 0.5) * self.dy

                # Determine zone type
                is_platform = center_x >= 88.0

                # Defensible Fruin Classification
                if is_platform:
                    if density_val >= 2.50:
                        risk = "Critical"
                    elif density_val >= 1.80:
                        risk = "High"
                    elif density_val >= 1.20:
                        risk = "Moderate"
                    else:
                        continue  # Normal LoS A/B, not a bottleneck
                    loc_label = "Platform 1 Edge" if center_y >= 40.0 else "Platform 2 Edge"
                else:
                    if density_val >= 1.08:
                        risk = "Critical"
                    elif density_val >= 0.72:
                        risk = "High"
                    elif density_val >= 0.43:
                        risk = "Moderate"
                    else:
                        continue  # Normal circulation, not a bottleneck

                    if center_x >= 70.0:
                        loc_label = "Escalator Bank Throat"
                    elif center_x <= 30.0:
                        loc_label = "Turnstile Ingress Queue"
                    else:
                        loc_label = "Central Concourse Throat"

                hotspots.append({
                    "x": round(center_x, 1),
                    "y": round(center_y, 1),
                    "density": round(density_val, 2),
                    "location": loc_label,
                    "risk": risk
                })

        # Passenger Conservation Equation Verification
        # Total Active = Spawned - Boarded - Exited - Evacuated
        conservation_balance = self.total_spawned - (self.total_boarded + self.total_exited + self.total_evacuated) - len(self.agents)

        turnstile_q = sum(1 for a in self.agents if a.in_queue and a.x <= 35.0)
        escalator_q = sum(1 for a in self.agents if a.in_queue and a.x > 35.0)
        avg_q_wait_sec = round(
            float(np.mean([a.queue_wait_steps * 1.5 for a in self.agents if a.queue_wait_steps > 0]))
            if any(a.queue_wait_steps > 0 for a in self.agents) else 0.0,
            1
        )

        return {
            "total_active_agents": len(self.agents),
            "platform_1_count": p1_count,
            "platform_2_count": p2_count,
            "concourse_count": concourse_count,
            "gates_count": gates_count,
            "turnstile_queue_count": turnstile_q,
            "escalator_queue_count": escalator_q,
            "mean_queue_wait_sec": avg_q_wait_sec,
            "train_p1_state": self.train_p1.state,
            "train_p2_state": self.train_p2.state,
            "evacuation_mode": self.evacuation_mode,
            "evacuated_count": self.total_evacuated,
            "evacuation_clearance_time_sec": self.evacuation_clearance_time_sec,
            "hotspots": hotspots,
            "step": self.step_count,
            "conservation_ledger": {
                "total_spawned": self.total_spawned,
                "total_boarded": self.total_boarded,
                "total_alighted": self.total_alighted,
                "total_exited": self.total_exited,
                "total_evacuated": self.total_evacuated,
                "active_now": len(self.agents),
                "conservation_delta": conservation_balance  # Should strictly equal 0
            }
        }

    def get_agent_positions(self) -> pd.DataFrame:
        """Returns DataFrame of active agents for visualization."""
        if not self.agents:
            return pd.DataFrame(columns=["x", "y", "state", "target_platform", "speed", "evacuating"])
        data = [{
            "x": a.x,
            "y": a.y,
            "state": a.state,
            "target_platform": a.target_platform,
            "speed": a.speed,
            "evacuating": a.evacuating
        } for a in self.agents]
        return pd.DataFrame(data)

    def get_density_matrix(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (X_grid, Y_grid, Density_Z) for Plotly contour/heatmap overlay."""
        x_edges = np.linspace(0, STATION_WIDTH, self.grid_nx)
        y_edges = np.linspace(0, STATION_HEIGHT, self.grid_ny)

        grid_counts = np.zeros((self.grid_ny, self.grid_nx), dtype=float)
        for a in self.agents:
            gx = int(np.clip(a.x / self.dx, 0, self.grid_nx - 1))
            gy = int(np.clip(a.y / self.dy, 0, self.grid_ny - 1))
            grid_counts[gy, gx] += 1.0

        cell_area_m2 = self.dx * self.dy
        density_matrix = grid_counts / max(1.0, cell_area_m2)

        # 3x3 Gaussian-like spatial smoothing
        kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=float) / 16.0
        smoothed = np.copy(density_matrix)
        for r in range(1, self.grid_ny - 1):
            for c in range(1, self.grid_nx - 1):
                smoothed[r, c] = np.sum(density_matrix[r-1:r+2, c-1:c+2] * kernel)

        return x_edges, y_edges, smoothed
