"""
TransitPulse AI - 2D Virtual Metro Station Digital Twin Simulation Engine
Simulates passenger kinematics, concourse bottlenecks, bi-directional platform flows,
dynamic density heatmaps, and emergency evacuation drills with explicit physical proxies.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime


# Station Layout Constants (meters)
STATION_WIDTH = 140.0
STATION_HEIGHT = 80.0

ZONES_METADATA = {
    "ENTRANCE_STREET": {"x_range": (0.0, 22.0), "y_range": (30.0, 50.0), "label": "Street Concourse"},
    "INBOUND_GATES": {"x_range": (24.0, 28.0), "y_range": (38.0, 52.0), "label": "Turnstiles (Entry)"},
    "OUTBOUND_GATES": {"x_range": (24.0, 28.0), "y_range": (18.0, 32.0), "label": "Turnstiles (Exit)"},
    "MAIN_CONCOURSE": {"x_range": (30.0, 70.0), "y_range": (15.0, 65.0), "label": "Central Concourse"},
    "TICKETING_AREA": {"x_range": (34.0, 48.0), "y_range": (52.0, 63.0), "label": "Ticket Machines"},
    "ESCALATOR_P1": {"x_range": (72.0, 85.0), "y_range": (48.0, 58.0), "label": "Escalator to P1"},
    "ESCALATOR_P2": {"x_range": (72.0, 85.0), "y_range": (22.0, 32.0), "label": "Escalator to P2"},
    "PLATFORM_1": {"x_range": (88.0, 138.0), "y_range": (46.0, 68.0), "label": "Platform 1 (Northbound)"},
    "PLATFORM_2": {"x_range": (88.0, 138.0), "y_range": (12.0, 34.0), "label": "Platform 2 (Southbound)"},
    "TRACK_1": {"x_range": (88.0, 138.0), "y_range": (69.0, 75.0), "label": "Track 1"},
    "TRACK_2": {"x_range": (88.0, 138.0), "y_range": (5.0, 11.0), "label": "Track 2"}
}

EMERGENCY_EXITS = [
    {"id": "EX_1", "x": 2.0, "y": 40.0, "name": "Street Main Exit West", "width_m": 3.0},
    {"id": "EX_2", "x": 50.0, "y": 78.0, "name": "Concourse North Exit", "width_m": 2.5},
    {"id": "EX_3", "x": 138.0, "y": 57.0, "name": "Platform 1 Emergency Stair East", "width_m": 2.0},
    {"id": "EX_4", "x": 138.0, "y": 23.0, "name": "Platform 2 Emergency Stair East", "width_m": 2.0}
]


class PassengerAgent:
    """Represents an individual commuter moving through the virtual metro station."""

    def __init__(
        self,
        agent_id: int,
        x: float,
        y: float,
        target_platform: str = "PLATFORM_1",
        is_alighting: bool = False,
        speed: float = 1.2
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

        if is_alighting:
            self.state = "ALIGHTING"
            self.waypoints = [
                (78.0, 53.0 if target_platform == "PLATFORM_1" else 27.0),
                (50.0, 25.0),
                (26.0, 25.0),  # Exit turnstiles
                (5.0, 40.0)    # Street exit
            ]
        else:
            self.state = "ENTERING"
            escalator_target = (78.0, 53.0) if target_platform == "PLATFORM_1" else (78.0, 27.0)
            plat_target = (112.0, 57.0) if target_platform == "PLATFORM_1" else (112.0, 23.0)
            self.waypoints = [
                (26.0, 45.0),  # Inbound turnstiles
                (50.0, 45.0),  # Concourse
                escalator_target,
                plat_target
            ]

        self.current_wp_idx = 0


class StationDigitalTwinSimulation:
    """
    Microscopic agent-based and spatial density simulation of a transit station.
    """

    def __init__(self, station_id: str = "STN_001", station_capacity: int = 1800, seed: int = 42):
        self.station_id = station_id
        self.capacity = max(100, station_capacity)
        self.rng = np.random.default_rng(seed)
        self.agents: List[PassengerAgent] = []
        self.step_count = 0
        self.evacuation_mode = False
        self.evacuation_start_step = None
        self.evacuated_count = 0
        self.evacuation_clearance_time_sec = None

        # Grid configuration for heatmaps
        self.grid_nx = 35
        self.grid_ny = 20
        self.dx = STATION_WIDTH / self.grid_nx
        self.dy = STATION_HEIGHT / self.grid_ny

        # Initialize with steady-state population (~50% occupancy proxy)
        self.reset()

    def reset(self, initial_passenger_count: Optional[int] = None):
        """Resets simulation to initial station load."""
        self.agents.clear()
        self.step_count = 0
        self.evacuation_mode = False
        self.evacuation_start_step = None
        self.evacuated_count = 0
        self.evacuation_clearance_time_sec = None

        target_pop = initial_passenger_count if initial_passenger_count is not None else int(self.capacity * 0.45)
        # Cap simulated active agents for smooth interactive rendering
        sim_agents_count = min(320, max(40, target_pop // 4))

        for i in range(sim_agents_count):
            plat = "PLATFORM_1" if self.rng.random() < 0.52 else "PLATFORM_2"
            # Distribute across concourse and platforms
            loc_choice = self.rng.random()
            if loc_choice < 0.25:
                # Street / Gates
                x = self.rng.uniform(5.0, 30.0)
                y = self.rng.uniform(35.0, 55.0)
            elif loc_choice < 0.55:
                # Concourse
                x = self.rng.uniform(32.0, 70.0)
                y = self.rng.uniform(20.0, 60.0)
            else:
                # Platforms
                if plat == "PLATFORM_1":
                    x = self.rng.uniform(90.0, 135.0)
                    y = self.rng.uniform(48.0, 66.0)
                else:
                    x = self.rng.uniform(90.0, 135.0)
                    y = self.rng.uniform(14.0, 32.0)

            speed = self.rng.uniform(0.9, 1.4)
            agent = PassengerAgent(agent_id=i, x=x, y=y, target_platform=plat, speed=speed)
            self.agents.append(agent)

    def trigger_evacuation(self):
        """Activates emergency evacuation protocol."""
        self.evacuation_mode = True
        self.evacuation_start_step = self.step_count
        self.evacuated_count = 0

        # Reroute every agent towards the nearest emergency exit
        for a in self.agents:
            a.evacuating = True
            # Find nearest exit
            best_ex = min(
                EMERGENCY_EXITS,
                key=lambda ex: (ex["x"] - a.x) ** 2 + (ex["y"] - a.y) ** 2
            )
            a.waypoints = [(best_ex["x"], best_ex["y"])]
            a.current_wp_idx = 0
            a.speed = a.base_speed * 1.25  # Panic / urgency speedup

    def step(self, spawn_multiplier: float = 1.0) -> Dict[str, Any]:
        """Advances the simulation by 1 discrete time step (approx 1.5 seconds real-time)."""
        self.step_count += 1
        active_agents = []

        # 1. Update existing agents
        for a in self.agents:
            if a.current_wp_idx < len(a.waypoints):
                target_x, target_y = a.waypoints[a.current_wp_idx]
                dx = target_x - a.x
                dy = target_y - a.y
                dist = np.hypot(dx, dy)

                if dist < 2.5:
                    a.current_wp_idx += 1
                    if a.current_wp_idx >= len(a.waypoints):
                        if a.evacuating:
                            self.evacuated_count += 1
                            continue  # Evacuated off station grounds
                        elif a.is_alighting:
                            continue  # Left station
                        else:
                            # Reached platform waiting area
                            a.state = "PLATFORM_WAIT"
                else:
                    # Move with slight stochastic dispersion
                    move_dist = min(dist, a.speed * 1.5)
                    angle = np.arctan2(dy, dx) + self.rng.normal(0, 0.08)
                    a.x += np.cos(angle) * move_dist
                    a.y += np.sin(angle) * move_dist
                    # Clamp to station bounds
                    a.x = np.clip(a.x, 2.0, 138.0)
                    a.y = np.clip(a.y, 6.0, 74.0)

                active_agents.append(a)
            elif a.state == "PLATFORM_WAIT" and not a.evacuating:
                # Wander slightly on platform
                a.x += self.rng.normal(0, 0.15)
                a.y += self.rng.normal(0, 0.15)
                if a.target_platform == "PLATFORM_1":
                    a.x = np.clip(a.x, 90.0, 136.0)
                    a.y = np.clip(a.y, 48.0, 66.0)
                else:
                    a.x = np.clip(a.x, 90.0, 136.0)
                    a.y = np.clip(a.y, 14.0, 32.0)

                # Periodic train arrival: 8% chance per step to clear waiting passengers
                if self.rng.random() < 0.08:
                    continue  # Boarded train
                active_agents.append(a)

        self.agents = active_agents

        # 2. Spawn new agents (if not in evacuation)
        if not self.evacuation_mode and len(self.agents) < 350:
            spawn_prob = 0.65 * spawn_multiplier
            if self.rng.random() < spawn_prob:
                plat = "PLATFORM_1" if self.rng.random() < 0.52 else "PLATFORM_2"
                new_a = PassengerAgent(
                    agent_id=self.step_count * 100 + len(self.agents),
                    x=self.rng.uniform(2.0, 10.0),
                    y=self.rng.uniform(38.0, 50.0),
                    target_platform=plat,
                    speed=self.rng.uniform(0.9, 1.35)
                )
                self.agents.append(new_a)

        # 3. Check evacuation completion
        if self.evacuation_mode and len(self.agents) == 0 and self.evacuation_clearance_time_sec is None:
            elapsed_steps = self.step_count - self.evacuation_start_step
            self.evacuation_clearance_time_sec = round(elapsed_steps * 1.5, 1)

        return self.get_state_metrics()

    def get_state_metrics(self) -> Dict[str, Any]:
        """Calculates platform loads, bottlenecks, and density grid."""
        p1_count = sum(1 for a in self.agents if 88.0 <= a.x <= 138.0 and 46.0 <= a.y <= 68.0)
        p2_count = sum(1 for a in self.agents if 88.0 <= a.x <= 138.0 and 12.0 <= a.y <= 34.0)
        concourse_count = sum(1 for a in self.agents if 30.0 <= a.x <= 72.0 and 15.0 <= a.y <= 65.0)
        gates_count = sum(1 for a in self.agents if 20.0 <= a.x <= 30.0)

        # Compute 2D density grid
        grid_counts = np.zeros((self.grid_ny, self.grid_nx), dtype=float)
        for a in self.agents:
            gx = int(np.clip(a.x / self.dx, 0, self.grid_nx - 1))
            gy = int(np.clip(a.y / self.dy, 0, self.grid_ny - 1))
            grid_counts[gy, gx] += 1.0

        cell_area_m2 = self.dx * self.dy
        density_matrix = grid_counts / max(1.0, cell_area_m2)

        # Identify top hotspots
        hotspots = []
        if len(self.agents) > 0:
            flat_indices = np.argsort(density_matrix.ravel())[::-1][:3]
            for idx in flat_indices:
                val = float(density_matrix.ravel()[idx])
                if val >= 0.08:  # Meaningful concentration
                    gy, gx = divmod(idx, self.grid_nx)
                    center_x = (gx + 0.5) * self.dx
                    center_y = (gy + 0.5) * self.dy

                    # Label zone
                    loc_label = "Concourse"
                    if center_x >= 88.0:
                        loc_label = "Platform 1 Edge" if center_y >= 40.0 else "Platform 2 Edge"
                    elif center_x >= 70.0:
                        loc_label = "Escalator Throat"
                    elif center_x <= 30.0:
                        loc_label = "Turnstile Ingress"

                    hotspots.append({
                        "x": round(center_x, 1),
                        "y": round(center_y, 1),
                        "density": round(val, 2),
                        "location": loc_label,
                        "risk": "Critical" if val >= 0.25 else ("High" if val >= 0.15 else "Moderate")
                    })

        return {
            "total_active_agents": len(self.agents),
            "platform_1_count": p1_count,
            "platform_2_count": p2_count,
            "concourse_count": concourse_count,
            "gates_count": gates_count,
            "evacuation_mode": self.evacuation_mode,
            "evacuated_count": self.evacuated_count,
            "evacuation_clearance_time_sec": self.evacuation_clearance_time_sec,
            "hotspots": hotspots,
            "step": self.step_count
        }

    def get_agent_positions(self) -> pd.DataFrame:
        """Returns DataFrame of active agents for visualization."""
        if not self.agents:
            return pd.DataFrame(columns=["x", "y", "state", "target_platform", "speed"])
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
        metrics = self.get_state_metrics()

        grid_counts = np.zeros((self.grid_ny, self.grid_nx), dtype=float)
        for a in self.agents:
            gx = int(np.clip(a.x / self.dx, 0, self.grid_nx - 1))
            gy = int(np.clip(a.y / self.dy, 0, self.grid_ny - 1))
            grid_counts[gy, gx] += 1.0

        # Simple 3x3 smoothing
        kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=float) / 16.0
        smoothed = np.copy(grid_counts)
        for r in range(1, self.grid_ny - 1):
            for c in range(1, self.grid_nx - 1):
                smoothed[r, c] = np.sum(grid_counts[r-1:r+2, c-1:c+2] * kernel)

        return x_edges, y_edges, smoothed
