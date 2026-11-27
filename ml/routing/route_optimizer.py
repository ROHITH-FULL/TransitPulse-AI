"""
TransitPulse AI - Intelligent Route Optimization Engine
Multi-objective transit graph routing utilizing NetworkX for:
1. Shortest Travel Time (Dijkstra)
2. Least Crowded (Congestion-Penalized Flow)
3. Balanced Comfort & Efficiency
Incorporates line transfers, platform headways, accessibility features, and carbon savings.
"""

from typing import Dict, Any, List, Optional, Tuple
import networkx as nx

# Stations metadata for routing
NETWORK_STATIONS = {
    "STN_001": {
        "name": "Central Interchange",
        "lines": ["Blue Line", "Red Line", "Airport Express"],
        "zone": "Central",
        "accessibility": "Full (Elevators to All Platforms, Tactile Paving)",
        "lat": 12.9716, "lon": 77.5946
    },
    "STN_002": {
        "name": "Tech Park",
        "lines": ["Blue Line"],
        "zone": "East",
        "accessibility": "Full (Ramps, Elevators, Wide Gates)",
        "lat": 12.9850, "lon": 77.6350
    },
    "STN_003": {
        "name": "University Road",
        "lines": ["Blue Line"],
        "zone": "East Outer",
        "accessibility": "Partial (Stair Lifts, Standard Elevators)",
        "lat": 13.0010, "lon": 77.6750
    },
    "STN_004": {
        "name": "City Market",
        "lines": ["Red Line"],
        "zone": "South",
        "accessibility": "Full (Escalators, Priority Elevators)",
        "lat": 12.9550, "lon": 77.5800
    },
    "STN_005": {
        "name": "Riverfront",
        "lines": ["Red Line"],
        "zone": "North",
        "accessibility": "Full (Level Boarding, Dual Elevators)",
        "lat": 12.9920, "lon": 77.5980
    },
    "STN_006": {
        "name": "Airport Terminal",
        "lines": ["Airport Express"],
        "zone": "North Outer",
        "accessibility": "Full (Baggage Check-In, Level Boarding, Express Elevators)",
        "lat": 13.1986, "lon": 77.7066
    }
}

# Physical Track Connections: (u, v, line_name, travel_time_min, distance_km)
NETWORK_EDGES = [
    # Blue Line (East-West Trunk)
    ("STN_001", "STN_002", "Blue Line", 5.0, 4.2),
    ("STN_002", "STN_003", "Blue Line", 4.5, 3.8),
    # Red Line (North-South Dense)
    ("STN_004", "STN_001", "Red Line", 6.0, 4.8),
    ("STN_001", "STN_005", "Red Line", 5.0, 3.9),
    # Airport Express Line
    ("STN_001", "STN_006", "Airport Express", 12.0, 24.5)
]

TRANSFER_PENALTY_MINUTES = 3.5  # Transfer walking & dwell interval at STN_001
CO2_GRAMS_SAVED_PER_PASSENGER_KM = 142.0  # vs private gasoline vehicle average


class TransitRouteOptimizer:
    """Intelligent multi-objective transit routing engine."""

    def __init__(self):
        self.graph = nx.Graph()
        self._build_network_graph()

    def _build_network_graph(self):
        """Constructs NetworkX undirected graph with station nodes and track edges."""
        self.graph.clear()
        for sid, meta in NETWORK_STATIONS.items():
            self.graph.add_node(sid, **meta)

        for u, v, line, travel_time, dist in NETWORK_EDGES:
            self.graph.add_edge(
                u, v,
                line=line,
                base_time_min=travel_time,
                distance_km=dist
            )

    def find_route(
        self,
        origin: str,
        destination: str,
        routing_preference: str = "fastest",
        occupancies: Optional[Dict[str, float]] = None
    ) -> Dict[str, Any]:
        """
        Finds optimal route between origin and destination stations.
        Preferences:
        - 'fastest': Shortest total journey time
        - 'least_crowded': Heavily penalizes crowded concourses and platforms
        - 'balanced': Optimal trade-off between travel time and crowd comfort
        """
        if origin not in self.graph or destination not in self.graph:
            return {"error": f"Invalid origin '{origin}' or destination '{destination}'."}

        if origin == destination:
            return {
                "origin": origin,
                "destination": destination,
                "path": [origin],
                "legs": [],
                "total_time_min": 0.0,
                "distance_km": 0.0,
                "transfers": 0,
                "comfort_score": 100.0,
                "co2_saved_grams": 0.0,
                "notes": "Origin and destination are identical."
            }

        occ_map = occupancies or {sid: 45.0 for sid in NETWORK_STATIONS}

        # Dynamic Edge Weight Function
        def weight_func(u, v, d):
            base_t = d["base_time_min"]
            occ_u = occ_map.get(u, 50.0) / 100.0
            occ_v = occ_map.get(v, 50.0) / 100.0
            avg_occ = (occ_u + occ_v) / 2.0

            if routing_preference == "fastest":
                return base_t
            elif routing_preference == "least_crowded":
                # Exponential congestion penalty: w = t * (1.0 + 3.0 * occ^2)
                return base_t * (1.0 + 3.0 * (avg_occ ** 2))
            else:  # balanced
                # Linear compromise: w = 0.7 * t + 0.3 * (t * (1.0 + 1.5 * occ))
                return (0.7 * base_t) + (0.3 * base_t * (1.0 + 1.5 * avg_occ))

        # Solve path
        try:
            path = nx.shortest_path(self.graph, source=origin, target=destination, weight=weight_func)
        except nx.NetworkXNoPath:
            return {"error": f"No continuous rail path found between {origin} and {destination}."}

        # Extract journey legs, transfers, and metrics
        legs = []
        total_time = 0.0
        total_dist = 0.0
        transfers = 0
        last_line = None
        leg_comforts = []

        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            edge_data = self.graph.get_edge_data(u, v)
            line = edge_data["line"]
            t_min = edge_data["base_time_min"]
            d_km = edge_data["distance_km"]

            # Transfer penalty if line changed
            if last_line is not None and line != last_line:
                transfers += 1
                total_time += TRANSFER_PENALTY_MINUTES

            last_line = line
            total_time += t_min
            total_dist += d_km

            occ_u = occ_map.get(u, 50.0)
            occ_v = occ_map.get(v, 50.0)
            leg_occ = (occ_u + occ_v) / 2.0
            # Comfort: 100 minus occupancy percentage
            leg_comfort = max(10.0, 100.0 - leg_occ)
            leg_comforts.append(leg_comfort)

            legs.append({
                "from_station": u,
                "from_name": NETWORK_STATIONS[u]["name"],
                "to_station": v,
                "to_name": NETWORK_STATIONS[v]["name"],
                "line": line,
                "travel_time_min": t_min,
                "distance_km": d_km,
                "crowd_occupancy_pct": round(leg_occ, 1),
                "comfort_tier": "High Comfort" if leg_occ < 60 else ("Moderate Crowd" if leg_occ < 80 else "Packed Platform")
            })

        avg_comfort = round(sum(leg_comforts) / max(1, len(leg_comforts)), 1)
        co2_saved = round(total_dist * CO2_GRAMS_SAVED_PER_PASSENGER_KM, 1)

        # Accessibility summary along journey
        accessibility_notes = [
            f"{NETWORK_STATIONS[sid]['name']}: {NETWORK_STATIONS[sid]['accessibility']}"
            for sid in path
        ]

        return {
            "origin": origin,
            "origin_name": NETWORK_STATIONS[origin]["name"],
            "destination": destination,
            "destination_name": NETWORK_STATIONS[destination]["name"],
            "routing_preference": routing_preference,
            "path": path,
            "legs": legs,
            "total_time_min": round(total_time, 1),
            "distance_km": round(total_dist, 1),
            "transfers": transfers,
            "comfort_score": avg_comfort,
            "co2_saved_grams": co2_saved,
            "accessibility_notes": accessibility_notes,
            "is_direct": transfers == 0
        }


# Singleton router instance
_route_optimizer_instance = None


def get_route_optimizer() -> TransitRouteOptimizer:
    global _route_optimizer_instance
    if _route_optimizer_instance is None:
        _route_optimizer_instance = TransitRouteOptimizer()
    return _route_optimizer_instance
