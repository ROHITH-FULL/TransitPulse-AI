"""
TransitPulse - Zone-Level Spatial Intelligence & Microscopic Station Geometry Model
Configurable multi-zone spatial representations for all 6 network stations (STN_001 to STN_006).
Provides:
- Exact usable floor area, design capacity, and bounding coordinates per zone.
- Microscopic passenger flow distribution ensuring strict conservation (Delta == 0).
- Fruin Level-of-Service (LoS) classification for circulation, standing, and queueing.
- Multi-factor interpretable crowd risk scoring (0-100) across 5 standardized categories:
  LOW, MODERATE, ELEVATED, HIGH, CRITICAL.
- Transparent factor contribution breakdowns and Time-to-Threshold (TTTC) estimation.
- Explicit simulation provenance disclaimers (not certified physical survey standards).
"""

from typing import Dict, Any, List, Tuple, Optional
import math
import numpy as np

# Fruin Pedestrian Level of Service (LoS) Standards (John J. Fruin, 1971 & TCQSM)
FRUIN_CIRCULATION_THRESHOLDS = {
    "LoS A": {"max_density": 0.31, "label": "Free Flow", "color": "#10B981"},
    "LoS B": {"max_density": 0.43, "label": "Comfortable Circulation", "color": "#10B981"},
    "LoS C": {"max_density": 0.72, "label": "Normal Flow", "color": "#F59E0B"},
    "LoS D": {"max_density": 1.08, "label": "Restricted Flow", "color": "#F97316"},
    "LoS E": {"max_density": 2.17, "label": "Severe Queueing", "color": "#EF4444"},
    "LoS F": {"max_density": 99.0, "label": "Crush Density", "color": "#991B1B"}
}

FRUIN_PLATFORM_THRESHOLDS = {
    "LoS A": {"max_density": 0.80, "label": "Comfortable Standing", "color": "#10B981"},
    "LoS B": {"max_density": 1.20, "label": "Moderate Standing", "color": "#10B981"},
    "LoS C": {"max_density": 1.80, "label": "Constrained Standing", "color": "#F59E0B"},
    "LoS D": {"max_density": 2.50, "label": "Heavy Queueing", "color": "#F97316"},
    "LoS E": {"max_density": 3.50, "label": "Extreme Congestion", "color": "#EF4444"},
    "LoS F": {"max_density": 99.0, "label": "Crush Hazard", "color": "#991B1B"}
}

# Standardized 5-Tier Experimental Risk Categories
RISK_CATEGORIES = {
    "LOW": {"min": 0.0, "max": 20.0, "color": "#10B981", "action": "Routine Operational Monitoring"},
    "MODERATE": {"min": 20.1, "max": 40.0, "color": "#3B82F6", "action": "Active Headway & Flow Surveillance"},
    "ELEVATED": {"min": 40.1, "max": 60.0, "color": "#F59E0B", "action": "Advisory Staff Standby & Inflow Throttling"},
    "HIGH": {"min": 60.1, "max": 80.0, "color": "#F97316", "action": "Preemptive Reserve Dispatch & Gate Metering"},
    "CRITICAL": {"min": 80.1, "max": 100.0, "color": "#EF4444", "action": "Immediate Emergency Crowd Diversion & Station Holding"}
}

# Default scoring weights (sum = 1.0)
DEFAULT_RISK_WEIGHTS = {
    "w_density": 0.35,        # Fruin density relative to critical crush threshold
    "w_growth": 0.20,         # Rate of crowd accumulation (drho/dt)
    "w_capacity": 0.20,       # Instantaneous capacity utilization (pax / cap)
    "w_time_threshold": 0.15, # Inverted time remaining before threshold crossing (TTTC)
    "w_uncertainty": 0.10     # Forecast spread / variance from conformal quantiles
}

SIMULATION_DISCLAIMER = (
    "EXPERIMENTAL SIMULATION INDICATOR: Zone boundaries, usable areas, and risk indices are "
    "stylized simulation models designed for operational foresight and reinforcement learning. "
    "They do not constitute a certified architectural survey or statutory building code egress audit."
)

# Canonical 6 Station Spatial Zone Configurations
STATION_SPATIAL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "STN_001": {
        "station_id": "STN_001",
        "name": "Central Interchange",
        "station_type": "Dual-Level Grand Interchange",
        "total_nominal_capacity": 2500,
        "usable_floor_area_m2": 5280.0,
        "zones": {
            "PLATFORM_1": {
                "zone_id": "PLATFORM_1",
                "label": "Platform 1 (Northbound Blue Line)",
                "zone_type": "platform",
                "usable_area_m2": 1100.0,
                "nominal_capacity": 900,
                "x_range": (88.0, 138.0),
                "y_range": (46.0, 68.0),
                "z_level": -1,
                "critical_density": 3.0,
                "flow_weight": 0.32
            },
            "PLATFORM_2": {
                "zone_id": "PLATFORM_2",
                "label": "Platform 2 (Southbound Blue Line)",
                "zone_type": "platform",
                "usable_area_m2": 1100.0,
                "nominal_capacity": 900,
                "x_range": (88.0, 138.0),
                "y_range": (12.0, 34.0),
                "z_level": -1,
                "critical_density": 3.0,
                "flow_weight": 0.28
            },
            "MAIN_CONCOURSE": {
                "zone_id": "MAIN_CONCOURSE",
                "label": "Grand Central Concourse",
                "zone_type": "circulation",
                "usable_area_m2": 1872.0,
                "nominal_capacity": 1200,
                "x_range": (31.0, 70.0),
                "y_range": (16.0, 64.0),
                "z_level": 0,
                "critical_density": 2.0,
                "flow_weight": 0.18
            },
            "INTERCHANGE_CORRIDOR": {
                "zone_id": "INTERCHANGE_CORRIDOR",
                "label": "Transfer Walkway (Red-Blue Link)",
                "zone_type": "circulation",
                "usable_area_m2": 420.0,
                "nominal_capacity": 350,
                "x_range": (45.0, 65.0),
                "y_range": (65.0, 78.0),
                "z_level": 0,
                "critical_density": 1.8,
                "flow_weight": 0.08
            },
            "ENTRY_GATES": {
                "zone_id": "ENTRY_GATES",
                "label": "Main Inbound Turnstiles (8 Speed Gates)",
                "zone_type": "gate",
                "usable_area_m2": 80.0,
                "nominal_capacity": 160,
                "x_range": (25.0, 29.0),
                "y_range": (40.0, 56.0),
                "z_level": 0,
                "critical_density": 1.8,
                "flow_weight": 0.04
            },
            "EXIT_GATES": {
                "zone_id": "EXIT_GATES",
                "label": "Outbound Turnstile Array (Exit Only)",
                "zone_type": "gate",
                "usable_area_m2": 68.0,
                "nominal_capacity": 140,
                "x_range": (25.0, 29.0),
                "y_range": (24.0, 38.0),
                "z_level": 0,
                "critical_density": 1.8,
                "flow_weight": 0.03
            },
            "ESCALATORS": {
                "zone_id": "ESCALATORS",
                "label": "Platform 1 & 2 Escalator Banks",
                "zone_type": "vertical_transit",
                "usable_area_m2": 280.0,
                "nominal_capacity": 220,
                "x_range": (72.0, 86.0),
                "y_range": (22.0, 58.0),
                "z_level": 0,
                "critical_density": 1.5,
                "flow_weight": 0.04
            },
            "STAIRCASES": {
                "zone_id": "STAIRCASES",
                "label": "Emergency & High-Volume Stairwells",
                "zone_type": "vertical_transit",
                "usable_area_m2": 180.0,
                "nominal_capacity": 150,
                "x_range": (72.0, 84.0),
                "y_range": (6.0, 18.0),
                "z_level": 0,
                "critical_density": 1.5,
                "flow_weight": 0.02
            },
            "TICKETING_AREA": {
                "zone_id": "TICKETING_AREA",
                "label": "Smart Card Top-up & Ticket Vending Hall",
                "zone_type": "amenity",
                "usable_area_m2": 180.0,
                "nominal_capacity": 120,
                "x_range": (6.0, 22.0),
                "y_range": (26.0, 42.0),
                "z_level": 0,
                "critical_density": 1.2,
                "flow_weight": 0.01
            }
        }
    },
    "STN_002": {
        "station_id": "STN_002",
        "name": "Tech Park",
        "station_type": "Elevated Rapid Commuter Hub",
        "total_nominal_capacity": 1800,
        "usable_floor_area_m2": 4120.0,
        "zones": {
            "PLATFORM_1": {
                "zone_id": "PLATFORM_1",
                "label": "Platform 1 (Inbound Side Platform)",
                "zone_type": "platform",
                "usable_area_m2": 950.0,
                "nominal_capacity": 700,
                "x_range": (88.0, 136.0),
                "y_range": (48.0, 68.0),
                "z_level": 1,
                "critical_density": 2.8,
                "flow_weight": 0.35
            },
            "PLATFORM_2": {
                "zone_id": "PLATFORM_2",
                "label": "Platform 2 (Outbound Side Platform)",
                "zone_type": "platform",
                "usable_area_m2": 950.0,
                "nominal_capacity": 700,
                "x_range": (88.0, 136.0),
                "y_range": (12.0, 32.0),
                "z_level": 1,
                "critical_density": 2.8,
                "flow_weight": 0.25
            },
            "MAIN_CONCOURSE": {
                "zone_id": "MAIN_CONCOURSE",
                "label": "Elevated Sky Concourse",
                "zone_type": "circulation",
                "usable_area_m2": 1420.0,
                "nominal_capacity": 850,
                "x_range": (30.0, 68.0),
                "y_range": (18.0, 62.0),
                "z_level": 0,
                "critical_density": 2.0,
                "flow_weight": 0.22
            },
            "ENTRY_GATES": {
                "zone_id": "ENTRY_GATES",
                "label": "Entry Turnstile Bank (6 Gates)",
                "zone_type": "gate",
                "usable_area_m2": 60.0,
                "nominal_capacity": 120,
                "x_range": (24.0, 28.0),
                "y_range": (42.0, 56.0),
                "z_level": 0,
                "critical_density": 1.8,
                "flow_weight": 0.05
            },
            "EXIT_GATES": {
                "zone_id": "EXIT_GATES",
                "label": "Exit Speed Gates (4 Gates)",
                "zone_type": "gate",
                "usable_area_m2": 50.0,
                "nominal_capacity": 100,
                "x_range": (24.0, 28.0),
                "y_range": (24.0, 36.0),
                "z_level": 0,
                "critical_density": 1.8,
                "flow_weight": 0.04
            },
            "ESCALATORS": {
                "zone_id": "ESCALATORS",
                "label": "Dual Escalators to Platforms",
                "zone_type": "vertical_transit",
                "usable_area_m2": 210.0,
                "nominal_capacity": 180,
                "x_range": (70.0, 84.0),
                "y_range": (24.0, 56.0),
                "z_level": 0,
                "critical_density": 1.5,
                "flow_weight": 0.05
            },
            "STAIRCASES": {
                "zone_id": "STAIRCASES",
                "label": "West Egress Stairs",
                "zone_type": "vertical_transit",
                "usable_area_m2": 140.0,
                "nominal_capacity": 110,
                "x_range": (70.0, 82.0),
                "y_range": (8.0, 20.0),
                "z_level": 0,
                "critical_density": 1.5,
                "flow_weight": 0.02
            },
            "TICKETING_AREA": {
                "zone_id": "TICKETING_AREA",
                "label": "Tech Corridor Automated Kiosks",
                "zone_type": "amenity",
                "usable_area_m2": 140.0,
                "nominal_capacity": 90,
                "x_range": (8.0, 22.0),
                "y_range": (28.0, 42.0),
                "z_level": 0,
                "critical_density": 1.2,
                "flow_weight": 0.02
            },
            "INTERCHANGE_CORRIDOR": {
                "zone_id": "INTERCHANGE_CORRIDOR",
                "label": "Direct Skybridge to IT Campus",
                "zone_type": "circulation",
                "usable_area_m2": 200.0,
                "nominal_capacity": 160,
                "x_range": (46.0, 66.0),
                "y_range": (64.0, 76.0),
                "z_level": 0,
                "critical_density": 1.6,
                "flow_weight": 0.0
            }
        }
    },
    "STN_003": {
        "station_id": "STN_003",
        "name": "City Market",
        "station_type": "Surface Terminus Plaza",
        "total_nominal_capacity": 2200,
        "usable_floor_area_m2": 4950.0,
        "zones": {
            "PLATFORM_1": {
                "zone_id": "PLATFORM_1",
                "label": "Platform 1 (Bay Track A Terminus)",
                "zone_type": "platform",
                "usable_area_m2": 1150.0,
                "nominal_capacity": 850,
                "x_range": (88.0, 138.0),
                "y_range": (46.0, 68.0),
                "z_level": 0,
                "critical_density": 2.8,
                "flow_weight": 0.36
            },
            "PLATFORM_2": {
                "zone_id": "PLATFORM_2",
                "label": "Platform 2 (Bay Track B Terminus)",
                "zone_type": "platform",
                "usable_area_m2": 1150.0,
                "nominal_capacity": 850,
                "x_range": (88.0, 138.0),
                "y_range": (12.0, 34.0),
                "z_level": 0,
                "critical_density": 2.8,
                "flow_weight": 0.24
            },
            "MAIN_CONCOURSE": {
                "zone_id": "MAIN_CONCOURSE",
                "label": "Market Central Terminal Hall",
                "zone_type": "circulation",
                "usable_area_m2": 1650.0,
                "nominal_capacity": 1050,
                "x_range": (30.0, 72.0),
                "y_range": (14.0, 66.0),
                "z_level": 0,
                "critical_density": 2.0,
                "flow_weight": 0.20
            },
            "ENTRY_GATES": {
                "zone_id": "ENTRY_GATES",
                "label": "Plaza Entry Barrier (10 Turnstiles)",
                "zone_type": "gate",
                "usable_area_m2": 100.0,
                "nominal_capacity": 220,
                "x_range": (22.0, 28.0),
                "y_range": (38.0, 60.0),
                "z_level": 0,
                "critical_density": 1.8,
                "flow_weight": 0.06
            },
            "EXIT_GATES": {
                "zone_id": "EXIT_GATES",
                "label": "Plaza Exit Turnstiles (6 Gates)",
                "zone_type": "gate",
                "usable_area_m2": 80.0,
                "nominal_capacity": 160,
                "x_range": (22.0, 28.0),
                "y_range": (18.0, 34.0),
                "z_level": 0,
                "critical_density": 1.8,
                "flow_weight": 0.05
            },
            "ESCALATORS": {
                "zone_id": "ESCALATORS",
                "label": "Platform Access Rampways",
                "zone_type": "vertical_transit",
                "usable_area_m2": 180.0,
                "nominal_capacity": 140,
                "x_range": (74.0, 86.0),
                "y_range": (26.0, 54.0),
                "z_level": 0,
                "critical_density": 1.5,
                "flow_weight": 0.03
            },
            "STAIRCASES": {
                "zone_id": "STAIRCASES",
                "label": "Side Egress Passages",
                "zone_type": "vertical_transit",
                "usable_area_m2": 120.0,
                "nominal_capacity": 90,
                "x_range": (74.0, 86.0),
                "y_range": (8.0, 18.0),
                "z_level": 0,
                "critical_density": 1.5,
                "flow_weight": 0.02
            },
            "TICKETING_AREA": {
                "zone_id": "TICKETING_AREA",
                "label": "Historic Market Booking Office",
                "zone_type": "amenity",
                "usable_area_m2": 220.0,
                "nominal_capacity": 150,
                "x_range": (6.0, 20.0),
                "y_range": (24.0, 46.0),
                "z_level": 0,
                "critical_density": 1.2,
                "flow_weight": 0.02
            },
            "INTERCHANGE_CORRIDOR": {
                "zone_id": "INTERCHANGE_CORRIDOR",
                "label": "Street Plaza Overflow Promenade",
                "zone_type": "circulation",
                "usable_area_m2": 300.0,
                "nominal_capacity": 250,
                "x_range": (35.0, 65.0),
                "y_range": (68.0, 78.0),
                "z_level": 0,
                "critical_density": 1.6,
                "flow_weight": 0.02
            }
        }
    },
    "STN_004": {
        "station_id": "STN_004",
        "name": "University Road",
        "station_type": "Deep Underground Island Station",
        "total_nominal_capacity": 1600,
        "usable_floor_area_m2": 3720.0,
        "zones": {
            "PLATFORM_1": {
                "zone_id": "PLATFORM_1",
                "label": "Platform Island (Northbound Trackside)",
                "zone_type": "platform",
                "usable_area_m2": 800.0,
                "nominal_capacity": 600,
                "x_range": (88.0, 136.0),
                "y_range": (42.0, 60.0),
                "z_level": -2,
                "critical_density": 3.0,
                "flow_weight": 0.32
            },
            "PLATFORM_2": {
                "zone_id": "PLATFORM_2",
                "label": "Platform Island (Southbound Trackside)",
                "zone_type": "platform",
                "usable_area_m2": 800.0,
                "nominal_capacity": 600,
                "x_range": (88.0, 136.0),
                "y_range": (20.0, 38.0),
                "z_level": -2,
                "critical_density": 3.0,
                "flow_weight": 0.28
            },
            "MAIN_CONCOURSE": {
                "zone_id": "MAIN_CONCOURSE",
                "label": "Subterranean Mezzanine",
                "zone_type": "circulation",
                "usable_area_m2": 1300.0,
                "nominal_capacity": 800,
                "x_range": (30.0, 68.0),
                "y_range": (18.0, 62.0),
                "z_level": -1,
                "critical_density": 2.0,
                "flow_weight": 0.22
            },
            "ENTRY_GATES": {
                "zone_id": "ENTRY_GATES",
                "label": "Campus Entry Turnstiles (4 Gates)",
                "zone_type": "gate",
                "usable_area_m2": 48.0,
                "nominal_capacity": 96,
                "x_range": (24.0, 28.0),
                "y_range": (42.0, 54.0),
                "z_level": -1,
                "critical_density": 1.8,
                "flow_weight": 0.05
            },
            "EXIT_GATES": {
                "zone_id": "EXIT_GATES",
                "label": "Campus Exit Gates (4 Gates)",
                "zone_type": "gate",
                "usable_area_m2": 44.0,
                "nominal_capacity": 88,
                "x_range": (24.0, 28.0),
                "y_range": (26.0, 38.0),
                "z_level": -1,
                "critical_density": 1.8,
                "flow_weight": 0.04
            },
            "ESCALATORS": {
                "zone_id": "ESCALATORS",
                "label": "Deep Shaft Escalator Shaft",
                "zone_type": "vertical_transit",
                "usable_area_m2": 260.0,
                "nominal_capacity": 200,
                "x_range": (70.0, 86.0),
                "y_range": (24.0, 56.0),
                "z_level": -1,
                "critical_density": 1.5,
                "flow_weight": 0.05
            },
            "STAIRCASES": {
                "zone_id": "STAIRCASES",
                "label": "Emergency Escape Core",
                "zone_type": "vertical_transit",
                "usable_area_m2": 150.0,
                "nominal_capacity": 120,
                "x_range": (70.0, 84.0),
                "y_range": (8.0, 20.0),
                "z_level": -1,
                "critical_density": 1.5,
                "flow_weight": 0.02
            },
            "TICKETING_AREA": {
                "zone_id": "TICKETING_AREA",
                "label": "Student Pass & Fare Kiosks",
                "zone_type": "amenity",
                "usable_area_m2": 120.0,
                "nominal_capacity": 80,
                "x_range": (8.0, 22.0),
                "y_range": (28.0, 42.0),
                "z_level": -1,
                "critical_density": 1.2,
                "flow_weight": 0.02
            },
            "INTERCHANGE_CORRIDOR": {
                "zone_id": "INTERCHANGE_CORRIDOR",
                "label": "Library Direct Subway Link",
                "zone_type": "circulation",
                "usable_area_m2": 198.0,
                "nominal_capacity": 140,
                "x_range": (44.0, 64.0),
                "y_range": (64.0, 76.0),
                "z_level": -1,
                "critical_density": 1.6,
                "flow_weight": 0.0
            }
        }
    },
    "STN_005": {
        "station_id": "STN_005",
        "name": "Airport Terminal",
        "station_type": "Airport Express Terminal",
        "total_nominal_capacity": 2000,
        "usable_floor_area_m2": 4820.0,
        "zones": {
            "PLATFORM_1": {
                "zone_id": "PLATFORM_1",
                "label": "Platform 1 (Airport Express Inbound)",
                "zone_type": "platform",
                "usable_area_m2": 1100.0,
                "nominal_capacity": 800,
                "x_range": (88.0, 138.0),
                "y_range": (46.0, 68.0),
                "z_level": 0,
                "critical_density": 2.5,
                "flow_weight": 0.32
            },
            "PLATFORM_2": {
                "zone_id": "PLATFORM_2",
                "label": "Platform 2 (Airport Express Outbound)",
                "zone_type": "platform",
                "usable_area_m2": 1100.0,
                "nominal_capacity": 800,
                "x_range": (88.0, 138.0),
                "y_range": (12.0, 34.0),
                "z_level": 0,
                "critical_density": 2.5,
                "flow_weight": 0.28
            },
            "MAIN_CONCOURSE": {
                "zone_id": "MAIN_CONCOURSE",
                "label": "Terminal Departure Hall",
                "zone_type": "circulation",
                "usable_area_m2": 1600.0,
                "nominal_capacity": 950,
                "x_range": (30.0, 70.0),
                "y_range": (16.0, 64.0),
                "z_level": 0,
                "critical_density": 1.8,
                "flow_weight": 0.18
            },
            "ENTRY_GATES": {
                "zone_id": "ENTRY_GATES",
                "label": "Wide Luggage Turnstiles (6 Gates)",
                "zone_type": "gate",
                "usable_area_m2": 80.0,
                "nominal_capacity": 140,
                "x_range": (24.0, 28.0),
                "y_range": (40.0, 56.0),
                "z_level": 0,
                "critical_density": 1.6,
                "flow_weight": 0.05
            },
            "EXIT_GATES": {
                "zone_id": "EXIT_GATES",
                "label": "Wide Luggage Exits (6 Gates)",
                "zone_type": "gate",
                "usable_area_m2": 80.0,
                "nominal_capacity": 140,
                "x_range": (24.0, 28.0),
                "y_range": (22.0, 38.0),
                "z_level": 0,
                "critical_density": 1.6,
                "flow_weight": 0.05
            },
            "ESCALATORS": {
                "zone_id": "ESCALATORS",
                "label": "Baggage-Friendly Travelators & Escalators",
                "zone_type": "vertical_transit",
                "usable_area_m2": 260.0,
                "nominal_capacity": 180,
                "x_range": (72.0, 86.0),
                "y_range": (24.0, 56.0),
                "z_level": 0,
                "critical_density": 1.4,
                "flow_weight": 0.04
            },
            "STAIRCASES": {
                "zone_id": "STAIRCASES",
                "label": "Terminal Emergency Stairs",
                "zone_type": "vertical_transit",
                "usable_area_m2": 140.0,
                "nominal_capacity": 100,
                "x_range": (72.0, 84.0),
                "y_range": (8.0, 18.0),
                "z_level": 0,
                "critical_density": 1.5,
                "flow_weight": 0.02
            },
            "TICKETING_AREA": {
                "zone_id": "TICKETING_AREA",
                "label": "Flight Check-In & Boarding Pass Kiosks",
                "zone_type": "amenity",
                "usable_area_m2": 240.0,
                "nominal_capacity": 150,
                "x_range": (6.0, 22.0),
                "y_range": (24.0, 48.0),
                "z_level": 0,
                "critical_density": 1.2,
                "flow_weight": 0.03
            },
            "INTERCHANGE_CORRIDOR": {
                "zone_id": "INTERCHANGE_CORRIDOR",
                "label": "Terminal 1 Skybridge Link",
                "zone_type": "circulation",
                "usable_area_m2": 220.0,
                "nominal_capacity": 160,
                "x_range": (45.0, 65.0),
                "y_range": (66.0, 78.0),
                "z_level": 0,
                "critical_density": 1.5,
                "flow_weight": 0.03
            }
        }
    },
    "STN_006": {
        "station_id": "STN_006",
        "name": "Riverfront",
        "station_type": "Linear Scenic Mezzanine",
        "total_nominal_capacity": 1700,
        "usable_floor_area_m2": 4020.0,
        "zones": {
            "PLATFORM_1": {
                "zone_id": "PLATFORM_1",
                "label": "Platform 1 (Riverside Track)",
                "zone_type": "platform",
                "usable_area_m2": 950.0,
                "nominal_capacity": 650,
                "x_range": (88.0, 136.0),
                "y_range": (48.0, 68.0),
                "z_level": 0,
                "critical_density": 2.8,
                "flow_weight": 0.33
            },
            "PLATFORM_2": {
                "zone_id": "PLATFORM_2",
                "label": "Platform 2 (Cityside Track)",
                "zone_type": "platform",
                "usable_area_m2": 950.0,
                "nominal_capacity": 650,
                "x_range": (88.0, 136.0),
                "y_range": (12.0, 32.0),
                "z_level": 0,
                "critical_density": 2.8,
                "flow_weight": 0.27
            },
            "MAIN_CONCOURSE": {
                "zone_id": "MAIN_CONCOURSE",
                "label": "River Promenade Concourse",
                "zone_type": "circulation",
                "usable_area_m2": 1380.0,
                "nominal_capacity": 800,
                "x_range": (30.0, 68.0),
                "y_range": (18.0, 62.0),
                "z_level": 0,
                "critical_density": 2.0,
                "flow_weight": 0.22
            },
            "ENTRY_GATES": {
                "zone_id": "ENTRY_GATES",
                "label": "South Esplanade Entry (5 Gates)",
                "zone_type": "gate",
                "usable_area_m2": 52.0,
                "nominal_capacity": 105,
                "x_range": (24.0, 28.0),
                "y_range": (42.0, 56.0),
                "z_level": 0,
                "critical_density": 1.8,
                "flow_weight": 0.05
            },
            "EXIT_GATES": {
                "zone_id": "EXIT_GATES",
                "label": "North Esplanade Exits (5 Gates)",
                "zone_type": "gate",
                "usable_area_m2": 48.0,
                "nominal_capacity": 95,
                "x_range": (24.0, 28.0),
                "y_range": (24.0, 38.0),
                "z_level": 0,
                "critical_density": 1.8,
                "flow_weight": 0.04
            },
            "ESCALATORS": {
                "zone_id": "ESCALATORS",
                "label": "Mezzanine Escalators",
                "zone_type": "vertical_transit",
                "usable_area_m2": 210.0,
                "nominal_capacity": 160,
                "x_range": (70.0, 84.0),
                "y_range": (24.0, 56.0),
                "z_level": 0,
                "critical_density": 1.5,
                "flow_weight": 0.05
            },
            "STAIRCASES": {
                "zone_id": "STAIRCASES",
                "label": "Scenic River Overlook Stairs",
                "zone_type": "vertical_transit",
                "usable_area_m2": 140.0,
                "nominal_capacity": 100,
                "x_range": (70.0, 82.0),
                "y_range": (8.0, 20.0),
                "z_level": 0,
                "critical_density": 1.5,
                "flow_weight": 0.02
            },
            "TICKETING_AREA": {
                "zone_id": "TICKETING_AREA",
                "label": "Leisure & Ferry Transfer Kiosks",
                "zone_type": "amenity",
                "usable_area_m2": 140.0,
                "nominal_capacity": 90,
                "x_range": (8.0, 22.0),
                "y_range": (28.0, 42.0),
                "z_level": 0,
                "critical_density": 1.2,
                "flow_weight": 0.02
            },
            "INTERCHANGE_CORRIDOR": {
                "zone_id": "INTERCHANGE_CORRIDOR",
                "label": "River Ferry Pier Walkway",
                "zone_type": "circulation",
                "usable_area_m2": 150.0,
                "nominal_capacity": 120,
                "x_range": (44.0, 64.0),
                "y_range": (64.0, 76.0),
                "z_level": 0,
                "critical_density": 1.5,
                "flow_weight": 0.0
            }
        }
    }
}


def get_station_spatial_config(station_id: str) -> Dict[str, Any]:
    """Retrieves authoritative zone configuration for a station, falling back to STN_001."""
    return STATION_SPATIAL_REGISTRY.get(station_id, STATION_SPATIAL_REGISTRY["STN_001"])


def classify_fruin_los(density_pax_m2: float, zone_type: str = "circulation") -> Tuple[str, str, str]:
    """
    Classifies Fruin Level of Service (LoS A-F).
    Returns: (los_code, label, hex_color).
    """
    thresholds = FRUIN_PLATFORM_THRESHOLDS if zone_type == "platform" else FRUIN_CIRCULATION_THRESHOLDS
    for los_code, data in thresholds.items():
        if density_pax_m2 <= data["max_density"]:
            return los_code, data["label"], data["color"]
    return "LoS F", "Crush Hazard", "#991B1B"


def classify_risk_score(score: float) -> Tuple[str, str, str]:
    """
    Maps 0-100 risk score into 5 standardized categories:
    LOW, MODERATE, ELEVATED, HIGH, CRITICAL.
    Returns: (category, color, recommended_action).
    """
    score = float(np.clip(score, 0.0, 100.0))
    for cat_name, meta in RISK_CATEGORIES.items():
        if score <= meta["max"]:
            return cat_name, meta["color"], meta["action"]
    return "CRITICAL", "#EF4444", RISK_CATEGORIES["CRITICAL"]["action"]


def calculate_zone_risk_score(
    density_pax_m2: float,
    critical_density: float,
    population: int,
    nominal_capacity: int,
    growth_rate_per_min: float = 0.0,
    time_to_threshold_min: Optional[float] = None,
    uncertainty_spread: float = 0.10,
    weights: Optional[Dict[str, float]] = None
) -> Dict[str, Any]:
    """
    Computes an interpretable, transparent multi-factor crowd risk score from 0.0 to 100.0.
    Documented factor breakdown:
    - S_density: ratio of current density to critical threshold
    - S_growth: positive crowd accumulation acceleration
    - S_capacity: volume-to-capacity saturation ratio
    - S_tt: inverted time remaining before threshold crossing
    - S_uncertainty: forecast confidence interval width
    """
    w = dict(DEFAULT_RISK_WEIGHTS)
    if weights:
        w.update(weights)

    # 1. Density Score (0 - 100)
    density_ratio = min(2.0, max(0.0, density_pax_m2 / max(0.5, critical_density)))
    s_density = min(100.0, density_ratio * 75.0)

    # 2. Growth Rate Score (0 - 100)
    # Rapid positive surge of +0.10 pax/m2/min reaches 100
    s_growth = min(100.0, max(0.0, (growth_rate_per_min / 0.10) * 100.0))

    # 3. Capacity Utilization Score (0 - 100)
    cap_ratio = min(1.8, max(0.0, population / max(1.0, float(nominal_capacity))))
    s_capacity = min(100.0, cap_ratio * 80.0)

    # 4. Time-to-Threshold (TTTC) Score (0 - 100)
    # Inverted: <= 3 min is critical (100), >= 30 min is calm (0)
    if time_to_threshold_min is not None and time_to_threshold_min < 999.0:
        tt_clamped = max(1.0, min(30.0, time_to_threshold_min))
        s_tt = max(0.0, min(100.0, (30.0 - tt_clamped) / 27.0 * 100.0))
    else:
        # If no imminent threshold crossing is projected, TTTC contributes minimal baseline
        s_tt = max(0.0, min(100.0, s_density * 0.4))

    # 5. Uncertainty / Conformal Variance Score (0 - 100)
    # Higher spread (e.g. 0.30+ conformal residual width) increases risk caution
    s_unc = min(100.0, max(0.0, (uncertainty_spread / 0.35) * 100.0))

    # Weighted Sum
    total_score = (
        w["w_density"] * s_density +
        w["w_growth"] * s_growth +
        w["w_capacity"] * s_capacity +
        w["w_time_threshold"] * s_tt +
        w["w_uncertainty"] * s_unc
    )
    total_score = round(float(np.clip(total_score, 0.0, 100.0)), 1)
    category, color, action = classify_risk_score(total_score)

    return {
        "score": total_score,
        "category": category,
        "color": color,
        "recommended_action": action,
        "contributing_factors": {
            "density_factor": round(s_density, 1),
            "growth_rate_factor": round(s_growth, 1),
            "capacity_factor": round(s_capacity, 1),
            "time_to_threshold_factor": round(s_tt, 1),
            "uncertainty_factor": round(s_unc, 1)
        },
        "weights": w,
        "disclaimer": SIMULATION_DISCLAIMER
    }


def distribute_station_population_to_zones(
    station_id: str,
    total_population: int,
    queue_p1: Optional[int] = None,
    queue_p2: Optional[int] = None,
    growth_rate_per_min: float = 0.0,
    uncertainty_spread: float = 0.12,
    disruption_multiplier: float = 1.0
) -> Dict[str, Any]:
    """
    Distributes total station population across spatial zones while strictly preserving
    the passenger conservation principle: sum(Zone_Populations) == total_population.
    Calculates density, LoS, capacity utilization, and multi-factor risk for every zone.
    """
    cfg = get_station_spatial_config(station_id)
    zones = cfg["zones"]
    total_pop = max(0, int(total_population))

    # Determine platform populations
    if queue_p1 is not None and queue_p2 is not None:
        p1_pop = min(total_pop, max(0, int(queue_p1)))
        p2_pop = min(total_pop - p1_pop, max(0, int(queue_p2)))
        remainder = total_pop - (p1_pop + p2_pop)
    else:
        # Canonical platform flow allocation based on station config weights
        p1_weight = zones.get("PLATFORM_1", {}).get("flow_weight", 0.35)
        p2_weight = zones.get("PLATFORM_2", {}).get("flow_weight", 0.30)
        p1_pop = int(total_pop * p1_weight)
        p2_pop = int(total_pop * p2_weight)
        remainder = total_pop - (p1_pop + p2_pop)

    # Non-platform zones receive proportional shares of remainder
    non_plat_zones = [z for z in zones.values() if z["zone_type"] != "platform"]
    sum_non_plat_weights = sum(z.get("flow_weight", 0.05) for z in non_plat_zones) or 1.0

    allocated_zones: Dict[str, Dict[str, Any]] = {}
    current_allocated_sum = p1_pop + p2_pop

    for z in non_plat_zones:
        zid = z["zone_id"]
        share = z.get("flow_weight", 0.05) / sum_non_plat_weights
        z_pop = int(remainder * share)
        allocated_zones[zid] = {"population": z_pop}
        current_allocated_sum += z_pop

    # Enforce strict passenger conservation: zero residual drift
    delta = total_pop - current_allocated_sum
    main_concourse_id = "MAIN_CONCOURSE"
    if main_concourse_id in allocated_zones:
        allocated_zones[main_concourse_id]["population"] += delta
    elif non_plat_zones:
        first_id = non_plat_zones[0]["zone_id"]
        allocated_zones[first_id]["population"] += delta
    else:
        p1_pop += delta

    # Compile comprehensive zone intelligence
    zone_results: Dict[str, Any] = {}
    total_verified_sum = 0
    max_zone_risk = 0.0
    highest_risk_zone_id = "MAIN_CONCOURSE"

    for zid, zdef in zones.items():
        if zid == "PLATFORM_1":
            pop = p1_pop
        elif zid == "PLATFORM_2":
            pop = p2_pop
        else:
            pop = allocated_zones[zid]["population"]

        total_verified_sum += pop
        area = zdef["usable_area_m2"]
        nom_cap = zdef["nominal_capacity"]
        crit_density = zdef["critical_density"]
        ztype = zdef["zone_type"]

        density = round(pop / max(1.0, area), 3)
        utilization = round((pop / max(1.0, nom_cap)) * 100.0, 1)
        los_code, los_label, los_color = classify_fruin_los(density, zone_type=ztype)

        # Estimate Time-to-Threshold (min)
        # If density is growing, how many minutes until critical_density?
        effective_growth = growth_rate_per_min * disruption_multiplier
        if density >= crit_density:
            time_to_threshold = 0.0
        elif effective_growth > 0.005:
            time_to_threshold = round((crit_density - density) / effective_growth, 1)
        else:
            time_to_threshold = 999.0  # Stable / no threshold crossing

        # Zone Risk Score
        risk_eval = calculate_zone_risk_score(
            density_pax_m2=density,
            critical_density=crit_density,
            population=pop,
            nominal_capacity=nom_cap,
            growth_rate_per_min=effective_growth,
            time_to_threshold_min=time_to_threshold,
            uncertainty_spread=uncertainty_spread
        )

        if risk_eval["score"] > max_zone_risk:
            max_zone_risk = risk_eval["score"]
            highest_risk_zone_id = zid

        # Physical queue length proxy (assuming 0.65m per passenger in linear queue)
        queue_len_m = round(pop * 0.65, 1) if ztype in ("gate", "vertical_transit", "platform") else 0.0

        zone_results[zid] = {
            "zone_id": zid,
            "label": zdef["label"],
            "zone_type": ztype,
            "usable_area_m2": area,
            "nominal_capacity": nom_cap,
            "population": pop,
            "density_pax_m2": density,
            "capacity_utilization_pct": utilization,
            "queue_length_meters": queue_len_m,
            "fruin_los": los_code,
            "los_label": los_label,
            "los_color": los_color,
            "time_to_threshold_min": time_to_threshold if time_to_threshold < 999.0 else None,
            "risk_score": risk_eval["score"],
            "risk_category": risk_eval["category"],
            "risk_color": risk_eval["color"],
            "recommended_action": risk_eval["recommended_action"],
            "contributing_factors": risk_eval["contributing_factors"],
            "bounding_box": {
                "x_range": zdef["x_range"],
                "y_range": zdef["y_range"],
                "z_level": zdef["z_level"]
            }
        }

    # Station aggregate risk: weighted composite with hotspot sensitivity
    mean_zone_risk = float(np.mean([zr["risk_score"] for zr in zone_results.values()]))
    overall_station_risk = round(0.55 * max_zone_risk + 0.45 * mean_zone_risk, 1)
    stn_cat, stn_color, stn_action = classify_risk_score(overall_station_risk)

    return {
        "station_id": station_id,
        "station_name": cfg["name"],
        "station_type": cfg["station_type"],
        "total_population": total_pop,
        "total_nominal_capacity": cfg["total_nominal_capacity"],
        "overall_capacity_utilization_pct": round((total_pop / cfg["total_nominal_capacity"]) * 100.0, 1),
        "overall_risk_score": overall_station_risk,
        "overall_risk_category": stn_cat,
        "overall_risk_color": stn_color,
        "recommended_action": stn_action,
        "highest_risk_zone": highest_risk_zone_id,
        "max_zone_risk_score": max_zone_risk,
        "conservation_check": {
            "total_input_population": total_pop,
            "total_zone_sum": total_verified_sum,
            "conservation_delta": total_pop - total_verified_sum
        },
        "zones": zone_results,
        "provenance": {
            "telemetry_type": "SIMULATED_ZONE_ESTIMATE",
            "conservation_law": "STRICT_ZERO_LEAK_INVARIANT",
            "disclaimer": SIMULATION_DISCLAIMER
        }
    }
