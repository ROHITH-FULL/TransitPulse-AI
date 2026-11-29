"""
TransitPulse AI - Scenario Simulation & What-If Stress Testing Engine
Combines serialized machine learning predictors with deterministic queueing dynamics
to model transit disruptions, passenger surges, weather shocks, and mitigation interventions.

Mathematical Formulations & Documented Assumptions:
1. ML Baseline: Generated from trained XGBoost / Random Forest regressors (ml/predict.py).
2. Passenger Inflow (Arrival Rate): λ(t) = λ_baseline(t) * (1 + surge_factor).
3. Passenger Outflow (Service Clearance Rate): μ(t) = Train_Capacity / Train_Headway.
   - Normal baseline: Train_Capacity = 750 pax, Headway = 5.0 min -> μ = 150 pax/min.
4. Estimated Waiting Time (Little's Law / Fluid Queue Proxy):
   - W(t) = (Headway / 2) + max(0, (N_platform(t) - Train_Capacity) / μ).
   - Baseline random arrival wait is half headway (2.5 min); overflow adds backlog delay.
5. Network Cascade Adjacency: Passenger diversion propagates to topologically connected stations.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from backend.services.decision_engine import decision_engine


# Transit Network Adjacency Graph (Station Connections & Transfer Weights)
NETWORK_GRAPH = {
    "STN_001": [("STN_002", 0.35), ("STN_003", 0.35), ("STN_004", 0.30)],
    "STN_002": [("STN_001", 0.65), ("STN_005", 0.35)],
    "STN_003": [("STN_001", 0.60), ("STN_006", 0.40)],
    "STN_004": [("STN_001", 0.70), ("STN_006", 0.30)],
    "STN_005": [("STN_002", 1.00)],
    "STN_006": [("STN_003", 0.50), ("STN_004", 0.50)]
}

SCENARIO_PROFILES = {
    "heavy_rainfall": {
        "name": "Heavy Monsoon Rainfall",
        "category": "Weather Shock",
        "default_intensity": 1.35,  # +35% arrival surge due to road transit modal shift
        "headway_impact": 1.25,     # Trains run 25% slower due to wet track cautions
        "description": "Modal shift from flooded roadways to underground metro lines combined with slight signal cautions."
    },
    "festival_crowds": {
        "name": "Major Festival / Arena Event",
        "category": "Special Event Surge",
        "default_intensity": 1.70,  # +70% arrival surge
        "headway_impact": 1.00,
        "description": "Massive localized passenger influx following cultural festivals, concerts, or major sporting events."
    },
    "train_delay": {
        "name": "Signaling Fault & Train Headway Delay",
        "category": "Disruption",
        "default_intensity": 1.05,
        "headway_impact": 2.40,     # Headway extends from 5m to 12m
        "description": "Track signaling malfunction prevents trains from docking on schedule, causing rapid platform queue buildup."
    },
    "station_closure": {
        "name": "Emergency Station Closure & Commuter Diversion",
        "category": "Cordon / Outage",
        "default_intensity": 0.00,  # Station itself is closed
        "headway_impact": 1.00,
        "description": "Station evacuated or closed for maintenance; 100% of commuter trips divert to adjacent transit network nodes."
    },
    "reduced_capacity": {
        "name": "Platform Maintenance & Reduced Floor Capacity",
        "category": "Infrastructure Restriction",
        "default_intensity": 1.00,
        "capacity_multiplier": 0.60, # 40% of platform floor area cordoned off
        "headway_impact": 1.00,
        "description": "Civil maintenance or escalator refurbishment restricts usable concourse floor area, lowering critical safety thresholds."
    },
    "passenger_surge": {
        "name": "Unannounced Flash Crowd Influx",
        "category": "Sudden Demand Surge",
        "default_intensity": 1.85,  # +85% sudden influx
        "headway_impact": 1.00,
        "description": "Unexpected concentrated passenger wave from sudden line transfer dumps or sudden weather changes."
    },
    "additional_services": {
        "name": "Tactical Extra Service Injection (Mitigation)",
        "category": "Mitigation Playbook",
        "default_intensity": 1.00,
        "headway_impact": 0.60,     # Headway compressed to 3.0 min (-40% headway, +67% clearance rate)
        "description": "Deploy standby train sets from central depot and compress line headway to rapidly evacuate passenger queues."
    }
}


class AIScenarioSimulator:
    """
    Simulates operational what-if scenarios by projecting ML baseline trajectories
    and applying dynamic queueing and multi-station cascade models.
    """

    def __init__(self):
        self._predictor = None

    @property
    def predictor(self):
        if self._predictor is None:
            from ml.predict import TransitPulsePredictor
            self._predictor = TransitPulsePredictor()
        return self._predictor

    @predictor.setter
    def predictor(self, val):
        self._predictor = val

    def simulate_scenario(
        self,
        station_id: str,
        scenario_key: str,
        intensity: float = 1.0,     # 0.5 to 2.5 multiplier
        duration_min: int = 60,     # 15 to 180 minutes
        all_stations: Optional[List[Dict[str, Any]]] = None,
        secondary_scenario_key: Optional[str] = None,
        n_mc: int = 120,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Executes end-to-end Scenario Simulator 2.0 stress test.
        Supports combined disruption profiles, Monte Carlo P10/P50/P90 uncertainty bands,
        Little's Law queue wait times, and multi-station network cascade propagation.
        """
        profile = SCENARIO_PROFILES.get(scenario_key, SCENARIO_PROFILES["heavy_rainfall"])
        sec_profile = SCENARIO_PROFILES.get(secondary_scenario_key) if secondary_scenario_key and secondary_scenario_key != scenario_key else None

        # Target station lookup
        stn_meta = {"station_id": station_id, "name": station_id, "capacity": 1500, "current_passengers": 600}
        if all_stations:
            for s in all_stations:
                if s["station_id"] == station_id:
                    stn_meta = s
                    break

        capacity = max(100, int(stn_meta.get("capacity", 1500)))
        current_pax = int(stn_meta.get("current_passengers") or (capacity * 0.45))
        current_occ = round((current_pax / capacity) * 100.0, 1)

        # 1. Generate ML Baseline Forecast across horizons [15, 30, 45, 60, 90]
        horizons = [15, 30, 45, 60, 90]
        try:
            ml_fc = self.predictor.predict_station_multihorizon(
                station_id=station_id,
                horizons=horizons,
                model_name="xgboost"
            )
            baseline_forecasts = ml_fc.get("forecasts", {})
        except Exception:
            # Fallback baseline projection if model artifact unavailable
            baseline_forecasts = {
                str(h): {
                    "predicted_passenger_count": int(current_pax * (1.0 + 0.05 * (h / 30.0))),
                    "predicted_occupancy_pct": round((current_pax * (1.0 + 0.05 * (h / 30.0)) / capacity) * 100.0, 1)
                } for h in horizons
            }

        # 2. Compute Scenario Timeline
        timeline = []
        # Origin point (T = 0)
        timeline.append({
            "horizon_min": 0,
            "label": "Now (0m)",
            "ml_baseline_pax": current_pax,
            "ml_baseline_occ": current_occ,
            "scenario_pax": current_pax,
            "scenario_occ": current_occ,
            "mc_p10_pax": current_pax,
            "mc_p90_pax": current_pax,
            "mc_p10_occ": current_occ,
            "mc_p90_occ": current_occ,
            "mitigated_pax": current_pax,
            "mitigated_occ": current_occ,
            "estimated_wait_time_min": 2.5,
            "risk_level": "Critical" if current_occ >= 85 else ("High" if current_occ >= 75 else ("Moderate" if current_occ >= 60 else "Normal"))
        })

        # Compound primary + secondary disruption parameters
        sec_intensity = sec_profile.get("default_intensity", 1.0) if sec_profile else 1.0
        sec_headway = sec_profile.get("headway_impact", 1.0) if sec_profile else 1.0
        sec_cap_mult = sec_profile.get("capacity_multiplier", 1.0) if sec_profile else 1.0

        surge_mult = profile.get("default_intensity", 1.0) * intensity * sec_intensity
        headway_mult = profile.get("headway_impact", 1.0) * sec_headway
        effective_capacity = int(capacity * profile.get("capacity_multiplier", 1.0) * sec_cap_mult)
        is_closure = (scenario_key == "station_closure") or (secondary_scenario_key == "station_closure")

        # Baseline clearance rate: 1 train every 5.0 mins holding 750 pax = 150 pax/min
        base_headway = 5.0
        effective_headway = base_headway * headway_mult
        base_train_cap = 750
        clearance_rate_per_min = base_train_cap / max(1.0, effective_headway)

        accumulated_queue = 0
        mitigated_queue = 0
        rng = np.random.default_rng(seed)

        for h in horizons:
            base_p = baseline_forecasts.get(str(h), {}).get("predicted_passenger_count", current_pax)
            base_o = round((base_p / capacity) * 100.0, 1)

            if is_closure:
                scen_p = 0
                scen_o = 0.0
                mc_p10_pax = mc_p90_pax = 0
                mc_p10_occ = mc_p90_occ = 0.0
                mit_p = 0
                mit_o = 0.0
                wait_time = 0.0
            else:
                if h <= duration_min:
                    scen_inflow = (base_p / max(1, h)) * surge_mult
                else:
                    scen_inflow = (base_p / max(1, h)) * (1.0 + (surge_mult - 1.0) * np.exp(-(h - duration_min) / 30.0))

                net_inflow_rate = scen_inflow - clearance_rate_per_min
                accumulated_queue = max(0, accumulated_queue + net_inflow_rate * 15.0)

                scen_p = int(base_p * surge_mult + accumulated_queue * 0.4)
                scen_o = round((scen_p / max(1, effective_capacity)) * 100.0, 1)

                # Monte Carlo uncertainty bounds (vectorized over demand/headway stochasticity)
                mc_surge = surge_mult * rng.normal(1.0, 0.10 + 0.02 * (h / 30.0), size=n_mc)
                mc_clear = np.maximum(20.0, clearance_rate_per_min * rng.normal(1.0, 0.08, size=n_mc))
                mc_q = np.maximum(0.0, accumulated_queue + (scen_inflow * (mc_surge / max(0.01, surge_mult)) - mc_clear) * 10.0)
                mc_pax_samples = np.maximum(0.0, base_p * mc_surge + mc_q * 0.4)
                mc_p10_pax = int(np.percentile(mc_pax_samples, 10))
                mc_p90_pax = int(np.percentile(mc_pax_samples, 90))
                mc_p10_occ = round((mc_p10_pax / max(1, effective_capacity)) * 100.0, 1)
                mc_p90_occ = round((mc_p90_pax / max(1, effective_capacity)) * 100.0, 1)

                # Mitigated trajectory (with 3.0 min headway + gate pulse metering)
                mit_clearance = base_train_cap / 3.0  # 250 pax/min
                mit_inflow = min(scen_inflow, 180.0)  # Pulse-metering restricts ingress
                mit_net = mit_inflow - mit_clearance
                mitigated_queue = max(0, mitigated_queue + mit_net * 15.0)
                mit_p = int(base_p * 1.05 + mitigated_queue * 0.3)
                mit_o = round((mit_p / capacity) * 100.0, 1)

                # Waiting time estimate based on Little's Law / Queue backlog
                wait_time = round((effective_headway / 2.0) + max(0.0, (scen_p - base_train_cap) / clearance_rate_per_min), 1)

            risk_str = "Critical" if scen_o >= 85 else ("High" if scen_o >= 75 else ("Moderate" if scen_o >= 60 else "Normal"))

            timeline.append({
                "horizon_min": h,
                "label": f"+{h}m",
                "ml_baseline_pax": int(base_p),
                "ml_baseline_occ": float(base_o),
                "scenario_pax": int(scen_p),
                "scenario_occ": float(scen_o),
                "mc_p10_pax": mc_p10_pax,
                "mc_p90_pax": mc_p90_pax,
                "mc_p10_occ": mc_p10_occ,
                "mc_p90_occ": mc_p90_occ,
                "mitigated_pax": int(mit_p),
                "mitigated_occ": float(mit_o),
                "estimated_wait_time_min": float(wait_time),
                "risk_level": risk_str
            })

        # 3. Network Propagation (Affected Stations)
        affected_stations = []
        if is_closure:
            # 100% of closure traffic diverts to adjacent nodes
            adjacent = NETWORK_GRAPH.get(station_id, [])
            for adj_id, weight in adjacent:
                diverted_pax = int(current_pax * weight)
                affected_stations.append({
                    "station_id": adj_id,
                    "impact_type": "Diverted Commuter Absorption",
                    "surge_pax": diverted_pax,
                    "surge_pct": round(weight * 100.0, 1),
                    "status": "ELEVATED LOAD"
                })
        else:
            # Downstream propagation
            adjacent = NETWORK_GRAPH.get(station_id, [])
            for adj_id, weight in adjacent:
                downstream_pax = int((timeline[2]["scenario_pax"] - timeline[2]["ml_baseline_pax"]) * weight * 0.6)
                if downstream_pax > 20:
                    affected_stations.append({
                        "station_id": adj_id,
                        "impact_type": "Downstream Transfer Surge",
                        "surge_pax": downstream_pax,
                        "surge_pct": round(weight * 100.0, 1),
                        "status": "WATCHLIST"
                    })

        # 4. Generate Tactical Recommendations using Decision Engine
        mock_station_snapshot = {
            "station_id": station_id,
            "name": stn_meta.get("name", station_id),
            "capacity": effective_capacity,
            "current_occupancy_pct": timeline[2]["scenario_occ"],
            "current_passengers": timeline[2]["scenario_pax"],
            "entries_per_min": int(clearance_rate_per_min * surge_mult),
            "exits_per_min": int(clearance_rate_per_min * 0.8)
        }
        mock_forecast = {
            "forecasts": {
                "30": {
                    "predicted_passenger_count": timeline[2]["scenario_pax"],
                    "predicted_occupancy_pct": timeline[2]["scenario_occ"]
                }
            }
        }
        advisories = decision_engine.generate_advisories(
            station_data=mock_station_snapshot,
            forecast_data=mock_forecast,
            scenario_context={"type": scenario_key, "intensity": intensity, "duration": duration_min}
        )

        # 5. Summary KPIs
        peak_scenario = max(timeline, key=lambda x: x["scenario_pax"])
        peak_baseline = max(timeline, key=lambda x: x["ml_baseline_pax"])

        return {
            "station_id": station_id,
            "station_name": stn_meta.get("name", station_id),
            "scenario_key": scenario_key,
            "secondary_scenario_key": secondary_scenario_key,
            "scenario_name": f"{profile['name']}" + (f" + {sec_profile['name']}" if sec_profile else ""),
            "scenario_category": profile["category"],
            "scenario_description": profile["description"],
            "intensity": intensity,
            "duration_min": duration_min,
            "effective_capacity": effective_capacity,
            "baseline_peak_pax": peak_baseline["ml_baseline_pax"],
            "baseline_peak_occ": peak_baseline["ml_baseline_occ"],
            "scenario_peak_pax": peak_scenario["scenario_pax"],
            "scenario_peak_occ": peak_scenario["scenario_occ"],
            "mc_peak_p90_occ": max(t.get("mc_p90_occ", 0.0) for t in timeline),
            "peak_wait_time_min": max(t["estimated_wait_time_min"] for t in timeline),
            "max_risk_severity": peak_scenario["risk_level"],
            "timeline": timeline,
            "affected_stations": affected_stations,
            "advisories": advisories
        }


from backend.lazy import LazyProxy

# Global singleton instance (deferred proxy)
scenario_simulator = LazyProxy(AIScenarioSimulator)
