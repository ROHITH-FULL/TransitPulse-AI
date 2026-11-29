"""
TransitPulse AI - Frontend API Client & Fallback Service
Connects the Streamlit UI to FastAPI endpoints with automatic direct-service fallback
when running in single-process or lightweight demonstration mode.
"""

import os
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, List, Optional
import requests
import pandas as pd

from backend.database import SessionLocal
from backend.models.models import (
    Station, Platform, PassengerReading, CrowdAlert, Incident, ApplicationSetting
)
from ml.predict import TransitPulsePredictor
from ml.evaluate_model import load_evaluation_metrics, load_feature_importances


class TransitPulseAPIClient:
    """
    Unified client providing data to Streamlit.
    Queries FastAPI backend if online; otherwise executes direct DB/ML queries.
    """

    def __init__(self, base_url: Optional[str] = None):
        if base_url is None:
            env_url = os.getenv("BACKEND_API_URL")
            base_url = env_url if env_url else "http://127.0.0.1:8000/api"
        base_url = base_url.rstrip("/")
        if not base_url.startswith("http://") and not base_url.startswith("https://"):
            base_url = f"https://{base_url}"
        if not base_url.endswith("/api"):
            base_url = f"{base_url}/api"
        self.base_url = base_url
        self.backend_online = False
        self.predictor = TransitPulsePredictor()
        self._check_backend()

    def _check_backend(self) -> bool:
        """Pings FastAPI health endpoint."""
        try:
            r = requests.get(f"{self.base_url}/health", timeout=1.0)
            self.backend_online = (r.status_code == 200)
        except Exception:
            self.backend_online = False
        return self.backend_online

    # --- 1. Dashboard Summary ---
    def get_dashboard_summary(self) -> Dict[str, Any]:
        """Fetches network overview KPIs."""
        if self._check_backend():
            try:
                r = requests.get(f"{self.base_url}/dashboard/summary", timeout=2.5)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass

        # Direct Service Fallback
        db = SessionLocal()
        try:
            stations = db.query(Station).filter(Station.is_active == True).all()
            total_capacity = sum(s.capacity for s in stations)

            reporting_stations = []
            latest_readings = []
            for s in stations:
                r = (
                    db.query(PassengerReading)
                    .filter(PassengerReading.station_id == s.station_id)
                    .order_by(PassengerReading.timestamp.desc())
                    .first()
                )
                if r:
                    reporting_stations.append(s)
                    latest_readings.append(r)

            total_pax = sum(r.passenger_count for r in latest_readings) if latest_readings else 0
            reporting_capacity = sum(s.capacity for s in reporting_stations) if reporting_stations else 0
            net_occ = round((total_pax / max(1, reporting_capacity)) * 100.0, 1) if reporting_capacity > 0 else 0.0

            crit_count = sum(1 for r in latest_readings if r.occupancy_percentage >= 85.0)
            high_count = sum(1 for r in latest_readings if 75.0 <= r.occupancy_percentage < 85.0)
            net_flow = sum((r.passenger_entries - r.passenger_exits) for r in latest_readings) if latest_readings else 0

            status = "CRITICAL" if (crit_count > 0 or net_occ >= 85) else ("ELEVATED" if (high_count > 0 or net_occ >= 70) else "NORMAL")
            alerts_count = db.query(CrowdAlert).filter(CrowdAlert.is_acknowledged == False).count()
            incidents_count = db.query(Incident).filter(Incident.status.in_(["OPEN", "INVESTIGATING"])).count()

            return {
                "total_passengers": total_pax,
                "total_capacity": total_capacity,
                "network_occupancy_pct": net_occ,
                "active_stations_count": len(stations),
                "critical_stations_count": crit_count,
                "high_density_stations_count": high_count,
                "net_network_flow_per_min": net_flow,
                "operating_status": status,
                "last_updated": latest_readings[0].timestamp.isoformat() if latest_readings else datetime.now(timezone.utc).isoformat(),
                "active_alerts_count": alerts_count,
                "open_incidents_count": incidents_count,
                "reporting_stations_count": len(reporting_stations),
                "offline_stations_count": len(stations) - len(reporting_stations)
            }
        finally:
            db.close()

    # --- 2. Station List & Snapshots ---
    def get_stations(self) -> List[Dict[str, Any]]:
        """Returns station metadata with current passenger occupancy and flow."""
        if self._check_backend():
            try:
                r = requests.get(f"{self.base_url}/stations", timeout=2.5)
                if r.status_code == 200:
                    raw_data = r.json()
                    if isinstance(raw_data, list) and len(raw_data) > 0:
                        processed = []
                        for s in raw_data:
                            cap = int(s.get("capacity") or 1000)
                            pax = s.get("current_passengers")
                            occ = s.get("current_occupancy_pct")
                            if occ is None:
                                occ = s.get("occupancy_percentage")

                            tel_status = s.get("telemetry_status", "ONLINE")
                            if pax is None and occ is None:
                                tel_status = "UNAVAILABLE"
                                risk = "Unavailable"
                            else:
                                pax = int(pax if pax is not None else (cap * (occ / 100.0) if occ is not None else 0))
                                if occ is None:
                                    occ = round((pax / max(1, cap)) * 100.0, 1)
                                occ = float(occ)
                                risk = s.get("current_risk_level") or s.get("risk_level")
                                if not risk or risk == "Unavailable":
                                    risk = "Critical" if occ >= 85.0 else ("High" if occ >= 75.0 else ("Moderate" if occ >= 60.0 else "Normal"))

                            processed.append({
                                "station_id": str(s.get("station_id", "")),
                                "name": str(s.get("name", s.get("station_name", ""))),
                                "zone": str(s.get("zone", "Central")),
                                "capacity": cap,
                                "current_passengers": pax,
                                "current_occupancy_pct": occ,
                                "current_risk_level": str(risk),
                                "entries_per_min": int(s.get("entries_per_min", 0) or 0) if pax is not None else None,
                                "exits_per_min": int(s.get("exits_per_min", 0) or 0) if pax is not None else None,
                                "platform_count": int(s.get("platform_count", 2) or 2),
                                "is_active": bool(s.get("is_active", True)),
                                "telemetry_status": tel_status
                            })
                        return processed
            except Exception:
                pass

        # Direct Service Fallback
        db = SessionLocal()
        try:
            stations = db.query(Station).filter(Station.is_active == True).all()
            results = []
            for s in stations:
                r = (
                    db.query(PassengerReading)
                    .filter(PassengerReading.station_id == s.station_id)
                    .order_by(PassengerReading.timestamp.desc())
                    .first()
                )
                if r:
                    pax = int(r.passenger_count)
                    occ = float(r.occupancy_percentage)
                    entries = int(r.passenger_entries)
                    exits = int(r.passenger_exits)
                    risk = r.crowd_risk_level
                    tel_status = "ONLINE"
                else:
                    pax = None
                    occ = None
                    entries = None
                    exits = None
                    risk = "Unavailable"
                    tel_status = "UNAVAILABLE"

                results.append({
                    "station_id": s.station_id,
                    "name": s.name,
                    "zone": s.zone,
                    "capacity": s.capacity,
                    "current_passengers": pax,
                    "current_occupancy_pct": occ,
                    "current_risk_level": risk,
                    "entries_per_min": entries,
                    "exits_per_min": exits,
                    "platform_count": s.platform_count,
                    "is_active": s.is_active,
                    "telemetry_status": tel_status
                })
            return results
        finally:
            db.close()

    # --- 3. Forecast Generation ---
    def get_forecast(self, station_id: str, horizons: List[int] = None, model_name: str = "xgboost", alert_threshold: float = 75.0) -> Dict[str, Any]:
        """Generates multi-horizon passenger forecast."""
        horizons = horizons or [15, 30, 45, 60, 90]
        db = SessionLocal()
        try:
            station = db.query(Station).filter(Station.station_id == station_id).first()
            if not station:
                return {"error": f"Station {station_id} not found"}

            cleaned_file = "data/processed/historical_passenger_data_cleaned.csv"
            sample_file = "data/samples/sample_passenger_data.csv"
            recent_df = pd.DataFrame()

            if os.path.exists(cleaned_file):
                df_all = pd.read_csv(cleaned_file)
                df_all["timestamp"] = pd.to_datetime(df_all["timestamp"])
                recent_df = df_all[df_all["station_id"] == station_id].tail(30)
            
            if recent_df.empty and os.path.exists(sample_file):
                df_all = pd.read_csv(sample_file)
                df_all["timestamp"] = pd.to_datetime(df_all["timestamp"])
                recent_df = df_all.tail(30)

            if recent_df.empty:
                return {"error": f"No recent telemetry history available for station {station_id}"}

            return self.predictor.predict_station_multihorizon(
                station_id=station_id,
                recent_history_df=recent_df,
                horizons=horizons,
                model_type=model_name,
                alert_threshold=alert_threshold
            )
        finally:
            db.close()

    # --- 4. Incidents & Alerts ---
    def get_incidents(self) -> List[Dict[str, Any]]:
        """Returns registered incidents."""
        db = SessionLocal()
        try:
            incs = db.query(Incident).order_by(Incident.reported_at.desc()).all()
            return [{
                "incident_id": i.incident_id,
                "station_id": i.station_id,
                "severity": i.severity,
                "title": i.title,
                "description": i.description,
                "status": i.status,
                "recommended_action": i.recommended_action,
                "assigned_operator": i.assigned_operator,
                "reported_at": i.reported_at.isoformat() if i.reported_at else None,
                "resolved_at": i.resolved_at.isoformat() if i.resolved_at else None
            } for i in incs]
        finally:
            db.close()

    def update_incident_status(self, incident_id: str, new_status: str, operator: str = "operator") -> bool:
        """Updates incident status (OPEN -> INVESTIGATING -> RESOLVED)."""
        db = SessionLocal()
        try:
            inc = db.query(Incident).filter(Incident.incident_id == incident_id).first()
            if inc:
                inc.status = new_status.upper()
                inc.assigned_operator = operator
                if new_status.upper() == "RESOLVED":
                    inc.resolved_at = datetime.now(timezone.utc)
                db.commit()
                return True
            return False
        finally:
            db.close()

    def get_alerts(self, unack_only: bool = False) -> List[Dict[str, Any]]:
        """Returns operational crowd alerts."""
        db = SessionLocal()
        try:
            q = db.query(CrowdAlert)
            if unack_only:
                q = q.filter(CrowdAlert.is_acknowledged == False)
            alerts = q.order_by(CrowdAlert.timestamp.desc()).all()
            return [{
                "id": a.id,
                "alert_id": a.alert_id,
                "station_id": a.station_id,
                "severity": a.severity,
                "trigger_reason": a.trigger_reason,
                "recommended_action": a.recommended_action,
                "is_acknowledged": a.is_acknowledged,
                "acknowledged_by": a.acknowledged_by,
                "timestamp": a.timestamp.isoformat() if a.timestamp else None
            } for a in alerts]
        finally:
            db.close()

    def acknowledge_alert(self, alert_id: str, operator: str = "operator") -> bool:
        """Marks alert as acknowledged."""
        db = SessionLocal()
        try:
            alt = db.query(CrowdAlert).filter(CrowdAlert.alert_id == alert_id).first()
            if alt:
                alt.is_acknowledged = True
                alt.acknowledged_by = operator
                alt.acknowledged_at = datetime.now(timezone.utc)
                db.commit()
                return True
            return False
        finally:
            db.close()

    # --- 5. Model Metrics & Features ---
    def get_model_metrics(self) -> Dict[str, Any]:
        """Loads evaluation metrics."""
        return load_evaluation_metrics()

    def get_feature_importances(self) -> List[Dict[str, Any]]:
        """Loads XGBoost feature importance rankings."""
        return load_feature_importances()

    def get_conformal_residuals(self) -> Dict[str, Any]:
        """Loads split-conformal calibration quantiles and empirical coverage."""
        import json
        conf_path = os.path.join("artifacts", "conformal_residuals.json")
        if os.path.exists(conf_path):
            with open(conf_path, "r") as f:
                return json.load(f)
        return {}

    def get_shap_explanation(self, station_id: str, horizon_minutes: int = 30, model_name: str = "xgboost") -> Dict[str, Any]:
        """Computes genuine TreeSHAP feature contributions for the selected station & horizon."""
        if self._check_backend():
            try:
                r = requests.get(
                    f"{self.base_url}/forecast/explain/{station_id}",
                    params={"horizon_minutes": horizon_minutes, "model_name": model_name},
                    timeout=3.0
                )
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass

        from ml.explainability import TransitExplainabilityEngine
        cleaned_file = "data/processed/historical_passenger_data_cleaned.csv"
        sample_file = "data/samples/sample_passenger_data.csv"
        recent_df = pd.DataFrame()
        if os.path.exists(cleaned_file):
            df_all = pd.read_csv(cleaned_file)
            df_all["timestamp"] = pd.to_datetime(df_all["timestamp"])
            recent_df = df_all[df_all["station_id"] == station_id].tail(30)
        elif os.path.exists(sample_file):
            df_all = pd.read_csv(sample_file)
            df_all["timestamp"] = pd.to_datetime(df_all["timestamp"])
            recent_df = df_all[df_all["station_id"] == station_id].tail(30)

        if recent_df.empty:
            return {"error": f"No telemetry history available for SHAP explanation of {station_id}"}

        if not hasattr(self, "_shap_engine"):
            self._shap_engine = TransitExplainabilityEngine()
        return self._shap_engine.explain_prediction(
            recent_history_df=recent_df,
            station_id=station_id,
            horizon_minutes=horizon_minutes,
            model_type=model_name,
        )

    # --- 6. Tactical Advisories & Decision Engine ---
    def get_advisories(self, station_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Fetches active tactical advisories."""
        if self._check_backend():
            try:
                params = {"station_id": station_id} if station_id else {}
                r = requests.get(f"{self.base_url}/advisories", params=params, timeout=2.0)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
        from backend.services.decision_engine import decision_engine
        return decision_engine.get_advisories(station_id=station_id)

    def generate_advisories(
        self,
        station_data: Dict[str, Any],
        forecast_data: Optional[Dict[str, Any]] = None,
        scenario_context: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Evaluates tactical decision rules."""
        from backend.services.decision_engine import decision_engine
        return decision_engine.generate_advisories(
            station_data=station_data,
            forecast_data=forecast_data,
            scenario_context=scenario_context
        )

    def action_advisory(self, advisory_id: str, action: str = "approve", operator: str = "operator") -> Optional[Dict[str, Any]]:
        """Approves or rejects tactical advisory."""
        if self._check_backend():
            try:
                payload = {"action": action, "reason": "Operator action via dashboard"}
                r = requests.post(f"{self.base_url}/advisories/{advisory_id}/action", json=payload, timeout=2.0)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
        from backend.services.decision_engine import decision_engine
        if action.lower() == "approve":
            return decision_engine.approve_advisory(advisory_id, operator_username=operator)
        else:
            return decision_engine.reject_advisory(advisory_id, operator_username=operator)

    # --- 7. What-If Scenario Simulator ---
    def run_scenario_simulation(
        self,
        station_id: str,
        scenario_key: str,
        intensity: float = 1.0,
        duration_min: int = 60,
        secondary_scenario_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Runs what-if scenario stress test."""
        if self._check_backend():
            try:
                payload = {
                    "station_id": station_id,
                    "scenario_key": scenario_key,
                    "secondary_scenario_key": secondary_scenario_key,
                    "intensity": intensity,
                    "duration_min": duration_min
                }
                r = requests.post(f"{self.base_url}/simulation/scenario/run", json=payload, timeout=3.5)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
        from ml.simulation.scenario_engine import scenario_simulator
        all_stns = self.get_stations()
        return scenario_simulator.simulate_scenario(
            station_id=station_id,
            scenario_key=scenario_key,
            intensity=intensity,
            duration_min=duration_min,
            all_stations=all_stns,
            secondary_scenario_key=secondary_scenario_key,
        )

    # --- 8. Operations Copilot ---
    def query_copilot(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
        user_role: str = "operator"
    ) -> Dict[str, Any]:
        """Executes grounded analytical query via REST API or local copilot engine."""
        if self._check_backend():
            try:
                payload = {"query": query, "context": context or {}, "role_override": user_role}
                r = requests.post(f"{self.base_url}/copilot/query", json=payload, timeout=5.0)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
        from backend.services.copilot_engine import copilot_engine
        return copilot_engine.execute_query(query=query, user_role=user_role, context=context)

    # --- 9. Commuter Route Planning ---
    def plan_commuter_route(
        self,
        origin: str,
        destination: str,
        preference: str = "fastest"
    ) -> Dict[str, Any]:
        """Calculates multi-objective transit route using NetworkX graph optimizer."""
        from ml.routing.route_optimizer import get_route_optimizer
        optimizer = get_route_optimizer()
        stations = self.get_stations() or []
        occ_map = {s["station_id"]: float(s.get("current_occupancy_pct", 50.0) or 50.0) for s in stations}
        return optimizer.find_route(origin, destination, routing_preference=preference, occupancies=occ_map)

    # --- 10. Intelligent Train Scheduling (RL) ---
    def get_scheduling_metadata(self) -> Dict[str, Any]:
        """Fetches operational scheduling metadata, bounds, and scenario configurations."""
        if self._check_backend():
            try:
                r = requests.get(f"{self.base_url}/scheduling/metadata", timeout=2.5)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
        from backend.routes.scheduling import get_scheduling_metadata
        return get_scheduling_metadata()

    def execute_scheduling_step(
        self,
        station_id: str = "STN_001",
        scenario: str = "normal",
        policy: str = "ppo",
        custom_action: Optional[int] = None,
        seed: int = 42
    ) -> Dict[str, Any]:
        """Executes one simulation step via API or direct simulation engine."""
        payload = {
            "station_id": station_id,
            "scenario": scenario,
            "policy": policy,
            "custom_action": custom_action,
            "seed": seed
        }
        if self._check_backend():
            try:
                r = requests.post(f"{self.base_url}/scheduling/step", json=payload, timeout=3.5)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
        from backend.routes.scheduling import execute_scheduling_step, SchedulingStepRequest
        req = SchedulingStepRequest(**payload)
        return execute_scheduling_step(req=req, current_user=None)

    def simulate_scheduling_episode(
        self,
        station_id: str = "STN_001",
        scenario: str = "normal",
        policy: str = "ppo",
        max_steps: int = 120,
        seed: int = 42
    ) -> Dict[str, Any]:
        """Executes full episode trajectory simulation."""
        payload = {
            "station_id": station_id,
            "scenario": scenario,
            "policy": policy,
            "max_steps": max_steps,
            "seed": seed
        }
        if self._check_backend():
            try:
                r = requests.post(f"{self.base_url}/scheduling/simulate-episode", json=payload, timeout=8.0)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
        from backend.routes.scheduling import simulate_full_episode, EpisodeSimulationRequest
        req = EpisodeSimulationRequest(**payload)
        return simulate_full_episode(req=req, current_user=None)

    def get_scheduling_benchmark(self) -> Dict[str, Any]:
        """Fetches empirical multi-policy benchmark results."""
        if self._check_backend():
            try:
                r = requests.get(f"{self.base_url}/scheduling/benchmark", timeout=3.0)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
        from backend.routes.scheduling import get_benchmark_results
        return get_benchmark_results()

    def get_scheduling_training_metrics(self) -> Dict[str, Any]:
        """Fetches PPO training convergence curve and hyperparameters."""
        if self._check_backend():
            try:
                r = requests.get(f"{self.base_url}/scheduling/training-metrics", timeout=2.5)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
        from backend.routes.scheduling import get_training_metrics
        return get_training_metrics()

    # --- 10. Predictive Crowd Safety & Early Warning ---
    def get_predictive_network_risk(self) -> Dict[str, Any]:
        """Fetches real-time network-wide crowd safety index across all stations."""
        if self._check_backend():
            try:
                r = requests.get(f"{self.base_url}/predictive-safety/network-risk", timeout=3.5)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
        from backend.services.predictive_safety_engine import predictive_safety_engine
        return predictive_safety_engine.get_network_risk_overview()

    def get_predictive_station_forecast(
        self,
        station_id: str = "STN_001",
        population: Optional[int] = None,
        queue_p1: Optional[int] = None,
        queue_p2: Optional[int] = None,
        disruption: Optional[str] = None,
        disruption_type: Optional[str] = None,
        horizons: Any = "5,15,30,60"
    ) -> Dict[str, Any]:
        """Fetches multi-horizon spatial zone safety predictions (5m, 15m, 30m, 60m)."""
        eff_disrupt = disruption or disruption_type or "none"
        eff_horizons = ",".join(str(h) for h in horizons) if isinstance(horizons, (list, tuple)) else str(horizons)
        params = {
            "population": population,
            "queue_p1": queue_p1,
            "queue_p2": queue_p2,
            "disruption": eff_disrupt,
            "horizons": eff_horizons
        }
        if self._check_backend():
            try:
                r = requests.get(f"{self.base_url}/predictive-safety/station/{station_id}", params=params, timeout=4.0)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
        from backend.routes.predictive_safety import get_station_risk_forecast
        return get_station_risk_forecast(
            station_id=station_id,
            population=population,
            queue_p1=queue_p1,
            queue_p2=queue_p2,
            disruption=eff_disrupt,
            horizons=eff_horizons
        )

    get_station_risk_forecast = get_predictive_station_forecast

    def get_predictive_alerts(self, station_id: Optional[str] = None, status_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieves active and historical predictive early-warning alerts."""
        params = {"station_id": station_id, "status_filter": status_filter}
        if self._check_backend():
            try:
                r = requests.get(f"{self.base_url}/predictive-safety/alerts", params=params, timeout=3.0)
                if r.status_code == 200:
                    return r.json().get("alerts", [])
            except Exception:
                pass
        from backend.routes.predictive_safety import get_predictive_alerts
        res = get_predictive_alerts(station_id=station_id, status_filter=status_filter)
        return res.get("alerts", [])

    def acknowledge_predictive_alert(self, alert_id: str, operator: str = "operator") -> Optional[Dict[str, Any]]:
        """Acknowledges a predictive alert with audit trail."""
        if self._check_backend():
            try:
                r = requests.post(f"{self.base_url}/predictive-safety/alerts/{alert_id}/acknowledge", timeout=3.0)
                if r.status_code == 200:
                    return r.json().get("alert")
            except Exception:
                pass
        from backend.services.predictive_safety_engine import predictive_safety_engine
        return predictive_safety_engine.acknowledge_alert(alert_id, operator=operator)

    def resolve_predictive_alert(self, alert_id: str, operator: str = "operator", notes: str = "") -> Optional[Dict[str, Any]]:
        """Resolves a predictive alert with intervention notes."""
        if self._check_backend():
            try:
                r = requests.post(
                    f"{self.base_url}/predictive-safety/alerts/{alert_id}/resolve",
                    json={"notes": notes},
                    timeout=3.0
                )
                if r.status_code == 200:
                    return r.json().get("alert")
            except Exception:
                pass
        from backend.services.predictive_safety_engine import predictive_safety_engine
        return predictive_safety_engine.resolve_alert(alert_id, operator=operator, notes=notes)

    def dismiss_predictive_alert(self, alert_id: str, operator: str = "operator", reason: str = "") -> Optional[Dict[str, Any]]:
        """Dismisses a predictive alert as false alarm."""
        if self._check_backend():
            try:
                r = requests.post(
                    f"{self.base_url}/predictive-safety/alerts/{alert_id}/dismiss",
                    json={"reason": reason},
                    timeout=3.0
                )
                if r.status_code == 200:
                    return r.json().get("alert")
            except Exception:
                pass
        from backend.services.predictive_safety_engine import predictive_safety_engine
        return predictive_safety_engine.dismiss_alert(alert_id, operator=operator, reason=reason)

    def run_counterfactual_simulation(
        self,
        station_id: str = "STN_001",
        scenario: str = "festival_surge",
        duration_steps: int = 40,
        seed: int = 301,
        initial_occupancy_pct: float = 65.0
    ) -> Dict[str, Any]:
        """Runs controlled 4-way counterfactual intervention comparison."""
        payload = {
            "station_id": station_id,
            "scenario": scenario,
            "duration_steps": duration_steps,
            "seed": seed,
            "initial_occupancy_pct": initial_occupancy_pct
        }
        if self._check_backend():
            try:
                r = requests.post(f"{self.base_url}/predictive-safety/counterfactual", json=payload, timeout=8.0)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
        from backend.simulation.intervention_engine import counterfactual_simulator
        return counterfactual_simulator.run_counterfactual_comparison(
            station_id=station_id,
            scenario=scenario,
            duration_steps=duration_steps,
            seed=seed,
            initial_occupancy_pct=initial_occupancy_pct
        )

    def get_station_spatial_zones(self, station_id: str = "STN_001") -> Dict[str, Any]:
        """Fetches authoritative spatial geometry and zone boundaries."""
        if self._check_backend():
            try:
                r = requests.get(f"{self.base_url}/predictive-safety/spatial-zones/{station_id}", timeout=2.5)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
        from backend.simulation.spatial_zone_model import get_station_spatial_config
        return get_station_spatial_config(station_id)

    get_spatial_zones = get_station_spatial_zones

    # ==========================================
    # Feature 11: Real-World Transport Data APIs
    # ==========================================

    def get_data_source_registry(self) -> List[Dict[str, Any]]:
        """Fetches registered transport data sources with provenance and freshness."""
        if self._check_backend():
            try:
                r = requests.get(f"{self.base_url}/real-world/registry", timeout=3.0)
                if r.status_code == 200:
                    return r.json().get("sources", [])
            except Exception:
                pass
        from backend.data_engineering.registry import get_all_registered_sources
        return get_all_registered_sources()

    def get_data_source_detail(self, source_id: str) -> Optional[Dict[str, Any]]:
        """Fetches metadata for a specific dataset source."""
        if self._check_backend():
            try:
                r = requests.get(f"{self.base_url}/real-world/registry/{source_id}", timeout=2.5)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
        from backend.data_engineering.registry import get_source_metadata
        return get_source_metadata(source_id)

    def get_real_geographic_network(self) -> Dict[str, Any]:
        """Fetches genuine geographic routes and stops for Bengaluru Metro."""
        if self._check_backend():
            try:
                r = requests.get(f"{self.base_url}/real-world/geo-network/bengaluru", timeout=3.0)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
        from backend.data_engineering.geo_network import (
            get_all_bengaluru_stations, BMRCL_PURPLE_LINE_STATIONS,
            BMRCL_GREEN_LINE_STATIONS, BMRCL_ROUTES
        )
        return {
            "city": "Bengaluru",
            "agency": "Bangalore Metro Rail Corporation Limited (BMRCL)",
            "routes": BMRCL_ROUTES,
            "stations_count": len(get_all_bengaluru_stations()),
            "purple_line_stations": BMRCL_PURPLE_LINE_STATIONS,
            "green_line_stations": BMRCL_GREEN_LINE_STATIONS,
            "interchanges": ["BMRCL_INT01"],
            "attribution": "© OpenStreetMap contributors, BMRCL data via OpenCity.in",
        }

    def get_real_stations(self, line: Optional[str] = None) -> List[Dict[str, Any]]:
        """Fetches unique real-world stations with coordinates."""
        if self._check_backend():
            try:
                params = {"line": line} if line and line != "All" else {}
                r = requests.get(f"{self.base_url}/real-world/geo-network/stations", params=params, timeout=2.5)
                if r.status_code == 200:
                    return r.json().get("stations", [])
            except Exception:
                pass
        from backend.data_engineering.geo_network import get_all_bengaluru_stations
        stations = get_all_bengaluru_stations()
        if line and line != "All":
            stations = [s for s in stations if s["line"] == line]
        return stations

    def get_real_ridership_summary(self) -> Dict[str, Any]:
        """Fetches summary metrics across genuine historical datasets."""
        if self._check_backend():
            try:
                r = requests.get(f"{self.base_url}/real-world/ridership/summary", timeout=2.5)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
        from backend.data_engineering.ridership_engine import RealWorldRidershipEngine
        return RealWorldRidershipEngine().get_summary_metrics()

    def get_real_ridership_rankings(self, top_n: int = 10) -> List[Dict[str, Any]]:
        """Fetches station volume rankings."""
        if self._check_backend():
            try:
                r = requests.get(f"{self.base_url}/real-world/ridership/rankings", params={"top_n": top_n}, timeout=2.5)
                if r.status_code == 200:
                    return r.json().get("rankings", [])
            except Exception:
                pass
        from backend.data_engineering.ridership_engine import RealWorldRidershipEngine
        return RealWorldRidershipEngine().get_station_rankings(top_n=top_n)

    def get_real_day_of_week_distribution(self, station: Optional[str] = None) -> List[Dict[str, Any]]:
        """Fetches day-of-week ridership distribution."""
        if self._check_backend():
            try:
                params = {"station": station} if station and station != "All Stations" else {}
                r = requests.get(f"{self.base_url}/real-world/ridership/day-of-week", params=params, timeout=2.5)
                if r.status_code == 200:
                    return r.json().get("distribution", [])
            except Exception:
                pass
        from backend.data_engineering.ridership_engine import RealWorldRidershipEngine
        return RealWorldRidershipEngine().get_day_of_week_distribution(station_name=station)

    def get_real_monthly_seasonality(self) -> List[Dict[str, Any]]:
        """Fetches monthly demand trends."""
        if self._check_backend():
            try:
                r = requests.get(f"{self.base_url}/real-world/ridership/monthly", timeout=2.5)
                if r.status_code == 200:
                    return r.json().get("monthly_seasonality", [])
            except Exception:
                pass
        from backend.data_engineering.ridership_engine import RealWorldRidershipEngine
        return RealWorldRidershipEngine().get_monthly_seasonality()

    def get_real_historical_anomalies(self, threshold_z: float = 2.5) -> List[Dict[str, Any]]:
        """Fetches identified outlier days."""
        if self._check_backend():
            try:
                r = requests.get(f"{self.base_url}/real-world/ridership/anomalies", params={"threshold_z": threshold_z}, timeout=2.5)
                if r.status_code == 200:
                    return r.json().get("anomalies", [])
            except Exception:
                pass
        from backend.data_engineering.ridership_engine import RealWorldRidershipEngine
        return RealWorldRidershipEngine().detect_historical_anomalies(threshold_z=threshold_z)

    def get_real_world_ml_evaluation(self, station: str = "Clark/Lake") -> Dict[str, Any]:
        """Fetches real-world ML forecasting evaluation and baseline comparisons."""
        if self._check_backend():
            try:
                r = requests.get(f"{self.base_url}/real-world/ml-evaluation", params={"station": station}, timeout=5.0)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
        from backend.data_engineering.real_world_ml import RealWorldMLEvaluator
        return RealWorldMLEvaluator(station_name=station).run_evaluation_experiment()

    def get_data_ingestion_audits(self) -> List[Dict[str, Any]]:
        """Fetches audit logs for recent ingestions."""
        if self._check_backend():
            try:
                r = requests.get(f"{self.base_url}/real-world/audits", timeout=2.5)
                if r.status_code == 200:
                    return r.json().get("audits", [])
            except Exception:
                pass
        db = SessionLocal()
        try:
            from backend.models.models import DataIngestionAudit
            audits = db.query(DataIngestionAudit).order_by(DataIngestionAudit.created_at.desc()).limit(20).all()
            return [
                {
                    "ingestion_id": a.ingestion_id,
                    "source_id": a.source_id,
                    "filename": a.filename,
                    "records_ingested": a.records_ingested,
                    "records_failed": a.records_failed,
                    "status": a.status,
                    "checksum": a.checksum,
                    "performed_by": a.performed_by,
                    "created_at": a.created_at.isoformat() if a.created_at else None,
                }
                for a in audits
            ]
        finally:
            db.close()


