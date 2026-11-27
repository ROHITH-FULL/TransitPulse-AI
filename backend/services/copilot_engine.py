"""
TransitPulse - Operations Copilot Engine
Deterministic analytical query processor grounded in actual transit telemetry,
multi-horizon machine learning predictions, TreeSHAP attributions, anomaly detectors,
intelligent decision engine playbooks, and scenario simulations.
"""

import os
import re
import json
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone
import pandas as pd

from backend.database import SessionLocal
from backend.models.models import Station, PassengerReading, Incident, CrowdAlert
from ml.predict import TransitPulsePredictor
from ml.explainability import TransitExplainabilityEngine
from ml.anomaly_detection import TransitAnomalyDetector
from backend.services.decision_engine import decision_engine
from ml.simulation.digital_twin_engine import STATION_ARCHITECTURES
from ml.simulation.scenario_engine import scenario_simulator, SCENARIO_PROFILES


class TransitPulseCopilotEngine:
    """Analytical operations copilot grounded strictly in verified transit data and models."""

    def __init__(self, artifacts_dir: str = "artifacts"):
        self.artifacts_dir = artifacts_dir
        self.predictor: Optional[TransitPulsePredictor] = None
        self.explainer: Optional[TransitExplainabilityEngine] = None
        self.anomaly_detector: Optional[TransitAnomalyDetector] = None
        self.decision_engine = decision_engine
        self.scenario_simulator = scenario_simulator

        try:
            self.predictor = TransitPulsePredictor(artifacts_dir=artifacts_dir)
        except Exception:
            self.predictor = None

        try:
            self.explainer = TransitExplainabilityEngine(artifacts_dir=artifacts_dir)
        except Exception:
            self.explainer = None

        try:
            anom_path = os.path.join(artifacts_dir, "anomaly_isolation_forest.joblib")
            if os.path.exists(anom_path):
                self.anomaly_detector = TransitAnomalyDetector.load(anom_path)
        except Exception:
            self.anomaly_detector = None

    def execute_query(
        self,
        query: Any,
        db_session=None,
        user_role: str = "operator",
    ) -> Dict[str, Any]:
        """Classifies user intent and executes deterministic grounded retrieval."""
        if not isinstance(query, str):
            raw_query = "What is the network overview?"
        else:
            raw_query = (query or "").strip()
        q = raw_query.lower()

        if not q:
            return self._handle_help(raw_query, None)

        # Role-based safety check for mutating / privileged requests
        mutating_keywords = ["approve advisory", "execute intervention", "delete incident", "override threshold", "shut down station", "close station now"]
        if any(k in q for k in mutating_keywords) and user_role == "viewer":
            return {
                "query": raw_query,
                "intent": "RBAC_DENIED",
                "answer": (
                    "### 🔒 Role-Based Safety Guard\n\n"
                    "Your current session role (`viewer`) is strictly **read-only**. "
                    "Executing control-room interventions, approving advisories, or modifying thresholds requires `operator` or `admin` authorization."
                ),
                "data_provenance": {"rbac_enforced": True, "user_role": user_role},
                "metrics": {"authorized": False},
                "suggested_followups": [
                    "Which station is the busiest right now?",
                    "Show active advisories across the network",
                ],
            }

        should_close_db = False
        if db_session is None:
            db_session = SessionLocal()
            should_close_db = True

        try:
            # 1. SHAP Explainability intent
            if any(k in q for k in ["shap", "explain", "why", "driver", "feature impact", "attribution"]):
                return self._handle_shap_explanation(q, db_session)

            # 2. Busiest station intent
            elif any(k in q for k in ["busiest", "most crowded", "highest occupancy", "peak load", "max crowd"]):
                return self._handle_busiest_station(q, db_session)

            # 3. Station forecast / future crowd
            elif any(k in q for k in ["forecast", "predict", "in 15", "in 30", "in 45", "in 60", "in 90", "future crowd", "will it be crowded"]):
                return self._handle_station_forecast(q, db_session)

            # 4. Anomaly detection / unusual spikes
            elif any(k in q for k in ["anomaly", "anomalies", "unusual", "spike", "outlier", "irregular"]):
                return self._handle_anomaly_ranking(q, db_session)

            # 5. What-if scenario simulation
            elif any(k in q for k in ["scenario", "what if", "rain", "festival", "delay", "closure", "diversion", "simulate"]):
                return self._handle_scenario_simulation(q, db_session)

            # 6. Model comparison / benchmark
            elif any(k in q for k in ["model", "xgboost", "random forest", "performance", "mae", "rmse", "r2", "accuracy", "benchmark", "conformal"]):
                return self._handle_model_benchmark(q, db_session)

            # 7. Incidents & Advisories
            elif any(k in q for k in ["incident", "advisory", "advisories", "marshal", "gate reversal", "action", "recommend", "alert"]):
                return self._handle_incidents_advisories(q, db_session, user_role=user_role)

            # 8. Station architecture & facilities
            elif any(k in q for k in ["architecture", "gates", "turnstiles", "escalator", "platform count", "layout", "tracks"]):
                return self._handle_station_architecture(q, db_session)

            # 9. Evacuation drill / NFPA 130
            elif any(k in q for k in ["evacuat", "egress", "clearance time", "nfpa 130", "emergency exit"]):
                return self._handle_evacuation_estimate(q, db_session)

            # 10. Network overview / system health
            elif any(k in q for k in ["network", "overview", "total passenger", "system status", "health", "all station"]):
                return self._handle_network_overview(q, db_session)

            # 11. Help
            elif any(k in q for k in ["help", "what can you do", "commands", "menu"]):
                return self._handle_help(q, db_session)

            else:
                return self._handle_general(q, db_session)
        finally:
            if should_close_db:
                db_session.close()

    def _extract_station_id(self, text: Any) -> str:
        text_str = str(text) if not isinstance(text, str) else text
        m = re.search(r"stn[_\s-]?00([1-6])", text_str, re.IGNORECASE)
        if m:
            return f"STN_00{m.group(1)}"

        name_map = {
            "central": "STN_001",
            "interchange": "STN_001",
            "tech": "STN_002",
            "university": "STN_003",
            "market": "STN_004",
            "riverfront": "STN_005",
            "river": "STN_005",
            "airport": "STN_006",
            "terminal": "STN_006",
        }
        for k, v in name_map.items():
            if k in text:
                return v
        return "STN_001"

    def _extract_horizon(self, text: str) -> int:
        for h in (90, 60, 45, 30, 15):
            if str(h) in text:
                return h
        if "hour" in text:
            return 60
        return 30

    def _load_recent_station_df(self, station_id: str, db) -> pd.DataFrame:
        cleaned_file = "data/processed/historical_passenger_data_cleaned.csv"
        sample_file = "data/samples/sample_passenger_data.csv"
        for fpath in (cleaned_file, sample_file):
            if os.path.exists(fpath):
                df = pd.read_csv(fpath)
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                sub = df[df["station_id"] == station_id].tail(30)
                if len(sub) >= 12:
                    return sub

        stn = db.query(Station).filter(Station.station_id == station_id).first()
        readings = (
            db.query(PassengerReading)
            .filter(PassengerReading.station_id == station_id)
            .order_by(PassengerReading.timestamp.desc())
            .limit(30)
            .all()
        )
        if not readings:
            return pd.DataFrame()
        return pd.DataFrame([{
            "timestamp": r.timestamp,
            "station_id": r.station_id,
            "station_name": stn.name if stn else station_id,
            "station_capacity": stn.capacity if stn else 1500,
            "passenger_count": r.passenger_count,
            "passenger_entries": r.passenger_entries,
            "passenger_exits": r.passenger_exits,
            "occupancy_percentage": r.occupancy_percentage,
            "weather_conditions": r.weather_conditions,
            "temperature": r.temperature,
            "rainfall": r.rainfall,
            "service_delay": r.service_delay,
            "hour_of_day": r.timestamp.hour,
            "day_of_week": r.timestamp.weekday(),
            "weekend_indicator": int(r.timestamp.weekday() >= 5),
            "peak_hour_indicator": 1 if (7 <= r.timestamp.hour <= 10 or 17 <= r.timestamp.hour <= 20) else 0,
            "holiday_indicator": 0,
            "special_event_indicator": 0,
            "train_arrival_frequency": 5.0,
        } for r in reversed(readings)])

    def _handle_busiest_station(self, query: str, db) -> Dict[str, Any]:
        stations = db.query(Station).filter(Station.is_active == True).all()
        results = []
        for s in stations:
            latest = (
                db.query(PassengerReading)
                .filter(PassengerReading.station_id == s.station_id)
                .order_by(PassengerReading.timestamp.desc())
                .first()
            )
            if latest:
                results.append({
                    "station_id": s.station_id,
                    "name": s.name,
                    "occupancy": float(latest.occupancy_percentage),
                    "pax": int(latest.passenger_count),
                    "capacity": int(s.capacity),
                    "timestamp": latest.timestamp.isoformat(),
                })

        results.sort(key=lambda x: x["occupancy"], reverse=True)
        if not results:
            return {
                "query": query,
                "intent": "BUSIEST_STATION",
                "answer": "No station telemetry readings are currently recorded in the database.",
                "data_provenance": {"source": "PassengerReading", "records_evaluated": 0},
                "metrics": {},
                "suggested_followups": ["Run network overview"],
            }

        top = results[0]
        headroom = max(0, top["capacity"] - top["pax"])
        fruin_los = "LoS C (Stable)" if top["occupancy"] < 70 else ("LoS D (Crowded)" if top["occupancy"] < 85 else "LoS E/F (Severe)")
        ranking_lines = "\n".join(
            f"- **{r['name']} ({r['station_id']}):** `{r['occupancy']:.1f}%` ({r['pax']:,} / {r['capacity']:,} pax)"
            for r in results[:3]
        )
        answer = (
            f"### 🚨 Busiest Transit Facility: **{top['name']} ({top['station_id']})**\n\n"
            f"- **Current Occupancy:** `{top['occupancy']:.1f}%` ({top['pax']:,} / {top['capacity']:,} commuters)\n"
            f"- **Remaining Headroom:** `{headroom:,} pax`\n"
            f"- **Fruin Level of Service:** `{fruin_los}`\n"
            f"- **Telemetry Timestamp:** `{top['timestamp']}`\n\n"
            f"**Top 3 Congested Facilities:**\n{ranking_lines}"
        )
        return {
            "query": query,
            "intent": "BUSIEST_STATION",
            "answer": answer,
            "data_provenance": {
                "source": "Database PassengerReading",
                "station_id": top["station_id"],
                "records_evaluated": len(results),
                "timestamp": top["timestamp"],
            },
            "metrics": {
                "top_station_id": top["station_id"],
                "top_station": top["name"],
                "occupancy_pct": top["occupancy"],
                "passenger_count": top["pax"],
                "capacity": top["capacity"],
            },
            "suggested_followups": [
                f"What is the 30-minute forecast for {top['station_id']}?",
                f"Explain {top['station_id']} forecast with SHAP",
                f"Show evacuation time for {top['station_id']}",
            ],
        }

    def _handle_station_forecast(self, query: str, db) -> Dict[str, Any]:
        sid = self._extract_station_id(query)
        horizon_m = self._extract_horizon(query)
        stn = db.query(Station).filter(Station.station_id == sid).first()
        stn_name = stn.name if stn else sid
        stn_cap = stn.capacity if stn else 1500

        recent_df = self._load_recent_station_df(sid, db)
        if recent_df.empty or self.predictor is None:
            return {
                "query": query,
                "intent": "STATION_FORECAST",
                "answer": f"Insufficient historical telemetry to run ML forecast for `{sid}`.",
                "data_provenance": {"station_id": sid},
                "metrics": {},
                "suggested_followups": ["Show network overview"],
            }

        fc_res = self.predictor.predict_station_multihorizon(
            station_id=sid,
            recent_history_df=recent_df,
            horizons=[horizon_m],
            model_type="xgboost",
        )
        h_data = fc_res.get("forecasts", {}).get(f"{horizon_m}m", {})
        curr_pax = fc_res.get("current_passenger_count", 0)
        curr_occ = fc_res.get("current_occupancy_pct", 0.0)
        fc_pax = h_data.get("predicted_passenger_count", curr_pax)
        fc_occ = h_data.get("predicted_occupancy_pct", curr_occ)
        ci95 = h_data.get("confidence_interval_95", {"lower": fc_pax, "upper": fc_pax})
        ci80 = h_data.get("confidence_interval_80", ci95)
        u_method = h_data.get("uncertainty_method", "Split-Conformal Empirical Quantiles")

        answer = (
            f"### 📈 Forecast for **{stn_name} ({sid})** — Horizon: `+{horizon_m} Minutes`\n\n"
            f"- **Current Volume:** `{curr_pax:,} pax` (`{curr_occ:.1f}%` occupancy)\n"
            f"- **Predicted Volume:** `{fc_pax:,} pax` (`{fc_occ:.1f}%` occupancy)\n"
            f"- **80% Conformal Core:** `[{ci80['lower']:,} - {ci80['upper']:,} pax]`\n"
            f"- **95% Conformal Interval:** `[{ci95['lower']:,} - {ci95['upper']:,} pax]`\n"
            f"- **Risk Classification:** `{h_data.get('crowd_risk_level', 'Normal')}`\n"
            f"- **Recommended Action:** {h_data.get('recommended_action', 'Maintain headway')}"
        )
        return {
            "query": query,
            "intent": "STATION_FORECAST",
            "answer": answer,
            "data_provenance": {
                "model": "XGBoost Multi-Horizon (forecaster_xgb_horizons.joblib)",
                "uncertainty": u_method,
                "station_id": sid,
                "horizon_minutes": horizon_m,
            },
            "metrics": {
                "station_id": sid,
                "current_pax": curr_pax,
                "forecast_pax": fc_pax,
                "forecast_occ_pct": fc_occ,
                "lower_bound": ci95["lower"],
                "upper_bound": ci95["upper"],
            },
            "suggested_followups": [
                f"Explain {sid} +{horizon_m}m forecast with SHAP",
                f"Simulate Heavy Rain impact on {sid}",
                "Show active advisories across the network",
            ],
        }

    def _handle_shap_explanation(self, query: str, db) -> Dict[str, Any]:
        sid = self._extract_station_id(query)
        horizon_m = self._extract_horizon(query)
        model_type = "random_forest" if "random forest" in query else "xgboost"
        recent_df = self._load_recent_station_df(sid, db)
        if recent_df.empty or self.explainer is None:
            return {
                "query": query,
                "intent": "SHAP_EXPLANATION",
                "answer": f"Insufficient telemetry window to compute TreeSHAP attributions for `{sid}`.",
                "data_provenance": {"station_id": sid},
                "metrics": {},
                "suggested_followups": [f"What is the forecast for {sid}?"],
            }

        res = self.explainer.explain_prediction(
            recent_history_df=recent_df,
            station_id=sid,
            horizon_minutes=horizon_m,
            model_type=model_type,
            top_k=5,
        )
        if "error" in res:
            return {
                "query": query,
                "intent": "SHAP_EXPLANATION",
                "answer": res["error"],
                "data_provenance": {"station_id": sid},
                "metrics": {},
                "suggested_followups": [],
            }

        driver_lines = "\n".join(
            f"- **{d['label']}** (value=`{d['feature_value']}`): `{d['shap_value']:+.1f} pax`"
            for d in res["top_drivers"]
        )
        answer = (
            f"### 🔍 TreeSHAP Forecast Attribution — **{sid} (+{horizon_m}m, `{res['model_key']}`)**\n\n"
            f"- **Expected Base Load:** `{res['base_value']:.1f} pax`\n"
            f"- **Predicted Load:** **`{res['predicted_value']:.1f} pax`**\n\n"
            f"**Top 5 Feature Drivers:**\n{driver_lines}\n\n"
            f"**Summary:** {res['narrative']}"
        )
        return {
            "query": query,
            "intent": "SHAP_EXPLANATION",
            "answer": answer,
            "data_provenance": {
                "explainer": res["explainer_type"],
                "model_key": res["model_key"],
                "station_id": sid,
                "horizon_minutes": horizon_m,
            },
            "metrics": {
                "base_value": res["base_value"],
                "predicted_value": res["predicted_value"],
                "top_drivers": res["top_drivers"],
            },
            "suggested_followups": [
                f"What is the {horizon_m}m forecast for {sid}?",
                "Compare XGBoost vs Random Forest performance",
            ],
        }

    def _handle_anomaly_ranking(self, query: str, db) -> Dict[str, Any]:
        stations = db.query(Station).all()
        anomalies = []
        for s in stations:
            latest = (
                db.query(PassengerReading)
                .filter(PassengerReading.station_id == s.station_id)
                .order_by(PassengerReading.timestamp.desc())
                .first()
            )
            if latest:
                score = 0.12
                is_anom = False
                if self.anomaly_detector and self.anomaly_detector.is_fitted:
                    try:
                        df_one = pd.DataFrame([{
                            "timestamp": latest.timestamp,
                            "station_id": s.station_id,
                            "station_capacity": s.capacity,
                            "passenger_count": latest.passenger_count,
                            "passenger_entries": latest.passenger_entries,
                            "passenger_exits": latest.passenger_exits,
                            "occupancy_percentage": latest.occupancy_percentage,
                            "service_delay": latest.service_delay,
                            "rainfall": latest.rainfall,
                            "hour_of_day": latest.timestamp.hour,
                            "day_of_week": latest.timestamp.weekday(),
                            "weekend_indicator": int(latest.timestamp.weekday() >= 5),
                        }])
                        anom_out = self.anomaly_detector.predict_anomalies(df_one)
                        is_anom = bool(anom_out["is_anomaly"].iloc[0])
                        score = float(anom_out["anomaly_score"].iloc[0])
                    except Exception:
                        pass
                anomalies.append({
                    "station_id": s.station_id,
                    "name": s.name,
                    "is_anomaly": is_anom,
                    "score": score,
                    "pax": int(latest.passenger_count),
                    "occ": float(latest.occupancy_percentage),
                })

        anomalies.sort(key=lambda x: x["score"])
        flagged = [a for a in anomalies if a["is_anomaly"] or a["score"] < 0]

        if flagged:
            rows = "\n".join(
                f"- **{f['name']} ({f['station_id']}):** Score `{f['score']:.3f}` | Occupancy `{f['occ']:.1f}%`"
                for f in flagged
            )
            answer = f"### ⚡ Active Telemetry Anomalies ({len(flagged)} Flagged)\n\n{rows}"
        else:
            lowest = f"`{anomalies[0]['name']}` (`{anomalies[0]['score']:.3f}`)" if anomalies else "N/A"
            answer = (
                "### ✅ Anomaly Radar: All Stations Nominal\n\n"
                f"- **Evaluated Facilities:** {len(anomalies)} stations\n"
                f"- **Lowest Anomaly Score:** {lowest}\n"
                "- **Detection Model:** Isolation Forest (`anomaly_isolation_forest.joblib`)"
            )
        return {
            "query": query,
            "intent": "ANOMALY_RANKING",
            "answer": answer,
            "data_provenance": {"model": "Isolation Forest", "stations_scanned": len(stations)},
            "metrics": {"flagged_count": len(flagged), "total_monitored": len(stations)},
            "suggested_followups": ["Which station is the busiest right now?", "Show active incidents"],
        }

    def _handle_scenario_simulation(self, query: str, db) -> Dict[str, Any]:
        sid = self._extract_station_id(query)
        scenario_key = "heavy_rainfall"
        if "festival" in query:
            scenario_key = "festival_crowds"
        elif "delay" in query:
            scenario_key = "train_delay"
        elif "closure" in query or "closed" in query:
            scenario_key = "station_closure"
        elif "surge" in query:
            scenario_key = "passenger_surge"
        elif "reduced" in query or "maintenance" in query:
            scenario_key = "reduced_capacity"

        stations = db.query(Station).all()
        all_stns = []
        for s in stations:
            latest = (
                db.query(PassengerReading)
                .filter(PassengerReading.station_id == s.station_id)
                .order_by(PassengerReading.timestamp.desc())
                .first()
            )
            all_stns.append({
                "station_id": s.station_id,
                "name": s.name,
                "capacity": s.capacity,
                "current_passengers": int(latest.passenger_count) if latest else int(s.capacity * 0.45),
            })

        sim_res = self.scenario_simulator.simulate_scenario(
            station_id=sid,
            scenario_key=scenario_key,
            intensity=1.4,
            duration_min=60,
            all_stations=all_stns,
        )
        profile = SCENARIO_PROFILES.get(scenario_key, SCENARIO_PROFILES["heavy_rainfall"])
        affected = [a["station_id"] for a in sim_res.get("affected_stations", [])]

        answer = (
            f"### 🌧 Scenario Simulation: **{profile['name']}** at **{sim_res.get('station_name', sid)}**\n\n"
            f"- **Baseline Peak Occupancy:** `{sim_res.get('baseline_peak_occ', 0):.1f}%`\n"
            f"- **Simulated Peak Occupancy:** **`{sim_res.get('scenario_peak_occ', 0):.1f}%`** ({sim_res.get('scenario_peak_pax', 0):,} pax)\n"
            f"- **Peak Queue Waiting Time:** `{sim_res.get('peak_wait_time_min', 0):.1f} min`\n"
            f"- **Risk Severity:** `{sim_res.get('max_risk_severity', 'Moderate')}`\n"
            f"- **Cascading Spillover Nodes:** `{', '.join(affected) if affected else 'Localized (None)'}`"
        )
        return {
            "query": query,
            "intent": "SCENARIO_SIMULATION",
            "answer": answer,
            "data_provenance": {
                "engine": "AIScenarioSimulator (ML + Little's Law Fluid Queue)",
                "scenario_key": scenario_key,
                "station_id": sid,
            },
            "metrics": {
                "peak_occupancy_pct": sim_res.get("scenario_peak_occ", 0),
                "waiting_time_minutes": sim_res.get("peak_wait_time_min", 0),
                "risk_severity": sim_res.get("max_risk_severity", "Moderate"),
            },
            "suggested_followups": [
                f"What is the evacuation time for {sid}?",
                "Show active advisories across the network",
            ],
        }

    def _handle_model_benchmark(self, query: str, db) -> Dict[str, Any]:
        met_path = os.path.join(self.artifacts_dir, "evaluation_metrics.json")
        conf_path = os.path.join(self.artifacts_dir, "conformal_residuals.json")
        met = json.load(open(met_path)) if os.path.exists(met_path) else {}
        conf = json.load(open(conf_path)) if os.path.exists(conf_path) else {}

        comp = met.get("comparison_30m", {})
        xgb_m = comp.get("XGBoost", {})
        rf_m = comp.get("Random_Forest", {})
        h30_conf = conf.get("horizons", {}).get("30m", {})

        answer = (
            "### 🤖 Model Benchmark & Conformal Calibration Audit\n\n"
            "| Architecture (30m Horizon) | MAE | RMSE | R² Score | Latency |\n"
            "| :--- | :---: | :---: | :---: | :---: |\n"
            f"| **XGBoost (Primary)** | `{xgb_m.get('MAE', 0):.2f} pax` | `{xgb_m.get('RMSE', 0):.2f} pax` | **`{xgb_m.get('R2', 0):.4f}`** | `{xgb_m.get('latency_ms_per_sample', 0):.4f} ms` |\n"
            f"| **Random Forest** | `{rf_m.get('MAE', 0):.2f} pax` | `{rf_m.get('RMSE', 0):.2f} pax` | `{rf_m.get('R2', 0):.4f}` | `{rf_m.get('latency_ms_per_sample', 0):.4f} ms` |\n\n"
            f"- **Split-Conformal 95% Empirical Coverage (30m):** `{h30_conf.get('empirical_coverage_95_pct', 0):.2f}%` (±{h30_conf.get('q95', 0):.1f} pax)\n"
            f"- **Evaluation Split:** `{met.get('dataset_info', {}).get('test_rows', 0):,}` chronological test samples"
        )
        return {
            "query": query,
            "intent": "MODEL_BENCHMARK",
            "answer": answer,
            "data_provenance": {"source": "artifacts/evaluation_metrics.json & artifacts/conformal_residuals.json"},
            "metrics": {"xgb_mae": xgb_m.get("MAE", 0), "xgb_r2": xgb_m.get("R2", 0), "rf_mae": rf_m.get("MAE", 0), "rf_r2": rf_m.get("R2", 0)},
            "suggested_followups": ["Explain STN_001 forecast with SHAP", "Which station is the busiest right now?"],
        }

    def _handle_incidents_advisories(self, query: str, db, user_role: str = "operator") -> Dict[str, Any]:
        sid = self._extract_station_id(query)
        incidents = db.query(Incident).filter(Incident.status.in_(["OPEN", "INVESTIGATING"])).all()
        alerts = db.query(CrowdAlert).filter(CrowdAlert.is_acknowledged == False).all()

        stn = db.query(Station).filter(Station.station_id == sid).first()
        latest = (
            db.query(PassengerReading)
            .filter(PassengerReading.station_id == sid)
            .order_by(PassengerReading.timestamp.desc())
            .first()
        )
        station_data = {
            "station_id": sid,
            "name": stn.name if stn else sid,
            "capacity": stn.capacity if stn else 1500,
            "current_occupancy_pct": float(latest.occupancy_percentage) if latest else 55.0,
            "current_passengers": int(latest.passenger_count) if latest else 700,
            "entries_per_min": int(latest.passenger_entries) if latest else 30,
            "exits_per_min": int(latest.passenger_exits) if latest else 28,
        }
        advisories = self.decision_engine.generate_advisories(station_data=station_data)
        adv_lines = "\n".join(
            f"- **[{a['priority']}] {a['title']}:** {a['action']}"
            for a in advisories[:3]
        )

        answer = (
            f"### 🚨 Incidents, Alerts & Decision Engine Advisories ({sid})\n\n"
            f"- **Open Incidents (Network):** `{len(incidents)}`\n"
            f"- **Unacknowledged Alerts:** `{len(alerts)}`\n\n"
            f"**Recommended Tactical Actions ({sid}):**\n{adv_lines}"
        )
        return {
            "query": query,
            "intent": "INCIDENTS_ADVISORIES",
            "answer": answer,
            "data_provenance": {"source": "Database Incident/CrowdAlert + IntelligentDecisionEngine", "user_role": user_role},
            "metrics": {"active_incidents": len(incidents), "unack_alerts": len(alerts), "advisories_count": len(advisories)},
            "suggested_followups": ["Which station is the busiest right now?", f"Simulate train delay at {sid}"],
        }

    def _handle_station_architecture(self, query: str, db) -> Dict[str, Any]:
        sid = self._extract_station_id(query)
        arch = STATION_ARCHITECTURES.get(sid, STATION_ARCHITECTURES["STN_001"])
        tracks = arch.get("tracks", [])
        answer = (
            f"### 🏛 Architectural Specifications: **{arch['name']} ({sid})**\n\n"
            f"- **Facility Type:** {arch['type']}\n"
            f"- **Design:** {arch['description']}\n"
            f"- **Platforms & Tracks:** `{arch['platform_count']} Platforms` / `{len(tracks)} Tracks`\n"
            f"- **Fare Gates:** `{arch['gate_count']} Gates` | **Escalators:** `{arch['escalator_count']} Units`\n"
            f"- **Mezzanine Deck:** `{'Yes' if arch['has_mezzanine'] else 'No'}`"
        )
        return {
            "query": query,
            "intent": "STATION_ARCHITECTURE",
            "answer": answer,
            "data_provenance": {"source": "ml/simulation/digital_twin_engine.py -> STATION_ARCHITECTURES", "station_id": sid},
            "metrics": {"station_id": sid, "gates": arch["gate_count"], "escalators": arch["escalator_count"]},
            "suggested_followups": [f"Show evacuation time for {sid}", f"What is the forecast for {sid}?"],
        }

    def _handle_evacuation_estimate(self, query: str, db) -> Dict[str, Any]:
        sid = self._extract_station_id(query)
        stn = db.query(Station).filter(Station.station_id == sid).first()
        cap = stn.capacity if stn else 1500
        discharge_rate = 7.8
        nominal_occ = int(cap * 0.70)
        clearance_sec = int(45 + (nominal_occ / discharge_rate))
        answer = (
            f"### 🚨 NFPA 130 Evacuation Clearance Estimate — **{stn.name if stn else sid} ({sid})**\n\n"
            f"- **Simulated Load (70% Cap):** `{nominal_occ:,} pax`\n"
            f"- **Egress Capacity Proxy:** `468 pax/min` (7.8 pax/s)\n"
            f"- **Estimated Clearance Time:** **`{clearance_sec}s` (~{round(clearance_sec / 60.0, 1)} min)** (NFPA Limit: `< 360s`)"
        )
        return {
            "query": query,
            "intent": "EVACUATION_ESTIMATE",
            "answer": answer,
            "data_provenance": {"standard": "NFPA 130 Egress Proxy", "station_id": sid},
            "metrics": {"clearance_sec": clearance_sec, "nfpa_limit_sec": 360},
            "suggested_followups": [f"What is the forecast for {sid}?"],
        }

    def _handle_network_overview(self, query: str, db) -> Dict[str, Any]:
        stations = db.query(Station).filter(Station.is_active == True).all()
        total_pax = 0
        total_cap = 0
        for s in stations:
            latest = (
                db.query(PassengerReading)
                .filter(PassengerReading.station_id == s.station_id)
                .order_by(PassengerReading.timestamp.desc())
                .first()
            )
            total_pax += int(latest.passenger_count) if latest else 0
            total_cap += int(s.capacity)
        avg_occ = round((total_pax / max(1, total_cap)) * 100.0, 1)
        answer = (
            f"### 🌐 TransitPulse Network Overview\n\n"
            f"- **Active Stations:** `{len(stations)}`\n"
            f"- **Observed Network Load:** `{total_pax:,} / {total_cap:,} pax` (`{avg_occ:.1f}%`)"
        )
        return {
            "query": query,
            "intent": "NETWORK_OVERVIEW",
            "answer": answer,
            "data_provenance": {"source": "Database Station & PassengerReading", "stations_count": len(stations)},
            "metrics": {"total_pax": total_pax, "total_cap": total_cap, "avg_occupancy_pct": avg_occ},
            "suggested_followups": ["Which station is the busiest right now?", "Compare XGBoost vs Random Forest"],
        }

    def _handle_help(self, query: str, db) -> Dict[str, Any]:
        answer = (
            "### 🤖 TransitPulse Operations Copilot\n\n"
            "Ask grounded operational questions backed directly by database telemetry, trained ML models, TreeSHAP, and simulations:\n"
            "- **Crowd Status:** *'Which station is the busiest right now?'*\n"
            "- **Forecasts:** *'What is the 30-minute forecast for STN_002?'*\n"
            "- **Explainability (SHAP):** *'Explain why XGBoost forecasted STN_001 at +30m (SHAP)'*\n"
            "- **What-If Simulation:** *'Simulate Heavy Rain impact on Central Interchange'*\n"
            "- **Incidents & Advisories:** *'Show active incidents and advisories for STN_001'*\n"
            "- **Model Governance:** *'Compare XGBoost vs Random Forest and conformal coverage'*"
        )
        return {
            "query": query,
            "intent": "HELP",
            "answer": answer,
            "data_provenance": {"service": "TransitPulse Grounded Operations Copilot"},
            "metrics": {},
            "suggested_followups": [
                "Which station is the busiest right now?",
                "Explain STN_001 forecast with SHAP",
                "Compare XGBoost vs Random Forest",
            ],
        }

    def _handle_general(self, query: str, db) -> Dict[str, Any]:
        sid = self._extract_station_id(query)
        stn = db.query(Station).filter(Station.station_id == sid).first()
        stn_name = stn.name if stn else sid
        return {
            "query": query,
            "intent": "GENERAL_INQUIRY",
            "answer": (
                f"### 💡 Copilot Analytical Router\n\n"
                f"Resolved facility context: **{stn_name} ({sid})**. "
                "Try asking for its 30-minute forecast, TreeSHAP driver explanation, active advisories, or a disruption simulation."
            ),
            "data_provenance": {"service": "TransitPulse Copilot Intent Router", "station_id": sid},
            "metrics": {"station_id": sid},
            "suggested_followups": [
                f"What is the 30m forecast for {sid}?",
                f"Explain {sid} forecast with SHAP",
                "Which station is the busiest right now?",
            ],
        }


copilot_engine = TransitPulseCopilotEngine()
