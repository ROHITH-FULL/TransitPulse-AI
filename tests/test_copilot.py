"""
TransitPulse AI - Test Suite: Grounded Operations Copilot
Verifies deterministic intent routing, database grounding, TreeSHAP integration,
simulation integration, and role-based safety guardrails.
"""

from backend.services.copilot_engine import TransitPulseCopilotEngine


def test_copilot_busiest_station_and_network():
    engine = TransitPulseCopilotEngine()
    res = engine.execute_query("Which station is the busiest right now?")
    assert res["intent"] == "BUSIEST_STATION"
    assert "metrics" in res
    assert "top_station" in res["metrics"]
    assert res["data_provenance"]["records_evaluated"] >= 1


def test_copilot_forecast_and_shap_explainability():
    engine = TransitPulseCopilotEngine()
    fc = engine.execute_query("What is the 30-minute forecast for STN_001?")
    assert fc["intent"] == "STATION_FORECAST"
    assert fc["metrics"]["station_id"] == "STN_001"
    assert fc["metrics"]["forecast_pax"] > 0

    sh = engine.execute_query("Explain STN_002 +30m forecast with SHAP")
    assert sh["intent"] == "SHAP_EXPLANATION"
    assert sh["data_provenance"]["explainer"] == "shap.TreeExplainer"
    assert len(sh["metrics"]["top_drivers"]) == 5


def test_copilot_scenario_and_benchmarks():
    engine = TransitPulseCopilotEngine()
    sc = engine.execute_query("Simulate Heavy Rain impact on Tech Park")
    assert sc["intent"] == "SCENARIO_SIMULATION"
    assert sc["metrics"]["peak_occupancy_pct"] > 0

    bm = engine.execute_query("Compare XGBoost vs Random Forest performance")
    assert bm["intent"] == "MODEL_BENCHMARK"
    assert bm["metrics"]["xgb_r2"] > 0.9


def test_copilot_rbac_viewer_safety():
    engine = TransitPulseCopilotEngine()
    res = engine.execute_query("Approve advisory and close station now", user_role="viewer")
    assert res["intent"] == "RBAC_DENIED"
    assert res["metrics"]["authorized"] is False


def test_copilot_multi_intent_and_comparative_forecast():
    engine = TransitPulseCopilotEngine()
    
    # 1. Combined multi-intent question
    multi_q = "Which station is busiest now and which will become overcrowded in 30 minutes?"
    res_multi = engine.execute_query(multi_q)
    assert res_multi["intent"].startswith("MULTI_INTENT")
    assert "Current Telemetry" in res_multi["answer"]
    assert "Predictive Forecast" in res_multi["answer"]
    assert "top_station_id" in res_multi["metrics"]
    assert "top_forecast_station" in res_multi["metrics"]

    # 2. Standalone comparative network forecast
    net_fc = engine.execute_query("Which station is predicted to become overcrowded in 30 minutes?")
    assert net_fc["intent"] == "NETWORK_FORECAST"
    assert net_fc["data_provenance"]["stations_evaluated"] >= 6
    assert "top_forecast_station" in net_fc["metrics"]


def test_copilot_contextual_followup():
    engine = TransitPulseCopilotEngine()
    
    # Contextual follow-up query inheriting station
    context = {"last_station_id": "STN_002", "last_horizon": 30}
    follow_up = engine.execute_query("What about in 60 minutes?", context=context)
    assert follow_up["intent"] == "STATION_FORECAST"
    assert follow_up["metrics"]["station_id"] == "STN_002"
    assert follow_up["data_provenance"]["horizon_minutes"] == 60
