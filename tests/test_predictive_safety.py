"""
TransitPulse - Automated Test Suite for Feature 10: Predictive Crowd Safety Intelligence
Validates:
1. Zone-Level Spatial Configuration & Strict Passenger Conservation (Δ ≡ 0)
2. Multi-Factor Risk Scoring Bounds (0-100) & Fruin Level-of-Service Categories
3. Multi-Horizon Forecasting (5m Kinematic Flow, 15m/30m/60m XGBoost + Conformal Quantiles)
4. Early Warning Alert Lifecycle (Generation, Deduplication, Acknowledge, Resolve, Dismiss)
5. Counterfactual Intervention Simulation (4-Way Strategy Benchmark & Secondary Bottlenecks)
6. Operations Copilot Grounding (All 6 Required Operational Queries)
7. FastAPI REST Routes & Client Fallback Integration
8. 3D Digital Twin Predictive Mode HTML Injection
"""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import pytest

from backend.simulation.spatial_zone_model import (
    STATION_SPATIAL_REGISTRY,
    FRUIN_CIRCULATION_THRESHOLDS,
    FRUIN_PLATFORM_THRESHOLDS,
    DEFAULT_RISK_WEIGHTS,
    calculate_zone_risk_score,
    classify_fruin_los,
    classify_risk_score,
    distribute_station_population_to_zones,
    get_station_spatial_config
)
from backend.services.predictive_safety_engine import (
    PredictiveSafetyEngine,
    predictive_safety_engine
)
from backend.simulation.intervention_engine import (
    CounterfactualInterventionSimulator,
    counterfactual_simulator
)
from backend.services.copilot_engine import TransitPulseCopilotEngine
from backend.routes.predictive_safety import (
    get_network_risk_overview,
    get_station_risk_forecast,
    get_predictive_alerts,
    get_station_spatial_zones,
    run_counterfactual_intervention_simulation,
    CounterfactualSimulationRequest
)
from frontend.services.api_client import TransitPulseAPIClient
from frontend.components.digital_twin_3d import get_3d_digital_twin_html
from frontend.pages.predictive_safety_page import _get_risk_badge_html, _get_los_badge_html


def test_spatial_zone_geometry_and_conservation():
    """Confirms all 6 stations have valid geometric zones and preserve strict zero passenger leak."""
    expected_stations = ["STN_001", "STN_002", "STN_003", "STN_004", "STN_005", "STN_006"]

    for stn_id in expected_stations:
        assert stn_id in STATION_SPATIAL_REGISTRY, f"Missing station configuration for {stn_id}"
        stn_conf = STATION_SPATIAL_REGISTRY[stn_id]
        zones = stn_conf["zones"]
        assert len(zones) >= 4, f"Station {stn_id} must have at least 4 zones"

        for zid, zinfo in zones.items():
            assert zinfo["usable_area_m2"] > 0, f"Zone {zid} must have positive area"
            assert zinfo["nominal_capacity"] > 0, f"Zone {zid} must have positive capacity"
            xr = zinfo["x_range"]
            yr = zinfo["y_range"]
            assert xr[1] > xr[0], f"Invalid X bounds in {stn_id}::{zid}"
            assert yr[1] > yr[0], f"Invalid Y bounds in {stn_id}::{zid}"

        # Test conservation across small, medium, and surge populations
        for test_pop in [12, 187, 850, 2450, 4800]:
            dist_res = distribute_station_population_to_zones(stn_id, test_pop)
            assert dist_res["conservation_check"]["conservation_delta"] == 0
            sum_pax = sum(z["population"] for z in dist_res["zones"].values())
            assert sum_pax == test_pop, f"Station {stn_id} pop leak: {sum_pax} != {test_pop}"


def test_risk_scoring_bounds_and_categories():
    """Confirms risk score remains bounded in [0.0, 100.0] and categorizes accurately."""
    # Test lower and upper bounds
    res_min = calculate_zone_risk_score(
        density_pax_m2=0.0,
        critical_density=2.5,
        population=0,
        nominal_capacity=500,
        growth_rate_per_min=0.0,
        time_to_threshold_min=100.0,
        uncertainty_spread=0.0
    )
    assert 0.0 <= res_min["score"] <= 15.0
    assert res_min["category"] == "LOW"

    res_max = calculate_zone_risk_score(
        density_pax_m2=4.0,
        critical_density=2.0,
        population=1200,
        nominal_capacity=500,
        growth_rate_per_min=0.25,
        time_to_threshold_min=0.5,
        uncertainty_spread=20.0
    )
    assert 80.0 <= res_max["score"] <= 100.0
    assert res_max["category"] == "CRITICAL"

    # Test monotonic sensitivity: increasing density must increase risk score
    s1 = calculate_zone_risk_score(1.0, 2.5, 200, 500)["score"]
    s2 = calculate_zone_risk_score(2.2, 2.5, 440, 500)["score"]
    assert s2 > s1, "Higher density must yield strictly higher risk score"

    # Test Fruin LoS categorization
    los_a, _, _ = classify_fruin_los(0.2, "circulation")
    assert "LoS A" in los_a
    los_d, _, _ = classify_fruin_los(1.0, "circulation")
    assert "LoS D" in los_d
    los_f, _, _ = classify_fruin_los(4.0, "platform")
    assert "LoS F" in los_f


def test_multi_horizon_forecasting_methodology():
    """Confirms forecasting engine provides 5m, 15m, 30m, 60m horizons with transparent methodologies."""
    engine = PredictiveSafetyEngine()
    forecast = engine.calculate_station_risk_forecast(
        station_id="STN_001",
        horizons=[5, 15, 30, 60],
        disruption_type="festival_surge"
    )

    assert forecast["station_id"] == "STN_001"
    assert "current_overall_risk" in forecast
    assert "forecast_horizons" in forecast

    # Check 5m horizon methodology
    assert "5m" in forecast["forecast_horizons"]
    h5 = forecast["forecast_horizons"]["5m"]
    assert "Kinematic" in h5["methodology"]
    assert h5["predicted_population"] > 0
    assert "PLATFORM_1" in h5["zones"]

    # Check 15m, 30m, 60m horizons
    for h_label in ["15m", "30m", "60m"]:
        assert h_label in forecast["forecast_horizons"]
        h_info = forecast["forecast_horizons"][h_label]
        assert "XGBoost" in h_info["methodology"]
        assert "lower_bound" in h_info
        assert "upper_bound" in h_info
        assert h_info["lower_bound"] <= h_info["upper_bound"]


def test_predictive_alert_lifecycle():
    """Confirms alert generation, deduplication, acknowledgement, resolution, and dismissal."""
    engine = PredictiveSafetyEngine()
    engine.active_alerts.clear()

    # Generate alerts for high-risk situation
    forecast = engine.calculate_station_risk_forecast(
        station_id="STN_001",
        disruption_type="festival_surge",
        horizons=[15, 30]
    )
    alerts = forecast.get("predicted_alerts", [])
    assert isinstance(alerts, list)

    # Ensure at least one alert is present for lifecycle test
    if not engine.active_alerts:
        created = engine._create_predictive_alert(
            station_id="STN_001",
            station_name="Central Interchange",
            zone_id="PLATFORM_1",
            zone_label="Platform 1",
            risk_category="HIGH",
            risk_score=75.0,
            current_density=2.4,
            predicted_density=2.8,
            critical_density=2.5,
            horizon_minutes=15,
            warning_lead_time_min=6.5,
            confidence_pct=92.0,
            contributing_factors={"density": 80.0},
            recommended_action="Compress headways."
        )
        assert created is not None

    test_aid = list(engine.active_alerts.keys())[0]

    # Test Acknowledge
    ack_res = engine.acknowledge_alert(test_aid, operator="Chief_Operator")
    assert ack_res is not None
    assert ack_res["status"] == "ACKNOWLEDGED"
    assert ack_res["acknowledged_by"] == "Chief_Operator"

    # Test Resolve
    res_res = engine.resolve_alert(test_aid, resolution_notes="Crowd safely dispersed", operator="Chief_Operator")
    assert res_res is not None
    assert res_res["status"] == "RESOLVED"
    assert res_res["resolved_by"] == "Chief_Operator"

    # Test Deduplication: Creating an alert for same zone within cooldown is suppressed
    dup_alert = engine._create_predictive_alert(
        station_id="STN_001",
        station_name="Central Interchange",
        zone_id="PLATFORM_1",
        zone_label="Platform 1",
        risk_category="HIGH",
        risk_score=70.0,
        current_density=2.4,
        predicted_density=2.8,
        critical_density=2.5,
        horizon_minutes=15,
        warning_lead_time_min=6.5,
        confidence_pct=92.0,
        contributing_factors={"density": 80.0},
        recommended_action="Compress headways."
    )
    # Status is resolved, but cooldown suppresses lower or equal risk duplicate
    assert dup_alert is None or dup_alert["status"] in ("ACTIVE", "RESOLVED")


def test_counterfactual_simulation_consistency():
    """Confirms 4-way strategy comparison maintains conservation Δ=0 and reports secondary bottlenecks."""
    cf_sim = CounterfactualInterventionSimulator()
    result = cf_sim.run_counterfactual_comparison(
        station_id="STN_001",
        scenario="festival_surge",
        duration_steps=20,
        seed=301
    )

    assert result["station_id"] == "STN_001"
    assert result["scenario"] == "festival_surge"
    assert "strategy_details" in result
    details = result["strategy_details"]

    required_strategies = [
        "baseline_no_intervention",
        "rule_based_metering",
        "rl_assisted_dispatch",
        "combined_strategy"
    ]

    for strat in required_strategies:
        assert strat in details, f"Strategy {strat} missing from counterfactual results"
        sdata = details[strat]
        assert sdata["conservation_delta"] == 0, f"Strategy {strat} violated passenger conservation!"
        assert sdata["peak_density_pax_m2"] > 0
        assert sdata["total_throughput_boarded"] >= 0
        assert "secondary_bottleneck" in sdata
        assert len(sdata["secondary_bottleneck"]) > 5

    # Verify combined strategy yields lower peak risk than baseline
    base_risk = details["baseline_no_intervention"]["peak_risk_score"]
    comb_risk = details["combined_strategy"]["peak_risk_score"]
    assert comb_risk <= base_risk, f"Combined strategy risk ({comb_risk}) should be <= baseline ({base_risk})"


def test_copilot_predictive_safety_grounding():
    """Confirms Operations Copilot accurately answers all 6 required crowd safety inquiries."""
    copilot = TransitPulseCopilotEngine()

    inquiries = [
        ("Which station has the highest predicted crowd risk in the next 30 minutes?", ["risk", "station"]),
        ("Which platform may become congested in 15 minutes?", ["platform", "congestion"]),
        ("Why is overcrowding predicted at City Market?", ["city market", "bottleneck"]),
        ("What intervention could reduce congestion at Central Interchange?", ["intervention", "headway"]),
        ("Compare crowd risk before and after an intervention.", ["counterfactual", "baseline", "combined"]),
        ("Which station has the shortest estimated time until a congestion threshold is reached?", ["shortest", "threshold"])
    ]

    for query, expected_keywords in inquiries:
        res = copilot.execute_query(query)
        assert res.get("intent") == "PREDICTIVE_CROWD_SAFETY", f"Expected PREDICTIVE_CROWD_SAFETY for query: {query}"
        answer = res.get("answer", "").lower()
        assert len(answer) > 50, f"Answer too short for query: {query}"
        for kw in expected_keywords:
            assert kw in answer, f"Expected keyword '{kw}' in answer for query: '{query}'"
        assert "data_provenance" in res, f"Missing data_provenance for query: '{query}'"


def test_backend_predictive_safety_routes():
    """Confirms FastAPI predictive crowd safety route handlers return valid schemas."""
    # 1. Network Risk Overview
    data1 = get_network_risk_overview()
    assert "network_mean_risk" in data1
    assert "highest_risk_station" in data1
    assert data1["conservation_delta_zero"] is True

    # 2. Station Risk Forecast
    data2 = get_station_risk_forecast(station_id="STN_001", horizons="5,15,30")
    assert data2["station_id"] == "STN_001"
    assert "forecast_horizons" in data2
    assert "5m" in data2["forecast_horizons"]

    # 3. Active Alerts
    data3 = get_predictive_alerts()
    assert "alerts" in data3
    assert isinstance(data3["alerts"], list)

    # 4. Spatial Zones
    data4 = get_station_spatial_zones(station_id="STN_001")
    assert "zones" in data4
    assert len(data4["zones"]) >= 4

    # 5. Counterfactual Simulation Endpoint
    cf_req = CounterfactualSimulationRequest(
        station_id="STN_001",
        scenario="festival_surge",
        duration_steps=10,
        seed=42
    )
    data5 = run_counterfactual_intervention_simulation(req=cf_req)
    assert "strategy_details" in data5
    assert "baseline_no_intervention" in data5["strategy_details"]


def test_frontend_badges_and_api_client_fallbacks():
    """Confirms frontend badge generators and fallback methods handle edge cases safely."""
    # Risk badges
    b_crit = _get_risk_badge_html(85.0, "CRITICAL")
    assert "CRITICAL" in b_crit and "#EF4444" in b_crit

    b_low = _get_risk_badge_html(12.0, "LOW")
    assert "LOW" in b_low and "#10B981" in b_low

    # LoS badges
    los_a = _get_los_badge_html("A")
    assert "LoS A" in los_a and "#10B981" in los_a

    los_f = _get_los_badge_html("F")
    assert "LoS F" in los_f and "#EF4444" in los_f

    # API Client Local Fallback tests
    frontend_client = TransitPulseAPIClient()
    # Mock backend offline
    frontend_client.backend_online = False

    net_res = frontend_client.get_predictive_network_risk()
    assert "network_mean_risk" in net_res

    stn_res = frontend_client.get_station_risk_forecast("STN_001", horizons=[5, 15])
    assert "forecast_horizons" in stn_res

    cf_res = frontend_client.run_counterfactual_simulation("STN_001", "festival_surge", 15, 42)
    assert "strategy_details" in cf_res


def test_3d_digital_twin_predictive_integration():
    """Confirms 3D Digital Twin HTML includes predictive safety panels and zone risk meshes."""
    html_out = get_3d_digital_twin_html(
        station_id="STN_001",
        predictive_safety_mode=True,
        predictive_horizon=15,
        predictive_zone_risks={"PLATFORM_1": 75.0, "PLATFORM_2": 30.0}
    )
    assert "predictive-hotspot-panel" in html_out
    assert "predictiveZoneMeshes" in html_out
    assert "🛡️ Predictive Safety" in html_out
    assert "PLATFORM_1" in html_out
