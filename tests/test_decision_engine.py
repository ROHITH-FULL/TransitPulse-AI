"""
TransitPulse AI - Test Suite: Intelligent Decision Engine
Tests tactical rule triggering, advisory generation, rationale explainability,
and Human-in-the-Loop approval workflows.
"""

import pytest
from backend.services.decision_engine import IntelligentDecisionEngine, OperationalAdvisory


def test_decision_engine_critical_overcrowding():
    """Verifies that occupancy >= 85% triggers INGRESS_RESTRICTION advisory."""
    engine = IntelligentDecisionEngine()
    station_data = {
        "station_id": "STN_001",
        "name": "Central Interchange",
        "capacity": 1800,
        "current_occupancy_pct": 88.5,
        "current_passengers": 1593,
        "entries_per_min": 140,
        "exits_per_min": 75
    }

    advisories = engine.generate_advisories(station_data)
    assert len(advisories) > 0

    categories = [a["category"] for a in advisories]
    assert "INGRESS_RESTRICTION" in categories
    assert "HEADWAY_ADJUSTMENT" in categories

    crit_adv = next(a for a in advisories if a["category"] == "INGRESS_RESTRICTION")
    assert crit_adv["priority"] == "CRITICAL"
    assert "88.5%" in crit_adv["rationale"]
    assert crit_adv["requires_human_approval"] is True
    assert crit_adv["status"] == "PENDING_APPROVAL"


def test_decision_engine_headway_and_marshals():
    """Verifies headway adjustment and staff dispatch under elevated crowd surge."""
    engine = IntelligentDecisionEngine()
    station_data = {
        "station_id": "STN_002",
        "name": "Tech Park",
        "capacity": 1200,
        "current_occupancy_pct": 76.0,
        "current_passengers": 912,
        "entries_per_min": 110,
        "exits_per_min": 50
    }

    advisories = engine.generate_advisories(station_data)
    categories = [a["category"] for a in advisories]
    assert "HEADWAY_ADJUSTMENT" in categories
    assert "STAFF_DISPATCH" in categories


def test_decision_engine_gate_reversibility():
    """Verifies outbound gate conversion advisory when exits exceed turnstile capacity."""
    engine = IntelligentDecisionEngine()
    station_data = {
        "station_id": "STN_005",
        "name": "Airport Terminal",
        "capacity": 1400,
        "current_occupancy_pct": 55.0,
        "current_passengers": 770,
        "entries_per_min": 30,
        "exits_per_min": 95
    }

    advisories = engine.generate_advisories(station_data)
    categories = [a["category"] for a in advisories]
    assert "GATE_CONTROL" in categories


def test_decision_engine_station_closure_diversion():
    """Verifies passenger diversion advisory during station closure scenario."""
    engine = IntelligentDecisionEngine()
    station_data = {
        "station_id": "STN_003",
        "name": "City Market",
        "capacity": 1000,
        "current_occupancy_pct": 60.0,
        "current_passengers": 600,
        "entries_per_min": 40,
        "exits_per_min": 35
    }

    advisories = engine.generate_advisories(
        station_data,
        scenario_context={"type": "station_closure", "intensity": 1.0}
    )
    categories = [a["category"] for a in advisories]
    assert "PASSENGER_DIVERSION" in categories


def test_decision_engine_approval_lifecycle():
    """Verifies Human-in-the-Loop approval and rejection lifecycle."""
    engine = IntelligentDecisionEngine()
    station_data = {
        "station_id": "STN_001",
        "name": "Central Interchange",
        "capacity": 1800,
        "current_occupancy_pct": 89.0,
        "current_passengers": 1602,
        "entries_per_min": 130,
        "exits_per_min": 60
    }

    advisories = engine.generate_advisories(station_data)
    target_id = advisories[0]["advisory_id"]

    # Test Approval
    approved = engine.approve_advisory(target_id, operator_username="lead_operator")
    assert approved is not None
    assert approved["status"] == "APPROVED"
    assert approved["reviewed_by"] == "lead_operator"
    assert approved["reviewed_at"] is not None

    # Test Rejection on second advisory if present
    if len(advisories) > 1:
        second_id = advisories[1]["advisory_id"]
        rejected = engine.reject_advisory(second_id, operator_username="lead_operator")
        assert rejected["status"] == "REJECTED"


def test_decision_engine_objective_ranking_and_tradeoffs():
    """Verifies multi-criteria objective scoring sorts recommendations and exposes resource tradeoffs."""
    engine = IntelligentDecisionEngine()
    station_data = {
        "station_id": "STN_001",
        "name": "Central Interchange",
        "capacity": 1800,
        "current_occupancy_pct": 89.0,
        "current_passengers": 1602,
        "entries_per_min": 140,
        "exits_per_min": 70
    }
    advisories = engine.generate_advisories(station_data)
    assert len(advisories) >= 2
    scores = [a["objective_score"] for a in advisories]
    assert scores == sorted(scores, reverse=True)
    for a in advisories:
        assert "wait_reduction_min" in a
        assert "resource_cost_units" in a
        assert "pareto_optimal" in a
