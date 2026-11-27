"""
TransitPulse AI - Test Suite: Route Optimizer & Passenger Portal
Verifies multi-objective NetworkX routing, transfer detection, carbon savings,
and headless rendering of the smart passenger portal.
"""

import pytest
from unittest.mock import MagicMock, patch

from ml.routing.route_optimizer import TransitRouteOptimizer, get_route_optimizer
from frontend.services.api_client import TransitPulseAPIClient
from frontend.pages.passenger_portal import render_passenger_portal_page


@pytest.fixture
def optimizer():
    return get_route_optimizer()


def test_route_optimizer_direct_leg(optimizer):
    """Verifies single-line direct path routing."""
    res = optimizer.find_route("STN_001", "STN_002", routing_preference="fastest")
    assert "error" not in res
    assert res["origin"] == "STN_001"
    assert res["destination"] == "STN_002"
    assert res["transfers"] == 0
    assert res["total_time_min"] == 5.0
    assert res["distance_km"] == 4.2
    assert res["co2_saved_grams"] > 0


def test_route_optimizer_transfer_detection(optimizer):
    """Verifies that line transfer at STN_001 is detected and penalized."""
    # From City Market (Red Line) to Tech Park (Blue Line) requires transfer at STN_001
    res = optimizer.find_route("STN_004", "STN_002", routing_preference="fastest")
    assert "error" not in res
    assert res["transfers"] == 1
    assert "STN_001" in res["path"]
    # 6.0m (STN_004 -> STN_001) + 3.5m transfer buffer + 5.0m (STN_001 -> STN_002) = 14.5m
    assert res["total_time_min"] == 14.5


def test_route_optimizer_congestion_penalty(optimizer):
    """Verifies least-crowded preference handles congested station penalties."""
    high_crowd = {"STN_001": 95.0, "STN_002": 30.0, "STN_003": 25.0}
    res_fast = optimizer.find_route("STN_001", "STN_003", routing_preference="fastest", occupancies=high_crowd)
    res_least = optimizer.find_route("STN_001", "STN_003", routing_preference="least_crowded", occupancies=high_crowd)

    assert "error" not in res_fast
    assert "error" not in res_least
    assert len(res_fast["path"]) > 0
    assert len(res_least["path"]) > 0


def test_route_optimizer_invalid_stations(optimizer):
    """Verifies safe error return on invalid station IDs."""
    res = optimizer.find_route("STN_INVALID", "STN_001")
    assert "error" in res


def test_passenger_portal_headless_render():
    """Verifies frontend/pages/passenger_portal.py renders without exceptions."""
    mock_st = MagicMock()
    mock_st.session_state = {}
    mock_col = MagicMock()
    mock_col.__enter__ = lambda s: s
    mock_col.__exit__ = lambda s, *a: False
    mock_st.columns.side_effect = lambda n: [mock_col for _ in range(n if isinstance(n, int) else len(n))]
    mock_st.selectbox.side_effect = lambda label, options, *a, **kw: options[0]
    mock_st.radio.return_value = "Fastest Journey"

    api = TransitPulseAPIClient()
    with patch("frontend.pages.passenger_portal.st", mock_st):
        render_passenger_portal_page(api, user_role="commuter")
