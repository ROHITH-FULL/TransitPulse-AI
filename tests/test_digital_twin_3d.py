"""
TransitPulse AI - Test Suite: Feature 8 Advanced Interactive 3D Digital Twin
Verifies:
1. Canonical station 3D architectural configurations for all 6 stations.
2. Procedural 3D Three.js HTML generation, viewport elements, HUD, and WebGL error handling.
3. Graphics presets (high, medium, low) and evacuation drill mode attributes.
4. Reinforcement Learning simulation environment (TransitSchedulingEnv):
   - Gymnasium-compatible action/observation spaces.
   - Deterministic reset and seeded step consistency.
   - Bounded headway control and reserve train dispatch actions.
   - Strict passenger conservation across discrete steps (Delta == 0).
   - Graceful fallback for invalid parameters.
5. 2D and 3D architectural metadata consistency across canonical stations.
"""

import json
import pytest
import numpy as np

from frontend.components.digital_twin_3d import (
    STATION_3D_CONFIGS, get_3d_digital_twin_html
)
from backend.simulation.scheduling_env import (
    TransitSchedulingEnv, STATION_METADATA_REGISTRY
)
from ml.simulation.digital_twin_engine import STATION_ARCHITECTURES


# --------------------------------------------------------------------------
# 1. 3D Station Configurations & Architectural Geometry
# --------------------------------------------------------------------------

def test_3d_station_configs_all_six_canonical_stations():
    """Verifies that all 6 canonical transit stations have distinct 3D architectural configurations."""
    expected_sids = ["STN_001", "STN_002", "STN_003", "STN_004", "STN_005", "STN_006"]
    expected_names = {
        "STN_001": "Central Interchange",
        "STN_002": "Tech Park",
        "STN_003": "City Market",
        "STN_004": "University Road",
        "STN_005": "Airport Terminal",
        "STN_006": "Riverfront"
    }

    assert len(STATION_3D_CONFIGS) == 6
    for sid in expected_sids:
        assert sid in STATION_3D_CONFIGS
        cfg = STATION_3D_CONFIGS[sid]
        assert cfg["name"] == expected_names[sid]
        assert "type" in cfg and len(cfg["type"]) > 0
        assert "description" in cfg
        assert cfg["track_count"] >= 2
        assert "platform_type" in cfg
        assert cfg["gate_count"] >= 4
        assert cfg["escalator_count"] >= 2
        assert "primary_line_color" in cfg
        assert cfg["primary_line_color"].startswith("#")


def test_3d_digital_twin_html_generation_and_components():
    """Verifies generated HTML contains WebGL canvas, HUD overlays, Three.js script, and station metadata."""
    for sid in ["STN_001", "STN_003", "STN_005"]:
        html = get_3d_digital_twin_html(
            station_id=sid,
            initial_pop=120,
            headway_sec=35,
            initial_speed=1.0,
            quality="high"
        )
        assert "<!DOCTYPE html>" in html
        assert "three.min.js" in html or "three" in html.lower()
        assert 'id="canvas3d"' in html
        assert 'id="hud-overlay"' in html
        assert 'id="bottom-toolbar"' in html
        assert 'id="controls-guide"' in html
        assert 'id="heatmap-legend"' in html
        assert sid in html
        assert STATION_3D_CONFIGS[sid]["name"] in html


def test_3d_html_qualities_and_evacuation_mode():
    """Verifies that 3D HTML generator correctly reflects graphics quality and evacuation regimes."""
    # Test high quality with shadows
    html_high = get_3d_digital_twin_html(station_id="STN_001", quality="high", auto_evacuate=False)
    assert '"quality": "high"' in html_high
    assert '"auto_evacuate": false' in html_high

    # Test low quality without shadows
    html_low = get_3d_digital_twin_html(station_id="STN_002", quality="low", auto_evacuate=True)
    assert '"quality": "low"' in html_low
    assert '"auto_evacuate": true' in html_low


# --------------------------------------------------------------------------
# 2. Reinforcement Learning Environment (TransitSchedulingEnv)
# --------------------------------------------------------------------------

def test_rl_scheduling_env_initialization_and_spaces():
    """Verifies Gymnasium-compatible action and observation spaces."""
    env = TransitSchedulingEnv(station_id="STN_001", seed=42)
    assert env.action_space.n == 6
    assert env.observation_space.shape == (10,)
    assert env.station_capacity == 1800

    obs, info = env.reset(seed=42)
    assert isinstance(obs, np.ndarray)
    assert obs.shape == (10,)
    assert obs.dtype == np.float32
    assert (obs >= 0.0).all() and (obs <= 1.0).all()
    assert "active_passengers" in info
    assert "occupancy_pct" in info
    assert info["active_passengers"] > 0


def test_rl_scheduling_env_step_and_actions():
    """Verifies stepping through all 6 discrete dispatch and headway actions."""
    env = TransitSchedulingEnv(station_id="STN_002", seed=99)
    env.reset()

    actions = [
        TransitSchedulingEnv.ACTION_MAINTAIN,
        TransitSchedulingEnv.ACTION_COMPRESS_P1,
        TransitSchedulingEnv.ACTION_EXTEND_P1,
        TransitSchedulingEnv.ACTION_COMPRESS_P2,
        TransitSchedulingEnv.ACTION_EXTEND_P2,
        TransitSchedulingEnv.ACTION_DISPATCH_RESERVE,
    ]

    for act in actions:
        obs, reward, terminated, truncated, info = env.step(act)
        assert isinstance(obs, np.ndarray)
        assert obs.shape == (10,)
        assert np.isfinite(reward)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert "action_applied" in info
        assert "conservation_ledger" in info


def test_rl_scheduling_env_passenger_conservation():
    """Verifies that passenger conservation delta remains strictly zero across multiple steps."""
    env = TransitSchedulingEnv(station_id="STN_001", seed=777)
    env.reset()

    for step_idx in range(30):
        # Alternate actions
        action = step_idx % 6
        obs, reward, terminated, truncated, info = env.step(action)
        ledger = info["conservation_ledger"]
        # delta = active - (spawned + alighted - boarded - exited)
        assert ledger["conservation_delta"] == 0
        assert info["active_passengers"] == ledger["active_now"]


def test_rl_scheduling_env_deterministic_seeds():
    """Verifies that environments initialized with identical seeds generate identical trajectories."""
    env1 = TransitSchedulingEnv(station_id="STN_001", seed=12345)
    env2 = TransitSchedulingEnv(station_id="STN_001", seed=12345)

    obs1, info1 = env1.reset(seed=12345)
    obs2, info2 = env2.reset(seed=12345)

    np.testing.assert_allclose(obs1, obs2, atol=1e-5)
    assert info1["active_passengers"] == info2["active_passengers"]

    for _ in range(10):
        o1, r1, _, _, _ = env1.step(TransitSchedulingEnv.ACTION_MAINTAIN)
        o2, r2, _, _, _ = env2.step(TransitSchedulingEnv.ACTION_MAINTAIN)
        np.testing.assert_allclose(o1, o2, atol=1e-5)
        assert r1 == pytest.approx(r2, abs=1e-5)


def test_rl_scheduling_env_invalid_parameters_fallback():
    """Verifies graceful fallback handling for unknown station ID or out-of-range action."""
    # Unknown station falls back to STN_001
    env = TransitSchedulingEnv(station_id="STN_UNKNOWN_999")
    assert env.station_id == "STN_001"

    env.reset()
    # Out of range action gracefully executes as ACTION_MAINTAIN without crashing
    obs, reward, terminated, truncated, info = env.step(action=999)
    assert obs.shape == (10,)
    assert np.isfinite(reward)


# --------------------------------------------------------------------------
# 3. Cross-Module Architectural Consistency (2D and 3D)
# --------------------------------------------------------------------------

def test_2d_and_3d_station_metadata_consistency():
    """Verifies that 2D engine architectures and 3D configurations share identical names and IDs."""
    for sid in ["STN_001", "STN_002", "STN_003", "STN_004", "STN_005", "STN_006"]:
        assert sid in STATION_ARCHITECTURES
        assert sid in STATION_3D_CONFIGS
        assert sid in STATION_METADATA_REGISTRY

        name_2d = STATION_ARCHITECTURES[sid]["name"]
        name_3d = STATION_3D_CONFIGS[sid]["name"]
        name_meta = STATION_METADATA_REGISTRY[sid]["name"]

        assert name_2d == name_3d == name_meta
        assert STATION_ARCHITECTURES[sid]["gate_count"] >= 4
        assert STATION_3D_CONFIGS[sid]["gate_count"] >= 4
