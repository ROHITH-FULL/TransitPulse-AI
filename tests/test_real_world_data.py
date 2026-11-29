"""
TransitPulse AI - Test Suite: Feature 11 Real-World Transport Data Intelligence
Covers GTFS parsing, zip security (Zip Slip/Bomb), coordinate & referential integrity validation,
dataset registry provenance, strict real/synthetic separation, SSRF URL security,
historical ridership analytics, chronological ML evaluation, and Operations Copilot grounding.
"""

import os
import io
import zipfile
import pytest
import pandas as pd
from datetime import datetime
from pathlib import Path

from backend.database import SessionLocal
from backend.models.models import User, DataSourceRegistry, RealTransportStop, RealTransportRoute
from backend.security.url_validator import validate_external_url, is_private_or_restricted_ip
from backend.data_engineering.registry import (
    get_all_registered_sources, get_source_metadata, compute_file_sha256
)
from backend.data_engineering.gtfs_engine import (
    GTFSIngestionEngine, parse_gtfs_time_to_minutes, validate_and_extract_safe_zip, ZipSecurityError
)
from backend.data_engineering.geo_network import (
    get_all_bengaluru_stations, build_bengaluru_map_figure, BMRCL_PURPLE_LINE_STATIONS, BMRCL_GREEN_LINE_STATIONS
)
from backend.data_engineering.ridership_engine import RealWorldRidershipEngine
from backend.data_engineering.real_world_ml import RealWorldMLEvaluator
from backend.services.copilot_engine import copilot_engine


# =========================================================================
# 1. GTFS Parser & Time Parsing Tests
# =========================================================================

def test_gtfs_extended_time_parsing():
    """Verifies that GTFS times extending past midnight are correctly parsed."""
    # Standard daytime
    mins, is_next_day = parse_gtfs_time_to_minutes("08:30:00")
    assert mins == 8 * 60 + 30
    assert not is_next_day

    # Exactly midnight
    mins_24, is_next_day_24 = parse_gtfs_time_to_minutes("24:00:00")
    assert mins_24 == 24 * 60
    assert is_next_day_24

    # Extended service past midnight (e.g. 25:35:10)
    mins_ext, is_next_day_ext = parse_gtfs_time_to_minutes("25:35:10")
    assert mins_ext == 25 * 60 + 35
    assert is_next_day_ext

    # Invalid string fallback
    mins_inv, _ = parse_gtfs_time_to_minutes("invalid")
    assert mins_inv == 0


def test_gtfs_bundled_zip_ingestion():
    """Verifies parsing of the genuine bundled BMRCL Namma Metro GTFS schedule."""
    zip_path = "data/real_world/gtfs/bmrcl_namma_metro.zip"
    assert os.path.exists(zip_path), "Bundled GTFS zip archive must exist"

    with open(zip_path, "rb") as f:
        zip_bytes = f.read()

    engine = GTFSIngestionEngine(source_id="BMRCL_STATIC_GTFS")
    report = engine.ingest_zip_bytes(zip_bytes, db=None)

    assert report.is_valid is True
    assert report.status in ("VALIDATED", "DEGRADED")
    assert report.stops_count >= 66
    assert report.routes_count == 2
    assert report.checksum_sha256 != ""
    assert report.referential_integrity.get("unique_stops", 0) >= 66


def test_gtfs_referential_integrity_and_coordinate_validation(tmp_path):
    """Verifies that invalid coordinates and broken foreign keys are correctly flagged."""
    engine = GTFSIngestionEngine(source_id="TEST_FEED")

    # Construct invalid GTFS with an out-of-range latitude and orphan stop_time
    agency_txt = "agency_id,agency_name,agency_url,agency_timezone\nTEST,Test Agency,http://test.com,UTC\n"
    # Lat 120.0 is invalid (> 90.0)
    stops_txt = "stop_id,stop_name,stop_lat,stop_lon\nSTOP_01,Valid Stop,12.97,77.59\nSTOP_INV,Invalid Lat,120.0,77.59\n"
    routes_txt = "route_id,route_short_name,route_long_name,route_type\nR1,Route 1,Long Name,1\n"
    # Trip references non-existent route R99
    trips_txt = "route_id,service_id,trip_id\nR99,S1,TRIP_01\n"
    # stop_time references non-existent stop STOP_99
    stop_times_txt = "trip_id,arrival_time,departure_time,stop_id,stop_sequence\nTRIP_01,08:00:00,08:00:30,STOP_99,1\n"

    for fname, content in [("agency.txt", agency_txt), ("stops.txt", stops_txt),
                           ("routes.txt", routes_txt), ("trips.txt", trips_txt),
                           ("stop_times.txt", stop_times_txt)]:
        with open(tmp_path / fname, "w", encoding="utf-8") as f:
            f.write(content)

    tables, report = engine.parse_gtfs_directory(tmp_path)
    assert report.status == "DEGRADED"
    assert any("invalid latitude/longitude" in err.lower() for err in report.errors)
    assert any("reference non-existent route_id" in w.lower() for w in report.warnings)
    assert any("reference non-existent stop_id" in w.lower() for w in report.warnings)


# =========================================================================
# 2. Archive Security & Zip Slip Defense Tests
# =========================================================================

def test_zip_slip_path_traversal_defense(tmp_path):
    """Verifies that malicious ZIP archives attempting path traversal are rejected."""
    malicious_buf = io.BytesIO()
    with zipfile.ZipFile(malicious_buf, "w") as zf:
        # Malicious filename attempting to escape directory
        zf.writestr("../../etc/passwd", "root:x:0:0::/root:/bin/bash")

    malicious_bytes = malicious_buf.getvalue()
    target_extract = tmp_path / "safe_extract"

    with pytest.raises(ZipSecurityError) as exc_info:
        validate_and_extract_safe_zip(malicious_bytes, target_extract)

    assert "path traversal" in str(exc_info.value).lower()


# =========================================================================
# 3. Data Source Registry & Lineage Tests
# =========================================================================

def test_data_source_registry_completeness():
    """Verifies canonical data source definitions in registry."""
    sources = get_all_registered_sources(db=None)
    assert len(sources) >= 5

    source_ids = [s["source_id"] for s in sources]
    assert "BMRCL_STATIC_GTFS" in source_ids
    assert "BMRCL_NETWORK_GEO" in source_ids
    assert "CTA_RIDERSHIP_DAILY" in source_ids
    assert "SYNTHETIC_SENSOR_STREAM" in source_ids

    # Check required fields
    for s in sources:
        assert s["publisher"] != ""
        assert s["license"] != ""
        assert s["category"] in [
            "REAL_HISTORICAL", "REAL_STATIC", "REAL_STATIC (Demonstration Subset)",
            "REAL_REALTIME", "SYNTHETIC", "SYNTHETIC_RECONSTRUCTION", "SIMULATED", "HYBRID"
        ]
        assert s["known_limitations"] != ""


def test_real_and_synthetic_separation():
    """Verifies that real stations never collide with synthetic stations (STN_001..STN_006)."""
    real_stations = get_all_bengaluru_stations()
    synthetic_ids = {f"STN_{i:03d}" for i in range(1, 7)}

    for s in real_stations:
        sid = s["stop_id"]
        assert sid not in synthetic_ids, f"Collision detected: real station '{sid}' collides with synthetic ID"
        assert sid.startswith("BMRCL_"), f"Real station '{sid}' must have authentic agency prefix"


# =========================================================================
# 4. SSRF & URL Security Tests
# =========================================================================

def test_ssrf_url_validation_blocks_private_ips():
    """Verifies that SSRF validator rejects private IPs, loopback, and cloud metadata endpoints."""
    # Loopback
    valid_local, msg_local = validate_external_url("http://127.0.0.1/MBTA.zip", enforce_whitelist=False)
    assert not valid_local

    # Private network
    valid_priv, msg_priv = validate_external_url("http://192.168.1.100/data.zip", enforce_whitelist=False)
    assert not valid_priv

    # Cloud metadata endpoint (169.254.169.254)
    valid_meta, msg_meta = validate_external_url("http://169.254.169.254/latest/meta-data/", enforce_whitelist=False)
    assert not valid_meta

    # Invalid scheme (file://)
    valid_file, msg_file = validate_external_url("file:///etc/shadow", enforce_whitelist=False)
    assert not valid_file

    # Non-whitelisted domain when whitelist enforced
    valid_wl, msg_wl = validate_external_url("https://malicious-external-site.com/feed.zip", enforce_whitelist=True)
    assert not valid_wl
    assert "not in the approved transit data source whitelist" in msg_wl


# =========================================================================
# 5. Geographic Network & Offline Fallback Tests
# =========================================================================

def test_bengaluru_geographic_network_coordinates():
    """Verifies authentic coordinates for Bengaluru Namma Metro stations."""
    stations = get_all_bengaluru_stations()
    assert len(stations) >= 66

    # Verify Kempegowda Majestic coordinates
    majestic = next((s for s in stations if s["stop_id"] == "BMRCL_INT01"), None)
    assert majestic is not None
    assert 12.97 <= majestic["lat"] <= 12.98
    assert 77.57 <= majestic["lon"] <= 77.58
    assert majestic.get("is_interchange") is True


def test_geographic_map_and_offline_fallback():
    """Verifies rendering of both online OpenStreetMap and offline Cartesian schematic maps."""
    fig_online = build_bengaluru_map_figure(selected_line="All", offline_fallback=False)
    assert fig_online is not None
    assert hasattr(fig_online.layout, "map") or hasattr(fig_online.layout, "mapbox")

    fig_offline = build_bengaluru_map_figure(selected_line="Purple Line", offline_fallback=True)
    assert fig_offline is not None
    assert "xaxis" in fig_offline.layout
    assert any("OFFLINE DEMONSTRATION MODE" in str(ann) for ann in fig_offline.layout.annotations)


# =========================================================================
# 6. Historical Ridership & Real-World ML Tests
# =========================================================================

def test_historical_ridership_analytics():
    """Verifies analytics aggregations on genuine CTA daily entries."""
    engine = RealWorldRidershipEngine()
    summary = engine.get_summary_metrics()

    assert summary["cta_observations"] >= 2920
    assert summary["cta_weekday_avg"] > summary["cta_weekend_avg"]
    assert summary["cta_weekday_to_weekend_ratio"] > 1.5

    # Day of week distribution
    dow = engine.get_day_of_week_distribution()
    assert len(dow) == 7
    mon = next(d for d in dow if d["day_of_week"] == "Monday")
    sun = next(d for d in dow if d["day_of_week"] == "Sunday")
    assert mon["mean_rides"] > sun["mean_rides"]

    # Top station rankings
    rankings = engine.get_station_rankings(top_n=5)
    assert len(rankings) == 5
    assert rankings[0]["mean_daily_rides"] >= 10000


def test_real_world_ml_forecasting_experiment():
    """Verifies chronological train/test experiment with Random Forest & baselines."""
    evaluator = RealWorldMLEvaluator(station_name="Clark/Lake")
    results = evaluator.run_evaluation_experiment()

    assert "error" not in results
    assert results["station_name"] == "Clark/Lake"
    assert results["train_observations"] > 0
    assert results["test_observations"] > 0

    comps = results["model_comparisons"]
    assert len(comps) >= 3

    # Random forest should outperform Persistence baseline
    persist_mae = next(c["mae"] for c in comps if "Persistence" in c["model_name"])
    rf_mae = next(c["mae"] for c in comps if "Random Forest" in c["model_name"])
    assert rf_mae < persist_mae, "Random Forest must achieve lower error than naive persistence"


# =========================================================================
# 7. Operations Copilot Grounding Tests
# =========================================================================

def test_copilot_real_world_data_grounded_queries():
    """Verifies that Operations Copilot correctly answers real-world data queries."""
    # 1. Available datasets query
    res1 = copilot_engine.execute_query("Which real-world datasets are available?")
    assert res1["intent"] == "REAL_WORLD_DATA_INTELLIGENCE"
    assert "BMRCL_STATIC_GTFS" in res1["answer"]
    assert "CTA_RIDERSHIP_DAILY" in res1["answer"]

    # 2. Station provenance query
    res2 = copilot_engine.execute_query("What is the source of this station information for Majestic?")
    assert res2["intent"] == "REAL_WORLD_DATA_INTELLIGENCE"
    assert "OpenStreetMap" in res2["answer"] or "BMRCL" in res2["answer"]

    # 3. Routes serving station
    res3 = copilot_engine.execute_query("Which routes serve Kempegowda Majestic station?")
    assert res3["intent"] == "REAL_WORLD_DATA_INTELLIGENCE"
    assert "Purple Line" in res3["answer"]
    assert "Green Line" in res3["answer"]

    # 4. Weekday vs Weekend comparison
    res4 = copilot_engine.execute_query("Compare weekday and weekend ridership.")
    assert res4["intent"] == "REAL_WORLD_DATA_INTELLIGENCE"
    assert "Weekday Average" in res4["answer"]
    assert "Weekend Average" in res4["answer"]

    # 5. Unavailable data disclosure
    res5 = copilot_engine.execute_query("Which transport data is currently unavailable?")
    assert res5["intent"] == "REAL_WORLD_DATA_INTELLIGENCE"
    assert "UNAVAILABLE" in res5["answer"]
