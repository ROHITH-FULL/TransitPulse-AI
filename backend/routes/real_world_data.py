"""
TransitPulse AI - Real-World Transport Data API Routes
Exposes dataset registry, geographic network geometry, historical ridership analytics,
machine learning evaluation benchmarks, and secure GTFS ingestion endpoints.
"""

import os
from typing import Dict, Any, List, Optional
from fastapi import APIRouter, Depends, HTTPException, status, Query, UploadFile, File
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models.models import User, DataIngestionAudit
from backend.security.security import get_current_user_optional, require_role
from backend.security.url_validator import validate_external_url
from backend.data_engineering.registry import (
    get_all_registered_sources,
    get_source_metadata,
    seed_data_source_registry
)
from backend.data_engineering.geo_network import (
    get_all_bengaluru_stations,
    BMRCL_PURPLE_LINE_STATIONS,
    BMRCL_GREEN_LINE_STATIONS,
    BMRCL_ROUTES
)
from backend.lazy import LazyProxy
from backend.data_engineering.gtfs_engine import GTFSIngestionEngine

router = APIRouter(prefix="/real-world", tags=["Real-World Transport Data"])

# Deferred proxy to prevent eager loading during startup
ridership_engine = LazyProxy(
    lambda: __import__("backend.data_engineering.ridership_engine", fromlist=["RealWorldRidershipEngine"]).RealWorldRidershipEngine()
)


class GTFSRefreshRequest(BaseModel):
    source_id: str = Field("BMRCL_STATIC_GTFS", description="Registered dataset ID to refresh")
    feed_url: str = Field(..., description="External URL to fetch GTFS archive from")
    enforce_whitelist: bool = Field(True, description="Enforce approved public domain whitelist (SSRF defense)")


@router.get("/registry")
def list_data_source_registry(db: Session = Depends(get_db)):
    """Returns the list of all registered real-world and synthetic transit data sources."""
    return {"sources": get_all_registered_sources(db)}


@router.get("/registry/{source_id}")
def get_data_source_detail(source_id: str, db: Session = Depends(get_db)):
    """Returns full metadata, provenance, and validation status for a specific data source."""
    meta = get_source_metadata(source_id, db)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Data source '{source_id}' not found in registry")
    return meta


@router.get("/geo-network/bengaluru")
def get_bengaluru_network():
    """
    Returns genuine geographic route and stop geometry for Bengaluru Namma Metro (Phase 1 & 2).
    """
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


@router.get("/geo-network/stations")
def get_real_stations_list(line: Optional[str] = Query(None, description="Optional line filter")):
    """Returns unique real-world stations with coordinates, line affiliation, and platform types."""
    stations = get_all_bengaluru_stations()
    if line and line != "All":
        stations = [s for s in stations if s["line"] == line]
    return {"count": len(stations), "stations": stations}


@router.get("/ridership/summary")
def get_ridership_summary():
    """Returns aggregated executive summary of historical real-world demand datasets."""
    return ridership_engine.get_summary_metrics()


@router.get("/ridership/rankings")
def get_ridership_rankings(top_n: int = Query(10, ge=1, le=50)):
    """Returns stations ranked by mean daily turnstile passenger volume."""
    return {"rankings": ridership_engine.get_station_rankings(top_n=top_n)}


@router.get("/ridership/day-of-week")
def get_day_of_week_distribution(station: Optional[str] = Query(None, description="Station name filter")):
    """Returns volume distribution broken down by day of the week."""
    return {"distribution": ridership_engine.get_day_of_week_distribution(station_name=station)}


@router.get("/ridership/monthly")
def get_monthly_seasonality():
    """Returns monthly demand seasonality across the historical network."""
    return {"monthly_seasonality": ridership_engine.get_monthly_seasonality()}


@router.get("/ridership/anomalies")
def get_historical_anomalies(threshold_z: float = Query(2.5, ge=1.5, le=5.0)):
    """Returns historical passenger demand anomalies (weather drops, festival surges)."""
    return {"anomalies": ridership_engine.detect_historical_anomalies(threshold_z=threshold_z)}


@router.get("/ml-evaluation")
def get_ml_evaluation_benchmark(station: str = Query("Clark/Lake", description="Station to evaluate")):
    """
    Executes a reproducible chronological train/val/test forecasting experiment
    comparing Random Forest and XGBoost against Persistence and Seasonal baselines.
    """
    from backend.data_engineering.real_world_ml import RealWorldMLEvaluator
    evaluator = RealWorldMLEvaluator(station_name=station)
    results = evaluator.run_evaluation_experiment()
    return results


@router.post("/gtfs/ingest-upload")
async def ingest_gtfs_upload(
    file: UploadFile = File(...),
    source_id: str = Query("BMRCL_STATIC_GTFS", description="Target registry source ID"),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["admin", "operator"]))
):
    """
    Uploads and validates a GTFS ZIP archive.
    Enforces Zip Slip defenses, Zip Bomb size quotas, and coordinate boundaries.
    Restricted to authorized operators and administrators.
    """
    if not file.filename.endswith(".zip"):
        raise HTTPException(status_code=400, detail="Only .zip GTFS archives are supported")

    content = await file.read()
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Uploaded file exceeds 25 MB size limit")

    engine = GTFSIngestionEngine(source_id=source_id)
    report = engine.ingest_zip_bytes(content, db=db)
    return report.to_dict()


@router.post("/gtfs/refresh-feed")
def refresh_gtfs_feed_from_url(
    req: GTFSRefreshRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["admin", "operator"]))
):
    """
    Fetches and refreshes a GTFS archive from an external URL.
    Enforces strict SSRF defense (domain whitelist, IP subnet checks, redirect validation).
    Restricted to authorized operators and administrators.
    """
    is_valid, error = validate_external_url(req.feed_url, enforce_whitelist=req.enforce_whitelist)
    if not is_valid:
        raise HTTPException(status_code=400, detail=f"SSRF Security Violation: {error}")

    # If valid and points to a local or verified external feed
    import urllib.request
    try:
        req_obj = urllib.request.Request(
            req.feed_url,
            headers={"User-Agent": "TransitPulse-DataEngine/2.0"}
        )
        with urllib.request.urlopen(req_obj, timeout=10) as response:
            data = response.read(25 * 1024 * 1024)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Failed to fetch external GTFS feed: {e}")

    engine = GTFSIngestionEngine(source_id=req.source_id)
    report = engine.ingest_zip_bytes(data, db=db)
    return report.to_dict()


@router.get("/audits")
def get_ingestion_audits(db: Session = Depends(get_db)):
    """Returns ingestion history and checksum audit logs."""
    audits = db.query(DataIngestionAudit).order_by(DataIngestionAudit.created_at.desc()).limit(20).all()
    results = []
    for a in audits:
        results.append({
            "ingestion_id": a.ingestion_id,
            "source_id": a.source_id,
            "filename": a.filename,
            "records_ingested": a.records_ingested,
            "records_failed": a.records_failed,
            "status": a.status,
            "checksum": a.checksum,
            "performed_by": a.performed_by,
            "created_at": a.created_at.isoformat() if a.created_at else None,
        })
    return {"audits": results}
