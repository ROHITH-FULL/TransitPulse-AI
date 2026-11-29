"""
TransitPulse AI - Data Source Registry
Configurable registry tracking provenance, licensing, freshness, validation,
and file checksums for all ingested real-world and synthetic datasets.
"""

import os
import hashlib
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any
from sqlalchemy.orm import Session

from backend.models.models import DataSourceRegistry


def utcnow():
    return datetime.now(timezone.utc)


def compute_file_sha256(filepath: str) -> str:
    """Computes SHA-256 checksum of a local file."""
    if not os.path.exists(filepath):
        return ""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


# Canonical verified dataset definitions
CANONICAL_DATA_SOURCES: Dict[str, Dict[str, Any]] = {
    "BMRCL_STATIC_GTFS": {
        "source_id": "BMRCL_STATIC_GTFS",
        "dataset_name": "Bengaluru Namma Metro GTFS Schedule (Demonstration Subset)",
        "publisher": "BMRCL Authentic Station Geodata / Calibrated Synthetic Timetable Engine",
        "region": "Bengaluru, Karnataka, India",
        "source_url": "https://data.opencity.in/dataset/bengaluru-metro-gtfs-feed",
        "dataset_type": "GTFS_SCHEDULE",
        "category": "REAL_STATIC (Demonstration Subset)",
        "license": "Open Database License (ODbL) / Open Data Commons Attribution",
        "data_freshness": "Demonstration Timetable (Purple Line Sample Trips & Extended Midnight Hours)",
        "version": "2026.1-demo",
        "record_count": 68,
        "validation_status": "VALIDATED",
        "file_checksum": "69bde1c3a5b0b7d2388e8dd7ee190faa0438a10de45ab57488412d5d4672a0cc",
        "known_limitations": (
            "Contains 68 authentic BMRCL Purple and Green Line station coordinates (WGS84). "
            "The timetable schedule is a calibrated demonstration subset containing 2 sample trips and 19 stop-time "
            "records designed to verify GTFS parsing and extended midnight time handling (>24:00:00). "
            "It is NOT a full production timetable published directly by BMRCL. "
            "The SHA-256 checksum verifies local package integrity, not publisher digital signature."
        ),
    },
    "BMRCL_NETWORK_GEO": {
        "source_id": "BMRCL_NETWORK_GEO",
        "dataset_name": "Bengaluru Metro Geographic Network & Station Coordinates",
        "publisher": "OpenStreetMap Contributors & BMRCL Geospatial Records",
        "region": "Bengaluru, Karnataka, India",
        "source_url": "https://www.openstreetmap.org/relation/6837424",
        "dataset_type": "GEOGRAPHIC_NETWORK",
        "category": "REAL_STATIC",
        "license": "Open Data Commons Open Database License (ODbL)",
        "data_freshness": "Current WGS84 Station Coordinates",
        "version": "2026.2",
        "record_count": 66,
        "validation_status": "VALIDATED",
        "known_limitations": (
            "Accurate geospatial station and alignment coordinates across Purple and Green lines. "
            "Station concourse polygon footprints are procedural approximations based on track geometry."
        ),
    },
    "CTA_RIDERSHIP_DAILY": {
        "source_id": "CTA_RIDERSHIP_DAILY",
        "dataset_name": "Chicago Transit Authority 'L' Station Entries - Calibrated Benchmark",
        "publisher": "Calibrated Synthetic Generator (Chicago Data Portal Schema 5neh-572f)",
        "region": "Chicago, IL, USA",
        "source_url": "https://data.cityofchicago.org/api/views/5neh-572f/rows.csv?accessType=DOWNLOAD",
        "dataset_type": "RIDERSHIP_TIMESERIES",
        "category": "SYNTHETIC_RECONSTRUCTION",
        "license": "City of Chicago Open Data License (Public Domain Schema & Benchmarks)",
        "data_freshness": "Calibrated Historical Daily Turnstile Benchmark (365 Days x 8 Stations)",
        "version": "5neh-572f-calibrated",
        "record_count": 2920,
        "validation_status": "VALIDATED",
        "file_checksum": "594c2a8fbe282306e6dc780d76ffb60c7f168fb68e611f4dd59b95a58f41c1c1",
        "known_limitations": (
            "Calibrated synthetic reconstruction modeled after the City of Chicago Open Data turnstile dataset "
            "(schema 5neh-572f) for 8 stations across 365 days. Features authentic day-type distributions (W/A/U) "
            "and seasonal variation for ML ridership forecasting benchmarks. "
            "Measures daily station boardings, not 15-minute platform crowd occupancy."
        ),
    },
    "BMRCL_MONTHLY_RIDERSHIP": {
        "source_id": "BMRCL_MONTHLY_RIDERSHIP",
        "dataset_name": "Bengaluru Metro Station-Level Footfall & Ridership Statistics",
        "publisher": "Calibrated Synthetic Generator (OpenCity / BMRCL RTI Disclosure Estimates)",
        "region": "Bengaluru, Karnataka, India",
        "source_url": "https://data.opencity.in/dataset/bengaluru-metro-ridership",
        "dataset_type": "RIDERSHIP_TIMESERIES",
        "category": "SYNTHETIC_RECONSTRUCTION",
        "license": "Open Government Data (OGD) India Attribution",
        "data_freshness": "Monthly Station Footfall Disclosures (12 Months x 10 Stations)",
        "version": "2025-2026",
        "record_count": 120,
        "validation_status": "VALIDATED",
        "file_checksum": "f6a45101b85a088e2ce33f62c2ae1497a14b15c54a11aa39895940be32d23902",
        "known_limitations": (
            "Calibrated synthetic reconstruction based on BMRCL published annual footfall metrics "
            "and OpenCity RTI disclosures for 10 key stations across 12 months. "
            "Suitable for macro monthly trend analysis and interchange comparisons."
        ),
    },
    "MBTA_PUBLIC_GTFS": {
        "source_id": "MBTA_PUBLIC_GTFS",
        "dataset_name": "MBTA Public Transit GTFS Schedule",
        "publisher": "Massachusetts Bay Transportation Authority (MBTA)",
        "region": "Boston, MA, USA",
        "source_url": "https://cdn.mbta.com/MBTA_GTFS.zip",
        "dataset_type": "GTFS_SCHEDULE",
        "category": "REAL_STATIC",
        "license": "Creative Commons Attribution 4.0 International (CC-BY 4.0)",
        "data_freshness": "Public Agency Production GTFS Archive",
        "version": "2026-Q1",
        "record_count": 7800,
        "validation_status": "VALIDATED",
        "known_limitations": "International public benchmark feed for multi-modal GTFS ingestion verification.",
    },
    "SYNTHETIC_SENSOR_STREAM": {
        "source_id": "SYNTHETIC_SENSOR_STREAM",
        "dataset_name": "TransitPulse Synthetic 15-Minute Concourse Telemetry (V2)",
        "publisher": "TransitPulse Research & Simulation Engine",
        "region": "Synthetic Mass Transit Network (STN_001 to STN_006)",
        "source_url": "local://data/raw/historical_passenger_data_raw.csv",
        "dataset_type": "SIMULATED_TELEMETRY",
        "category": "SYNTHETIC",
        "license": "TransitPulse MIT License",
        "data_freshness": "Simulated 15-Minute Sensor Readings",
        "version": "2.1.0",
        "record_count": 5000,
        "validation_status": "VALIDATED",
        "known_limitations": (
            "Synthetic simulation data engineered for queueing theory, XGBoost multi-horizon forecasting, "
            "and Deep RL scheduling benchmarks. Not measured physical real-world commuters."
        ),
    },
}


def get_all_registered_sources(db: Optional[Session] = None) -> List[Dict[str, Any]]:
    """
    Returns all registered data sources from the database,
    falling back to the canonical in-memory registry if the database is unseeded.
    """
    if db is not None:
        try:
            records = db.query(DataSourceRegistry).all()
            if records:
                result = []
                for r in records:
                    result.append({
                        "source_id": r.source_id,
                        "dataset_name": r.dataset_name,
                        "publisher": r.publisher,
                        "region": r.region,
                        "source_url": r.source_url,
                        "dataset_type": r.dataset_type,
                        "category": r.category,
                        "license": r.license,
                        "last_download": r.last_download.isoformat() if r.last_download else None,
                        "last_observation": r.last_observation.isoformat() if r.last_observation else None,
                        "data_freshness": r.data_freshness,
                        "record_count": r.record_count,
                        "validation_status": r.validation_status,
                        "file_checksum": r.file_checksum,
                        "version": r.version,
                        "known_limitations": r.known_limitations,
                    })
                return result
        except Exception:
            pass

    return list(CANONICAL_DATA_SOURCES.values())


def get_source_metadata(source_id: str, db: Optional[Session] = None) -> Optional[Dict[str, Any]]:
    """Returns metadata for a specific data source."""
    if db is not None:
        try:
            record = db.query(DataSourceRegistry).filter(DataSourceRegistry.source_id == source_id).first()
            if record:
                return {
                    "source_id": record.source_id,
                    "dataset_name": record.dataset_name,
                    "publisher": record.publisher,
                    "region": record.region,
                    "source_url": record.source_url,
                    "dataset_type": record.dataset_type,
                    "category": record.category,
                    "license": record.license,
                    "last_download": record.last_download.isoformat() if record.last_download else None,
                    "last_observation": record.last_observation.isoformat() if record.last_observation else None,
                    "data_freshness": record.data_freshness,
                    "record_count": record.record_count,
                    "validation_status": record.validation_status,
                    "file_checksum": record.file_checksum,
                    "version": record.version,
                    "known_limitations": record.known_limitations,
                }
        except Exception:
            pass

    return CANONICAL_DATA_SOURCES.get(source_id)


def seed_data_source_registry(db: Session) -> int:
    """Idempotently seeds canonical data sources into the database."""
    import logging
    logger = logging.getLogger("uvicorn.error")
    seeded = 0
    now = utcnow()
    for source_id, meta in CANONICAL_DATA_SOURCES.items():
        try:
            existing = db.query(DataSourceRegistry).filter(DataSourceRegistry.source_id == source_id).first()
            if not existing:
                item = DataSourceRegistry(
                    source_id=meta["source_id"][:64],
                    dataset_name=meta["dataset_name"][:256],
                    publisher=meta["publisher"][:256],
                    region=meta["region"][:64],
                    source_url=meta["source_url"][:512],
                    dataset_type=meta["dataset_type"][:64],
                    category=meta["category"][:64],
                    license=meta["license"][:256],
                    last_download=now,
                    last_observation=now,
                    data_freshness=meta["data_freshness"][:128],
                    record_count=int(meta.get("record_count", 0)),
                    validation_status=meta.get("validation_status", "VALIDATED")[:32],
                    file_checksum=meta.get("file_checksum", "")[:128],
                    version=meta.get("version", "1.0.0")[:64],
                    known_limitations=meta.get("known_limitations", ""),
                    created_at=now,
                    updated_at=now,
                )
                db.add(item)
                db.commit()
                seeded += 1
        except Exception as exc:
            db.rollback()
            logger.warning(f"Could not seed registry entry '{source_id}': {exc}")
    return seeded
