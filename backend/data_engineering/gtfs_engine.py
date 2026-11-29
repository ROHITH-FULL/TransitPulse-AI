"""
TransitPulse AI - GTFS Transport Ingestion & Validation Engine
Parses, validates, and ingests standard General Transit Feed Specification (GTFS) feeds.
Enforces Zip Slip defenses, Zip Bomb quotas, coordinate boundaries, referential integrity,
and extended GTFS times past midnight (>24:00:00).
"""

import os
import io
import csv
import zipfile
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional, Any, Set
from dataclasses import dataclass, field
from sqlalchemy.orm import Session

from backend.models.models import RealTransportStop, RealTransportRoute, DataIngestionAudit

# Quotas for Archive Extraction Defense
MAX_UNCOMPRESSED_SIZE_BYTES = 100 * 1024 * 1024  # 100 MB max uncompressed
MAX_ARCHIVE_FILE_COUNT = 500                      # 500 files max


class ZipSecurityError(Exception):
    """Raised when an archive violates safety boundaries (Zip Slip / Zip Bomb)."""
    pass


@dataclass
class GTFSValidationReport:
    """Detailed diagnostic validation report for an ingested GTFS feed."""
    source_id: str
    is_valid: bool
    status: str  # VALIDATED, DEGRADED, REJECTED
    agency_count: int = 0
    stops_count: int = 0
    routes_count: int = 0
    trips_count: int = 0
    stop_times_count: int = 0
    shapes_count: int = 0
    transfers_count: int = 0
    frequencies_count: int = 0
    checksum_sha256: str = ""
    duration_ms: int = 0
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    referential_integrity: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_id": self.source_id,
            "is_valid": self.is_valid,
            "status": self.status,
            "counts": {
                "agencies": self.agency_count,
                "stops": self.stops_count,
                "routes": self.routes_count,
                "trips": self.trips_count,
                "stop_times": self.stop_times_count,
                "shapes": self.shapes_count,
                "transfers": self.transfers_count,
                "frequencies": self.frequencies_count,
            },
            "checksum_sha256": self.checksum_sha256,
            "duration_ms": self.duration_ms,
            "errors": self.errors,
            "warnings": self.warnings,
            "referential_integrity": self.referential_integrity,
        }


def parse_gtfs_time_to_minutes(time_str: str) -> Tuple[int, bool]:
    """
    Parses GTFS time format (HH:MM:SS), correctly handling values past midnight (>24:00:00).
    Returns (minutes_from_midnight, is_next_day).
    Example: '25:30:00' -> (1530, True), with 1530 = 25*60 + 30.
    """
    parts = time_str.strip().split(":")
    if len(parts) < 2:
        return 0, False
    try:
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = int(parts[2]) if len(parts) > 2 else 0
        total_minutes = hours * 60 + minutes + (seconds // 60)
        is_next_day = hours >= 24
        return total_minutes, is_next_day
    except ValueError:
        return 0, False


def format_gtfs_time(minutes_from_midnight: int) -> str:
    """Formats minutes from midnight back into standard or extended HH:MM:SS."""
    hours = minutes_from_midnight // 60
    minutes = minutes_from_midnight % 60
    return f"{hours:02d}:{minutes:02d}:00"


def validate_and_extract_safe_zip(zip_bytes: bytes, target_dir: Path) -> List[str]:
    """
    Safely extracts a ZIP archive protecting against Zip Slip and Zip Bomb attacks.
    Returns list of relative file names extracted.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    target_dir_resolved = target_dir.resolve()

    extracted_files = []
    total_uncompressed_size = 0

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        infolist = zf.infolist()
        if len(infolist) > MAX_ARCHIVE_FILE_COUNT:
            raise ValueError(f"Zip archive contains {len(infolist)} files, exceeding limit of {MAX_ARCHIVE_FILE_COUNT}")

        for member in infolist:
            # Check uncompressed size
            total_uncompressed_size += member.file_size
            if total_uncompressed_size > MAX_UNCOMPRESSED_SIZE_BYTES:
                raise ValueError(
                    f"Decompressed archive size exceeds safety limit of {MAX_UNCOMPRESSED_SIZE_BYTES // (1024*1024)} MB"
                )

            # Zip Slip Defense: Canonicalize and verify member path stays within target_dir
            member_path = Path(member.filename)
            destination = (target_dir / member_path).resolve()

            if not destination.is_relative_to(target_dir_resolved):
                raise ZipSecurityError(f"Attempted path traversal in ZIP member '{member.filename}' (Zip Slip defense)")

            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as source, open(destination, "wb") as target:
                    target.write(source.read())
                extracted_files.append(str(member_path))

    return extracted_files


class GTFSIngestionEngine:
    """
    Engine to ingest, validate, and query GTFS feeds.
    Works with both in-memory byte streams and file system directories.
    """

    def __init__(self, source_id: str = "BMRCL_STATIC_GTFS"):
        self.source_id = source_id

    def parse_gtfs_directory(self, gtfs_dir: Path) -> Tuple[Dict[str, List[Dict[str, str]]], GTFSValidationReport]:
        """
        Parses all CSV/text files in a GTFS directory and performs comprehensive validation.
        """
        start_time = datetime.now()
        report = GTFSValidationReport(source_id=self.source_id, is_valid=True, status="VALIDATED")

        tables: Dict[str, List[Dict[str, str]]] = {
            "agency": [],
            "stops": [],
            "routes": [],
            "trips": [],
            "stop_times": [],
            "calendar": [],
            "calendar_dates": [],
            "shapes": [],
            "transfers": [],
            "frequencies": [],
        }

        # Check required files
        required_files = ["agency.txt", "stops.txt", "routes.txt", "trips.txt", "stop_times.txt"]
        for req in required_files:
            file_path = gtfs_dir / req
            if not file_path.exists():
                report.errors.append(f"Missing mandatory GTFS file: '{req}'")
                report.is_valid = False
                report.status = "REJECTED"

        if not report.is_valid:
            return tables, report

        # Read tables
        for table_name in tables.keys():
            txt_path = gtfs_dir / f"{table_name}.txt"
            if txt_path.exists():
                try:
                    with open(txt_path, "r", encoding="utf-8-sig") as f:
                        reader = csv.DictReader(f)
                        rows = [row for row in reader]
                        tables[table_name] = rows
                except Exception as e:
                    report.warnings.append(f"Error reading '{table_name}.txt': {e}")

        report.agency_count = len(tables["agency"])
        report.stops_count = len(tables["stops"])
        report.routes_count = len(tables["routes"])
        report.trips_count = len(tables["trips"])
        report.stop_times_count = len(tables["stop_times"])
        report.shapes_count = len(tables["shapes"])
        report.transfers_count = len(tables["transfers"])
        report.frequencies_count = len(tables["frequencies"])

        # 1. Validate Stops (Coordinates & Duplicates)
        stop_ids: Set[str] = set()
        duplicate_stops = 0
        invalid_coords = 0

        for stop in tables["stops"]:
            sid = stop.get("stop_id", "").strip()
            if not sid:
                report.warnings.append("Found stop record with empty stop_id")
                continue
            if sid in stop_ids:
                duplicate_stops += 1
            else:
                stop_ids.add(sid)

            # Coordinate validation
            try:
                lat = float(stop.get("stop_lat", 0.0))
                lon = float(stop.get("stop_lon", 0.0))
                if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                    invalid_coords += 1
            except (ValueError, TypeError):
                invalid_coords += 1

        if duplicate_stops > 0:
            report.warnings.append(f"Detected {duplicate_stops} duplicate stop_id records in stops.txt")
        if invalid_coords > 0:
            report.errors.append(f"Detected {invalid_coords} stops with invalid latitude/longitude ranges")
            report.status = "DEGRADED"

        # 2. Validate Routes
        route_ids: Set[str] = set()
        for route in tables["routes"]:
            rid = route.get("route_id", "").strip()
            if rid:
                route_ids.add(rid)

        # 3. Validate Trips & Referential Integrity to Routes
        trip_ids: Set[str] = set()
        orphan_trips = 0
        for trip in tables["trips"]:
            tid = trip.get("trip_id", "").strip()
            rid = trip.get("route_id", "").strip()
            if tid:
                trip_ids.add(tid)
            if rid and rid not in route_ids:
                orphan_trips += 1

        # 4. Validate Stop Times & Referential Integrity
        orphan_stop_times_trips = 0
        orphan_stop_times_stops = 0
        extended_time_count = 0

        for st in tables["stop_times"]:
            tid = st.get("trip_id", "").strip()
            sid = st.get("stop_id", "").strip()
            arr_time = st.get("arrival_time", "")

            if tid and tid not in trip_ids:
                orphan_stop_times_trips += 1
            if sid and sid not in stop_ids:
                orphan_stop_times_stops += 1

            if arr_time:
                _, is_next_day = parse_gtfs_time_to_minutes(arr_time)
                if is_next_day:
                    extended_time_count += 1

        report.referential_integrity = {
            "orphan_trips_to_routes": orphan_trips,
            "orphan_stop_times_to_trips": orphan_stop_times_trips,
            "orphan_stop_times_to_stops": orphan_stop_times_stops,
            "extended_midnight_times": extended_time_count,
            "unique_stops": len(stop_ids),
            "unique_routes": len(route_ids),
            "unique_trips": len(trip_ids),
        }

        if orphan_trips > 0:
            report.warnings.append(f"{orphan_trips} trips reference non-existent route_id values")
        if orphan_stop_times_trips > 0:
            report.warnings.append(f"{orphan_stop_times_trips} stop_times reference non-existent trip_id values")
        if orphan_stop_times_stops > 0:
            report.warnings.append(f"{orphan_stop_times_stops} stop_times reference non-existent stop_id values")

        report.duration_ms = int((datetime.now() - start_time).total_seconds() * 1000)
        return tables, report

    def ingest_zip_bytes(
        self,
        zip_bytes: bytes,
        db: Optional[Session] = None,
        city: str = "Bengaluru",
        agency_name: str = "BMRCL"
    ) -> GTFSValidationReport:
        """
        Extracts, validates, and persists a GTFS ZIP archive to the database.
        """
        hasher = hashlib.sha256()
        hasher.update(zip_bytes)
        checksum = hasher.hexdigest()

        # Temporary extraction directory
        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            try:
                validate_and_extract_safe_zip(zip_bytes, tmp_path)
            except Exception as e:
                report = GTFSValidationReport(
                    source_id=self.source_id,
                    is_valid=False,
                    status="REJECTED",
                    checksum_sha256=checksum,
                    errors=[f"Safe ZIP extraction failed: {str(e)}"]
                )
                return report

            tables, report = self.parse_gtfs_directory(tmp_path)
            report.checksum_sha256 = checksum

            # If valid and db provided, persist stops and routes
            if report.is_valid and db is not None:
                self._persist_to_database(tables, db, city, agency_name, checksum)

            return report

    def _persist_to_database(
        self,
        tables: Dict[str, List[Dict[str, str]]],
        db: Session,
        city: str,
        agency_name: str,
        checksum: str
    ):
        """Persists parsed stops and routes idempotently into database."""
        now = datetime.now(timezone.utc)

        # 1. Ingest Stops
        for stop in tables.get("stops", []):
            sid = stop.get("stop_id", "").strip()
            sname = stop.get("stop_name", "").strip()
            if not sid or not sname:
                continue

            try:
                lat = float(stop.get("stop_lat", 0.0))
                lon = float(stop.get("stop_lon", 0.0))
            except (ValueError, TypeError):
                continue

            loc_type = int(stop.get("location_type", 0) or 0)
            parent = stop.get("parent_station", "") or None
            wheelchair = int(stop.get("wheelchair_boarding", 0) or 0)
            platform_code = stop.get("platform_code", "") or None

            existing = db.query(RealTransportStop).filter(
                RealTransportStop.source_id == self.source_id,
                RealTransportStop.stop_id == sid
            ).first()

            if existing:
                existing.stop_name = sname
                existing.stop_lat = lat
                existing.stop_lon = lon
                existing.location_type = loc_type
                existing.parent_station = parent
                existing.wheelchair_boarding = wheelchair
                existing.platform_code = platform_code
            else:
                new_stop = RealTransportStop(
                    source_id=self.source_id,
                    stop_id=sid,
                    stop_name=sname,
                    stop_lat=lat,
                    stop_lon=lon,
                    location_type=loc_type,
                    parent_station=parent,
                    wheelchair_boarding=wheelchair,
                    platform_code=platform_code,
                    city=city,
                    agency_name=agency_name,
                    created_at=now
                )
                db.add(new_stop)

        # 2. Ingest Routes
        for route in tables.get("routes", []):
            rid = route.get("route_id", "").strip()
            short_name = route.get("route_short_name", "").strip() or rid
            long_name = route.get("route_long_name", "").strip() or short_name
            if not rid:
                continue

            rtype = int(route.get("route_type", 1) or 1)
            rcolor = route.get("route_color", "7B1FA2") or "7B1FA2"
            rtext = route.get("route_text_color", "FFFFFF") or "FFFFFF"
            agency_id = route.get("agency_id", agency_name) or agency_name

            existing = db.query(RealTransportRoute).filter(
                RealTransportRoute.source_id == self.source_id,
                RealTransportRoute.route_id == rid
            ).first()

            if existing:
                existing.route_short_name = short_name
                existing.route_long_name = long_name
                existing.route_type = rtype
                existing.route_color = rcolor
                existing.route_text_color = rtext
            else:
                new_route = RealTransportRoute(
                    source_id=self.source_id,
                    route_id=rid,
                    route_short_name=short_name,
                    route_long_name=long_name,
                    route_type=rtype,
                    route_color=rcolor,
                    route_text_color=rtext,
                    agency_id=agency_id,
                    city=city,
                    created_at=now
                )
                db.add(new_route)

        # 3. Record Ingestion Audit
        audit = DataIngestionAudit(
            ingestion_id=f"GTFS_{int(now.timestamp())}_{self.source_id}",
            source_id=self.source_id,
            filename="gtfs_feed.zip",
            records_ingested=len(tables.get("stops", [])) + len(tables.get("routes", [])),
            records_failed=0,
            status="SUCCESS",
            checksum=checksum,
            performed_by="system",
            created_at=now
        )
        db.add(audit)
        db.commit()
