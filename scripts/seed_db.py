"""
TransitPulse AI - Database Seeder & Schema Initializer
Creates and verifies schema, ensures PostgreSQL compatibility, and seeds baseline
administrative users, application settings, and canonical data source registry.
Demo fixtures (stations, sample incidents, alerts, passenger readings) are strictly
separated and skipped in production cloud environments.
"""

import os
import logging
from datetime import datetime, timedelta, timezone
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.config import settings
from backend.database import engine as default_engine, Base, SessionLocal
from backend.models.models import (
    User, Station, Platform, PassengerReading, CrowdAlert,
    Incident, ApplicationSetting, ModelVersion, DataSourceRegistry
)
from backend.security.security import get_password_hash

logger = logging.getLogger("uvicorn.error")


def utcnow():
    """Returns timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def verify_schema_and_connectivity(target_engine=None):
    """
    Verifies database connectivity with SELECT 1, ensures all tables exist,
    and applies safe idempotent PostgreSQL schema adjustments if necessary.
    """
    if target_engine is None:
        target_engine = default_engine

    # 1. Verify connectivity
    with target_engine.connect() as conn:
        conn.execute(text("SELECT 1"))

    # 2. Ensure all tables exist without dropping or resetting existing tables
    Base.metadata.create_all(bind=target_engine)

    # 3. PostgreSQL schema compatibility: ensure data_source_registry column widths
    if target_engine.dialect.name == "postgresql":
        try:
            with target_engine.begin() as conn:
                conn.execute(text("ALTER TABLE data_source_registry ALTER COLUMN category TYPE VARCHAR(64);"))
                conn.execute(text("ALTER TABLE data_source_registry ALTER COLUMN data_freshness TYPE VARCHAR(128);"))
                conn.execute(text("ALTER TABLE data_source_registry ALTER COLUMN dataset_name TYPE VARCHAR(256);"))
                conn.execute(text("ALTER TABLE data_source_registry ALTER COLUMN publisher TYPE VARCHAR(256);"))
                conn.execute(text("ALTER TABLE data_source_registry ALTER COLUMN license TYPE VARCHAR(256);"))
                conn.execute(text("ALTER TABLE data_source_registry ALTER COLUMN version TYPE VARCHAR(64);"))
        except Exception as exc:
            logger.warning(f"PostgreSQL schema compatibility update check: {exc}")


def seed_essential_records(db: Session):
    """
    Seeds essential operational baseline data required for production:
    - Administrative, Operator, and Viewer initial user accounts (if empty)
    - Application configuration settings (if empty)
    - Feature 11 Canonical Data Source Registry (idempotent, per-item safe)
    Does NOT seed demo simulation stations, sample incidents, or sensor readings.
    """
    # 1. Seed Users (Configured via secure environment variables in production)
    try:
        if db.query(User).count() == 0:
            print("Seeding initial administrative users...")
            from backend.config import get_initial_account_password

            admin_pwd = get_initial_account_password("admin")
            operator_pwd = get_initial_account_password("operator")
            viewer_pwd = get_initial_account_password("viewer")

            users = [
                User(
                    email="admin@transitpulse.io",
                    username="admin",
                    hashed_password=get_password_hash(admin_pwd),
                    role="admin",
                    full_name="Transit Operations Administrator",
                    is_active=True
                ),
                User(
                    email="operator@transitpulse.io",
                    username="operator",
                    hashed_password=get_password_hash(operator_pwd),
                    role="operator",
                    full_name="Control Room Dispatch Operator",
                    is_active=True
                ),
                User(
                    email="viewer@transitpulse.io",
                    username="viewer",
                    hashed_password=get_password_hash(viewer_pwd),
                    role="viewer",
                    full_name="Public Transit Observer",
                    is_active=True
                )
            ]
            db.add_all(users)
            db.commit()
            print("  Created admin, operator, and viewer accounts.")
    except Exception as exc:
        db.rollback()
        logger.warning(f"Initial user verification/seeding warning: {exc}")

    # 2. Seed Application Settings
    try:
        if db.query(ApplicationSetting).count() == 0:
            settings_list = [
                ApplicationSetting(setting_key="crowd_threshold_critical", setting_value="85.0", description="Occupancy percentage for Critical Alert"),
                ApplicationSetting(setting_key="crowd_threshold_high", setting_value="75.0", description="Occupancy percentage for High Alert"),
                ApplicationSetting(setting_key="crowd_threshold_moderate", setting_value="60.0", description="Occupancy percentage for Moderate Warning"),
                ApplicationSetting(setting_key="simulation_refresh_seconds", setting_value="5", description="Interval in seconds for live simulation update"),
                ApplicationSetting(setting_key="active_forecaster", setting_value="XGBoost Regressor", description="Primary Machine Learning algorithm"),
            ]
            db.add_all(settings_list)
            db.commit()
    except Exception as exc:
        db.rollback()
        logger.warning(f"Application setting verification/seeding warning: {exc}")

    # 3. Seed Feature 11 Data Source Registry (idempotent, per-item safe)
    try:
        from backend.data_engineering.registry import seed_data_source_registry
        sources_seeded = seed_data_source_registry(db)
        if sources_seeded > 0:
            print(f"  Seeded {sources_seeded} canonical data sources into registry.")
    except Exception as exc:
        db.rollback()
        logger.warning(f"Data source registry seeding warning: {exc}")


def seed_demo_records(db: Session):
    """
    Seeds demo simulation data (stations STN_001..STN_006, sample incidents,
    sample alerts, and sample passenger readings from CSV).
    Strictly deferred and skipped in production cloud environments.
    """
    # 1. Seed Stations & Platforms (lazy load STATIONS_METADATA to avoid importing numpy/pandas at startup)
    try:
        if db.query(Station).count() == 0:
            print("Seeding demo stations and platforms...")
            from ml.data_generator import STATIONS_METADATA

            for sid, meta in STATIONS_METADATA.items():
                stn = Station(
                    station_id=sid,
                    name=meta["name"],
                    capacity=meta["capacity"],
                    base_flow=meta["base_flow"],
                    zone=meta["zone"],
                    platform_count=meta["platforms"],
                    is_active=True
                )
                db.add(stn)
                db.flush()

                # Add platforms
                for p_num in range(1, meta["platforms"] + 1):
                    plat = Platform(
                        station_id=sid,
                        platform_number=p_num,
                        name=f"Platform {p_num}",
                        length_meters=140.0,
                        current_occupancy_pct=50.0
                    )
                    db.add(plat)
            db.commit()
            print(f"  Created {len(STATIONS_METADATA)} demo stations with platform definitions.")
    except Exception as exc:
        db.rollback()
        logger.warning(f"Demo stations seeding warning: {exc}")

    # 2. Seed Initial Incidents
    try:
        if db.query(Incident).count() == 0:
            now_dt = datetime.now(timezone.utc)
            incidents = [
                Incident(
                    incident_id="INC-2026-001",
                    station_id="STN_001",
                    severity="HIGH",
                    title="Platform 3 Rush Hour Queue Accumulation",
                    description="Passenger surge detected exceeding 82% platform capacity during interchange transfer.",
                    status="INVESTIGATING",
                    recommended_action="Dispatch station marshals and modulate entry escalators.",
                    assigned_operator="operator",
                    reported_at=now_dt - timedelta(minutes=45)
                ),
                Incident(
                    incident_id="INC-2026-002",
                    station_id="STN_002",
                    severity="MEDIUM",
                    title="Inbound Train Headway Delay",
                    description="Signal delay on East Line causing 7-minute headway extension.",
                    status="OPEN",
                    recommended_action="Broadcast passenger announcements and deploy standby service train.",
                    assigned_operator="operator",
                    reported_at=now_dt - timedelta(minutes=20)
                )
            ]
            db.add_all(incidents)
            db.commit()
    except Exception as exc:
        db.rollback()
        logger.warning(f"Demo incidents seeding warning: {exc}")

    # 3. Seed Initial Crowd Alerts
    try:
        if db.query(CrowdAlert).count() == 0:
            now_dt = datetime.now(timezone.utc)
            alerts = [
                CrowdAlert(
                    alert_id="ALT-8801",
                    station_id="STN_001",
                    severity="HIGH",
                    trigger_reason="Occupancy reached 84.5% (approaching 85% threshold)",
                    recommended_action="Activate crowd containment protocol and meter entry turnstiles.",
                    is_acknowledged=False,
                    timestamp=now_dt - timedelta(minutes=15)
                ),
                CrowdAlert(
                    alert_id="ALT-8802",
                    station_id="STN_002",
                    severity="MEDIUM",
                    trigger_reason="Elevated platform density (72.8%) detected on Platform 2",
                    recommended_action="Increase monitoring frequency and prepare standby marshals.",
                    is_acknowledged=True,
                    acknowledged_by="operator",
                    acknowledged_at=now_dt - timedelta(minutes=5),
                    timestamp=now_dt - timedelta(minutes=30)
                )
            ]
            db.add_all(alerts)
            db.commit()
    except Exception as exc:
        db.rollback()
        logger.warning(f"Demo alerts seeding warning: {exc}")

    # 4. Seed Recent Passenger Readings (from sample CSV if empty)
    try:
        if db.query(PassengerReading).count() == 0:
            sample_file = "data/samples/sample_passenger_data.csv"
            if os.path.exists(sample_file):
                import pandas as pd
                print("Seeding recent passenger readings into database...")
                sample_df = pd.read_csv(sample_file).groupby("station_id").tail(50).reset_index(drop=True)
                readings = []
                for _, r in sample_df.iterrows():
                    ts = pd.to_datetime(r["timestamp"])
                    readings.append(PassengerReading(
                        timestamp=ts,
                        station_id=r["station_id"],
                        passenger_count=int(r["passenger_count"]),
                        passenger_entries=int(r.get("passenger_entries", 0)),
                        passenger_exits=int(r.get("passenger_exits", 0)),
                        occupancy_percentage=float(r["occupancy_percentage"]),
                        weather_conditions=str(r.get("weather_conditions", "Clear")),
                        temperature=float(r.get("temperature", 26.0)),
                        rainfall=float(r.get("rainfall", 0.0)),
                        service_delay=float(r.get("service_delay", 0.0)),
                        crowd_risk_level=str(r.get("crowd_risk_level", "Normal")),
                        data_source=str(r.get("data_source", "Simulated_Sensor_IoT_V2"))
                    ))
                db.bulk_save_objects(readings)
                db.commit()
                print(f"  Inserted {len(readings)} recent historical sensor readings.")
    except Exception as exc:
        db.rollback()
        logger.warning(f"Demo passenger readings seeding warning: {exc}")


def verify_and_prepare_database(target_engine=None, db: Session = None, demo: bool = None):
    """
    Primary database readiness entry point for application lifespan.
    - Verifies connectivity & schema readiness.
    - Seeds essential baseline records (users, settings, data source registry).
    - In production (settings.ENVIRONMENT == 'production' and not DEMO_MODE), skips demo data.
    - In development/testing, optionally populates demo fixtures.
    """
    if target_engine is None:
        target_engine = default_engine

    verify_schema_and_connectivity(target_engine)

    close_session = False
    if db is None:
        db = SessionLocal()
        close_session = True

    try:
        # Seed essential operational records
        seed_essential_records(db)

        # Determine whether demo data should be seeded
        if demo is None:
            is_production = (
                settings.ENVIRONMENT.lower() == "production"
                or os.getenv("RENDER") is not None
                or os.getenv("ENVIRONMENT", "").lower() == "production"
            )
            # In production cloud environments, never run demo seeding on startup
            if is_production:
                demo = False
            else:
                demo = bool(getattr(settings, "DEMO_MODE", True))

        if demo:
            seed_demo_records(db)
            print("Database schema verified and all baseline/demo data populated successfully.")
        else:
            print("Production database ready: schema and essential records verified (demo data seeding omitted).")
    finally:
        if close_session:
            db.close()


def init_db(db: Session = None, demo: bool = None):
    """
    Backward-compatible wrapper for database initialization.
    Calls verify_and_prepare_database().
    """
    verify_and_prepare_database(target_engine=default_engine, db=db, demo=demo)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="TransitPulse AI Database Initializer")
    parser.add_argument("--demo", action="store_true", default=None, help="Force demo data seeding")
    parser.add_argument("--no-demo", action="store_true", help="Omit demo data seeding")
    parser.add_argument("--schema-only", action="store_true", help="Only verify connectivity and schema")
    args = parser.parse_args()

    if args.schema_only:
        verify_schema_and_connectivity()
        print("Database schema verified successfully.")
    else:
        demo_flag = False if args.no_demo else (True if args.demo else None)
        init_db(demo=demo_flag)
