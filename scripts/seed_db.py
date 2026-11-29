"""
TransitPulse AI - Database Seeder & Schema Initializer
Creates all tables and seeds default administrative users, stations, platforms,
initial settings, sample alerts, incidents, and latest passenger observations.
"""

import os
import pandas as pd
from datetime import datetime, timedelta
from sqlalchemy.orm import Session

from backend.database import engine, Base, SessionLocal
from backend.models.models import (
    User, Station, Platform, PassengerReading, CrowdAlert,
    Incident, ApplicationSetting, ModelVersion
)
from backend.security.security import get_password_hash
from ml.data_generator import STATIONS_METADATA


def init_db(db: Session = None):
    """Initializes tables and seeds initial data."""
    Base.metadata.create_all(bind=engine)

    close_session = False
    if db is None:
        db = SessionLocal()
        close_session = True

    try:
        # 1. Seed Users (Configured via secure environment variables in production)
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

        # 2. Seed Stations & Platforms
        if db.query(Station).count() == 0:
            print("Seeding stations and platforms...")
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
            print(f"  Created {len(STATIONS_METADATA)} stations with platform definitions.")

        # 3. Seed Application Settings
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

        # 4. Seed Initial Incidents
        if db.query(Incident).count() == 0:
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
                    reported_at=datetime.utcnow() - timedelta(minutes=45)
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
                    reported_at=datetime.utcnow() - timedelta(minutes=20)
                )
            ]
            db.add_all(incidents)
            db.commit()

        # 5. Seed Initial Crowd Alerts
        if db.query(CrowdAlert).count() == 0:
            alerts = [
                CrowdAlert(
                    alert_id="ALT-8801",
                    station_id="STN_001",
                    severity="HIGH",
                    trigger_reason="Occupancy reached 84.5% (approaching 85% threshold)",
                    recommended_action="Activate crowd containment protocol and meter entry turnstiles.",
                    is_acknowledged=False,
                    timestamp=datetime.utcnow() - timedelta(minutes=15)
                ),
                CrowdAlert(
                    alert_id="ALT-8802",
                    station_id="STN_002",
                    severity="MEDIUM",
                    trigger_reason="Elevated platform density (72.8%) detected on Platform 2",
                    recommended_action="Increase monitoring frequency and prepare standby marshals.",
                    is_acknowledged=True,
                    acknowledged_by="operator",
                    acknowledged_at=datetime.utcnow() - timedelta(minutes=5),
                    timestamp=datetime.utcnow() - timedelta(minutes=30)
                )
            ]
            db.add_all(alerts)
            db.commit()

        # 6. Seed Recent Passenger Readings (from sample data if empty)
        if db.query(PassengerReading).count() == 0:
            sample_file = "data/samples/sample_passenger_data.csv"
            if os.path.exists(sample_file):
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

        # 8. Seed Feature 11 Data Source Registry
        from backend.data_engineering.registry import seed_data_source_registry
        sources_seeded = seed_data_source_registry(db)
        if sources_seeded > 0:
            print(f"  Seeded {sources_seeded} canonical data sources into registry.")

        print("Database schema verified and seed data populated successfully.")
    finally:
        if close_session:
            db.close()


if __name__ == "__main__":
    init_db()
