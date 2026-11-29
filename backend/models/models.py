"""
TransitPulse AI - Relational Database Models (SQLAlchemy ORM)
Enterprise-grade schema covering users, stations, platform geometry, time-series
passenger readings, forecasting audits, alerts, incidents, anomalies, and logs.
"""

from datetime import datetime, timezone
from sqlalchemy import (
    Column, Integer, String, Float, Boolean, DateTime,
    ForeignKey, Text, Index, UniqueConstraint
)
from sqlalchemy.orm import relationship
from backend.database import Base


def utcnow():
    """Returns timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(128), unique=True, index=True, nullable=False)
    username = Column(String(64), unique=True, index=True, nullable=False)
    hashed_password = Column(String(256), nullable=False)
    role = Column(String(32), default="viewer", nullable=False)  # admin, operator, viewer
    full_name = Column(String(128), default="")
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=utcnow)

    # Relationships
    incidents_assigned = relationship("Incident", back_populates="operator_rel")


class Station(Base):
    __tablename__ = "stations"

    id = Column(Integer, primary_key=True, index=True)
    station_id = Column(String(32), unique=True, index=True, nullable=False)
    name = Column(String(128), index=True, nullable=False)
    capacity = Column(Integer, nullable=False)
    base_flow = Column(Integer, default=500)
    zone = Column(String(64), default="Central")
    platform_count = Column(Integer, default=2)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=utcnow)

    # Relationships
    platforms = relationship("Platform", back_populates="station", cascade="all, delete-orphan")
    readings = relationship("PassengerReading", back_populates="station", cascade="all, delete-orphan")
    alerts = relationship("CrowdAlert", back_populates="station", cascade="all, delete-orphan")
    incidents = relationship("Incident", back_populates="station", cascade="all, delete-orphan")


class Platform(Base):
    __tablename__ = "platforms"

    id = Column(Integer, primary_key=True, index=True)
    station_id = Column(String(32), ForeignKey("stations.station_id"), nullable=False, index=True)
    platform_number = Column(Integer, nullable=False)
    name = Column(String(64), default="")
    length_meters = Column(Float, default=140.0)
    current_occupancy_pct = Column(Float, default=0.0)

    station = relationship("Station", back_populates="platforms")


class PassengerReading(Base):
    __tablename__ = "passenger_readings"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, index=True, nullable=False)
    station_id = Column(String(32), ForeignKey("stations.station_id"), nullable=False, index=True)
    passenger_count = Column(Integer, nullable=False)
    passenger_entries = Column(Integer, default=0)
    passenger_exits = Column(Integer, default=0)
    occupancy_percentage = Column(Float, nullable=False)
    weather_conditions = Column(String(32), default="Clear")
    temperature = Column(Float, default=26.0)
    rainfall = Column(Float, default=0.0)
    service_delay = Column(Float, default=0.0)
    crowd_risk_level = Column(String(32), default="Normal")  # Normal, Moderate, High, Critical
    data_source = Column(String(64), default="Simulated_Sensor_IoT_V2")

    station = relationship("Station", back_populates="readings")

    __table_args__ = (
        Index("idx_reading_station_time", "station_id", "timestamp"),
    )


class HistoricalForecast(Base):
    __tablename__ = "historical_forecasts"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=utcnow, index=True)
    station_id = Column(String(32), ForeignKey("stations.station_id"), nullable=False, index=True)
    horizon_minutes = Column(Integer, nullable=False)
    model_name = Column(String(64), nullable=False)
    predicted_count = Column(Integer, nullable=False)
    predicted_occupancy_pct = Column(Float, nullable=False)
    lower_bound = Column(Integer, default=0)
    upper_bound = Column(Integer, default=0)
    crowd_risk_level = Column(String(32), default="Normal")


class CrowdAlert(Base):
    __tablename__ = "crowd_alerts"

    id = Column(Integer, primary_key=True, index=True)
    alert_id = Column(String(64), unique=True, index=True, nullable=False)
    station_id = Column(String(32), ForeignKey("stations.station_id"), nullable=False, index=True)
    severity = Column(String(32), default="MEDIUM")  # INFO, MEDIUM, HIGH, CRITICAL
    timestamp = Column(DateTime, default=utcnow, index=True)
    trigger_reason = Column(Text, nullable=False)
    recommended_action = Column(Text, nullable=False)
    is_acknowledged = Column(Boolean, default=False)
    acknowledged_by = Column(String(64), nullable=True)
    acknowledged_at = Column(DateTime, nullable=True)

    station = relationship("Station", back_populates="alerts")


class Incident(Base):
    __tablename__ = "incidents"

    id = Column(Integer, primary_key=True, index=True)
    incident_id = Column(String(64), unique=True, index=True, nullable=False)
    station_id = Column(String(32), ForeignKey("stations.station_id"), nullable=False, index=True)
    severity = Column(String(32), default="HIGH")  # LOW, MEDIUM, HIGH, CRITICAL
    title = Column(String(256), nullable=False)
    description = Column(Text, nullable=False)
    status = Column(String(32), default="OPEN", index=True)  # OPEN, INVESTIGATING, RESOLVED, CLOSED
    recommended_action = Column(Text, default="")
    assigned_operator = Column(String(64), ForeignKey("users.username"), nullable=True)
    reported_at = Column(DateTime, default=utcnow, index=True)
    resolved_at = Column(DateTime, nullable=True)

    station = relationship("Station", back_populates="incidents")
    operator_rel = relationship("User", back_populates="incidents_assigned")


class AnomalyRecord(Base):
    __tablename__ = "anomaly_records"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=utcnow, index=True)
    station_id = Column(String(32), ForeignKey("stations.station_id"), nullable=False, index=True)
    anomaly_score = Column(Float, nullable=False)
    is_anomaly = Column(Boolean, default=True)
    explanation = Column(Text, nullable=False)
    investigated_status = Column(String(32), default="PENDING")  # PENDING, CONFIRMED, FALSE_POSITIVE


class DetectionSession(Base):
    __tablename__ = "detection_sessions"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(64), unique=True, index=True, nullable=False)
    source_type = Column(String(32), default="video")  # image, video, webcam, stream
    filename = Column(String(256), default="")
    total_frames = Column(Integer, default=0)
    total_detected_passengers = Column(Integer, default=0)
    unique_tracked_persons = Column(Integer, default=0)
    processing_speed_fps = Column(Float, default=0.0)
    created_at = Column(DateTime, default=utcnow)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, index=True)
    version = Column(String(64), nullable=False)
    model_name = Column(String(64), nullable=False)
    target_horizon_min = Column(Integer, default=30)
    mae = Column(Float, default=0.0)
    rmse = Column(Float, default=0.0)
    r2_score = Column(Float, default=0.0)
    mape = Column(Float, default=0.0)
    trained_at = Column(DateTime, default=utcnow)
    is_active = Column(Boolean, default=True)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=utcnow, index=True)
    user_id = Column(String(64), default="system")
    action = Column(String(128), nullable=False)
    details = Column(Text, default="")
    ip_address = Column(String(64), default="127.0.0.1")


class ApplicationSetting(Base):
    __tablename__ = "application_settings"

    id = Column(Integer, primary_key=True, index=True)
    setting_key = Column(String(64), unique=True, index=True, nullable=False)
    setting_value = Column(String(256), nullable=False)
    description = Column(String(256), default="")
    updated_at = Column(DateTime, default=utcnow)


class PredictiveCrowdAlert(Base):
    """Predictive early-warning crowd alerts with lifecycle status and audit tracking."""
    __tablename__ = "predictive_crowd_alerts"

    id = Column(Integer, primary_key=True, index=True)
    alert_id = Column(String(64), unique=True, index=True, nullable=False)
    station_id = Column(String(32), ForeignKey("stations.station_id"), nullable=False, index=True)
    zone_id = Column(String(64), nullable=False, index=True)
    risk_category = Column(String(32), default="HIGH", index=True)  # LOW, MODERATE, ELEVATED, HIGH, CRITICAL
    risk_score = Column(Float, nullable=False)
    current_density = Column(Float, default=0.0)
    predicted_density = Column(Float, default=0.0)
    critical_density = Column(Float, default=2.5)
    forecast_horizon_min = Column(Integer, default=15)
    warning_lead_time_min = Column(Float, default=10.0)
    confidence_pct = Column(Float, default=85.0)
    contributing_factors = Column(Text, default="{}")
    recommended_intervention = Column(Text, default="")
    telemetry_timestamp = Column(DateTime, default=utcnow)
    status = Column(String(32), default="ACTIVE", index=True)  # ACTIVE, ACKNOWLEDGED, RESOLVED, DISMISSED
    acknowledged_by = Column(String(64), nullable=True)
    acknowledged_at = Column(DateTime, nullable=True)
    resolved_by = Column(String(64), nullable=True)
    resolved_at = Column(DateTime, nullable=True)
    dismiss_reason = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utcnow, index=True)


class PredictiveRiskSnapshot(Base):
    """Historical record of multi-horizon station crowd risk evaluations."""
    __tablename__ = "predictive_risk_snapshots"

    id = Column(Integer, primary_key=True, index=True)
    snapshot_id = Column(String(64), unique=True, index=True, nullable=False)
    station_id = Column(String(32), ForeignKey("stations.station_id"), nullable=False, index=True)
    timestamp = Column(DateTime, default=utcnow, index=True)
    horizon_minutes = Column(Integer, default=15)
    overall_risk_score = Column(Float, nullable=False)
    overall_risk_category = Column(String(32), default="LOW")
    highest_risk_zone = Column(String(64), default="")
    predicted_population = Column(Integer, default=0)
    hotspot_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=utcnow)


class DataSourceRegistry(Base):
    """
    Feature 11: Real-World Data Source Registry.
    Tracks provenance, licensing, freshness, validation, and checksums for all ingested datasets.
    """
    __tablename__ = "data_source_registry"

    id = Column(Integer, primary_key=True, index=True)
    source_id = Column(String(64), unique=True, index=True, nullable=False)
    dataset_name = Column(String(256), nullable=False)
    publisher = Column(String(256), nullable=False)
    region = Column(String(64), nullable=False)
    source_url = Column(String(512), nullable=False)
    dataset_type = Column(String(64), nullable=False)  # GTFS_SCHEDULE, RIDERSHIP_TIMESERIES, GEOGRAPHIC_NETWORK
    category = Column(String(64), nullable=False, default="REAL_STATIC")  # REAL_HISTORICAL, REAL_STATIC, REAL_REALTIME, SYNTHETIC, SIMULATED, HYBRID
    license = Column(String(256), default="Open Data")
    last_download = Column(DateTime, nullable=True)
    last_observation = Column(DateTime, nullable=True)
    data_freshness = Column(String(128), default="Static / Historical")
    record_count = Column(Integer, default=0)
    validation_status = Column(String(32), default="VALIDATED")  # VALIDATED, DEGRADED, PENDING, ERROR
    file_checksum = Column(String(128), default="")
    version = Column(String(64), default="1.0.0")
    known_limitations = Column(Text, default="")
    created_at = Column(DateTime, default=utcnow)
    updated_at = Column(DateTime, default=utcnow)


class RealTransportStop(Base):
    """
    Feature 11: Real-world physical transport stops / stations.
    Strictly isolated from fictional synthetic station IDs (STN_001..STN_006).
    """
    __tablename__ = "real_transport_stops"

    id = Column(Integer, primary_key=True, index=True)
    source_id = Column(String(64), ForeignKey("data_source_registry.source_id"), nullable=False, index=True)
    stop_id = Column(String(64), index=True, nullable=False)
    stop_name = Column(String(128), index=True, nullable=False)
    stop_lat = Column(Float, nullable=False)
    stop_lon = Column(Float, nullable=False)
    location_type = Column(Integer, default=0)  # 0=stop/platform, 1=station, 2=entrance/exit
    parent_station = Column(String(64), nullable=True)
    wheelchair_boarding = Column(Integer, default=0)
    zone_id = Column(String(64), nullable=True)
    platform_code = Column(String(32), nullable=True)
    city = Column(String(64), default="Bengaluru", index=True)
    agency_name = Column(String(64), default="BMRCL")
    created_at = Column(DateTime, default=utcnow)

    __table_args__ = (
        UniqueConstraint("source_id", "stop_id", name="uq_source_stop"),
    )


class RealTransportRoute(Base):
    """
    Feature 11: Real-world transit corridors, metro lines, and bus routes.
    """
    __tablename__ = "real_transport_routes"

    id = Column(Integer, primary_key=True, index=True)
    source_id = Column(String(64), ForeignKey("data_source_registry.source_id"), nullable=False, index=True)
    route_id = Column(String(64), index=True, nullable=False)
    route_short_name = Column(String(64), nullable=False)
    route_long_name = Column(String(128), nullable=False)
    route_type = Column(Integer, default=1)  # 0=tram, 1=subway/metro, 2=rail, 3=bus
    route_color = Column(String(16), default="7B1FA2")
    route_text_color = Column(String(16), default="FFFFFF")
    agency_id = Column(String(64), default="BMRCL")
    city = Column(String(64), default="Bengaluru", index=True)
    created_at = Column(DateTime, default=utcnow)

    __table_args__ = (
        UniqueConstraint("source_id", "route_id", name="uq_source_route"),
    )


class RealHistoricalRidership(Base):
    """
    Feature 11: Genuine historical ridership and boardings time series.
    Preserves original temporal granularity; distinguishes turnstile entries from platform crowd occupancy.
    """
    __tablename__ = "real_historical_ridership"

    id = Column(Integer, primary_key=True, index=True)
    source_id = Column(String(64), ForeignKey("data_source_registry.source_id"), nullable=False, index=True)
    station_id = Column(String(64), index=True, nullable=False)
    station_name = Column(String(128), index=True, nullable=False)
    date = Column(DateTime, index=True, nullable=False)
    day_type = Column(String(16), default="W")  # W=Weekday, A=Saturday, U=Sunday/Holiday
    ridership_count = Column(Integer, nullable=False)  # Turnstile entries or daily boardings
    metric_type = Column(String(32), default="turnstile_entries")  # turnstile_entries, line_ridership, total_boardings
    city = Column(String(64), default="Chicago", index=True)
    is_synthetic = Column(Boolean, default=False)
    created_at = Column(DateTime, default=utcnow)

    __table_args__ = (
        Index("idx_real_ridership_station_date", "station_id", "date"),
        UniqueConstraint("source_id", "station_id", "date", name="uq_source_station_date"),
    )


class DataIngestionAudit(Base):
    """
    Feature 11: Complete audit log for dataset imports, GTFS parses, and refresh operations.
    """
    __tablename__ = "data_ingestion_audits"

    id = Column(Integer, primary_key=True, index=True)
    ingestion_id = Column(String(64), unique=True, index=True, nullable=False)
    source_id = Column(String(64), nullable=False, index=True)
    source_url = Column(String(512), nullable=True)
    filename = Column(String(256), nullable=True)
    records_ingested = Column(Integer, default=0)
    records_failed = Column(Integer, default=0)
    status = Column(String(32), default="SUCCESS")  # SUCCESS, FAILED, PARTIAL
    checksum = Column(String(128), default="")
    duration_ms = Column(Integer, default=0)
    performed_by = Column(String(64), default="system")
    error_details = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utcnow, index=True)


