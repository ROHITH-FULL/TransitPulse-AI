"""
TransitPulse AI - Pydantic Request & Response Schemas
Provides strict validation, type enforcement, and OpenAPI documentation schemas.
"""

from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, ConfigDict


# --- Authentication & User Schemas ---
class UserBase(BaseModel):
    email: str = Field(..., description="User email address")
    username: str = Field(..., min_length=3, max_length=50)
    full_name: Optional[str] = ""
    role: Optional[str] = "viewer"  # admin, operator, viewer


class UserCreate(UserBase):
    password: str = Field(..., min_length=6)


class UserLogin(BaseModel):
    username: str
    password: str


class UserResponse(UserBase):
    id: int
    is_active: bool
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    username: str
    full_name: str


# --- Station & Platform Schemas ---
class PlatformResponse(BaseModel):
    id: int
    platform_number: int
    name: str
    length_meters: float
    current_occupancy_pct: float

    model_config = ConfigDict(from_attributes=True)


class StationBase(BaseModel):
    station_id: str
    name: str
    capacity: int = Field(..., gt=0)
    base_flow: Optional[int] = 500
    zone: Optional[str] = "Central"
    platform_count: Optional[int] = 2


class StationCreate(StationBase):
    pass


class StationUpdate(BaseModel):
    name: Optional[str] = None
    capacity: Optional[int] = None
    base_flow: Optional[int] = None
    zone: Optional[str] = None
    platform_count: Optional[int] = None
    is_active: Optional[bool] = None


class StationResponse(StationBase):
    id: int
    is_active: bool
    created_at: datetime
    platforms: List[PlatformResponse] = []
    current_passengers: Optional[int] = 0
    current_occupancy_pct: Optional[float] = 0.0
    current_risk_level: Optional[str] = "Normal"
    entries_per_min: Optional[int] = 0
    exits_per_min: Optional[int] = 0
    telemetry_status: Optional[str] = "ONLINE"

    model_config = ConfigDict(from_attributes=True)


# --- Passenger & Telemetry Schemas ---
class PassengerSnapshot(BaseModel):
    station_id: str
    station_name: str
    zone: str
    passenger_count: int
    capacity: int
    occupancy_percentage: float
    entries_per_min: int
    exits_per_min: int
    net_flow: int
    risk_level: str
    weather: str
    service_delay_min: float
    timestamp: datetime


class NetworkSummary(BaseModel):
    total_passengers: int
    total_capacity: int
    network_occupancy_pct: float
    active_stations_count: int
    critical_stations_count: int
    high_density_stations_count: int
    net_network_flow_per_min: int
    operating_status: str  # NORMAL, ELEVATED, CRITICAL
    last_updated: datetime
    active_alerts_count: int
    open_incidents_count: int
    reporting_stations_count: Optional[int] = None
    offline_stations_count: Optional[int] = 0


class PassengerReadingResponse(BaseModel):
    id: int
    timestamp: datetime
    station_id: str
    passenger_count: int
    passenger_entries: int
    passenger_exits: int
    occupancy_percentage: float
    weather_conditions: str
    temperature: float
    rainfall: float
    service_delay: float
    crowd_risk_level: str
    data_source: str

    model_config = ConfigDict(from_attributes=True)


# --- Forecast & ML Schemas ---
class ForecastRequest(BaseModel):
    station_id: str
    horizon_minutes: int = Field(30, description="15, 30, 45, 60, or 90 minutes ahead")
    model_name: Optional[str] = "xgboost"  # xgboost, random_forest, persistence
    alert_threshold: Optional[float] = 85.0


class MultiHorizonForecastRequest(BaseModel):
    station_id: str
    horizons: List[int] = [15, 30, 45, 60, 90]
    model_name: Optional[str] = "xgboost"
    alert_threshold: Optional[float] = 85.0


class ForecastHorizonOutput(BaseModel):
    horizon_minutes: int
    predicted_passenger_count: int
    predicted_occupancy_pct: float
    confidence_interval_95: Dict[str, int]
    confidence_interval_80: Optional[Dict[str, int]] = None
    uncertainty_method: Optional[str] = "Split-Conformal Empirical Quantiles"
    empirical_coverage_95_pct: Optional[float] = 95.0
    crowd_risk_level: str
    recommended_action: str
    delta_from_current: int


class ForecastResponse(BaseModel):
    station_id: str
    station_name: str
    station_capacity: int
    current_passenger_count: int
    current_occupancy_pct: float
    alert_threshold_pct: float
    threshold_breach_expected_in_min: Optional[int] = None
    model_used: str
    forecasts: Dict[str, ForecastHorizonOutput]


# --- Alert Schemas ---
class AlertResponse(BaseModel):
    id: int
    alert_id: str
    station_id: str
    severity: str
    timestamp: datetime
    trigger_reason: str
    recommended_action: str
    is_acknowledged: bool
    acknowledged_by: Optional[str] = None
    acknowledged_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


# --- Incident Schemas ---
class IncidentCreate(BaseModel):
    station_id: str
    severity: str = "HIGH"  # LOW, MEDIUM, HIGH, CRITICAL
    title: str = Field(..., max_length=256)
    description: str
    recommended_action: Optional[str] = ""
    assigned_operator: Optional[str] = None


class IncidentStatusUpdate(BaseModel):
    status: str = Field(..., description="OPEN, INVESTIGATING, RESOLVED, CLOSED")


class IncidentResponse(BaseModel):
    id: int
    incident_id: str
    station_id: str
    severity: str
    title: str
    description: str
    status: str
    recommended_action: str
    assigned_operator: Optional[str] = None
    reported_at: datetime
    resolved_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


# --- Anomaly Schemas ---
class AnomalyResponse(BaseModel):
    id: int
    timestamp: datetime
    station_id: str
    anomaly_score: float
    is_anomaly: bool
    explanation: str
    investigated_status: str

    model_config = ConfigDict(from_attributes=True)


# --- Detection Session Schemas ---
class DetectionSessionResponse(BaseModel):
    id: int
    session_id: str
    source_type: str
    filename: str
    total_frames: int
    total_detected_passengers: int
    unique_tracked_persons: int
    processing_speed_fps: float
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
