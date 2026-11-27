# TransitPulse AI — Database Schema & Data Models

## 1. Relational Architecture

The relational database architecture is defined using SQLAlchemy ORM and supports production PostgreSQL (Neon Cloud / Render) as well as a local SQLite fallback (`transitpulse.db`).

```mermaid
erDiagram
    USERS {
        int id PK
        string email UK
        string username UK
        string hashed_password
        string role
        string full_name
        boolean is_active
        datetime created_at
    }

    STATIONS {
        string station_id PK
        string name UK
        int capacity
        int base_flow
        string zone
        int platform_count
        boolean is_active
    }

    PLATFORMS {
        int id PK
        string station_id FK
        int platform_number
        string name
        float length_meters
        float current_occupancy_pct
    }

    PASSENGER_READINGS {
        int id PK
        datetime timestamp
        string station_id FK
        int passenger_count
        int passenger_entries
        int passenger_exits
        float occupancy_percentage
        string weather_conditions
        float temperature
        float rainfall
        float service_delay
        string crowd_risk_level
        string data_source
    }

    HISTORICAL_FORECASTS {
        int id PK
        string station_id FK
        datetime created_at
        int horizon_minutes
        string model_name
        int predicted_count
        float predicted_occupancy_pct
        int lower_bound
        int upper_bound
        string crowd_risk_level
    }

    INCIDENTS {
        int id PK
        string incident_id UK
        string station_id FK
        string severity
        string title
        string description
        string status
        string recommended_action
        string assigned_operator
        datetime reported_at
        datetime resolved_at
    }

    CROWD_ALERTS {
        int id PK
        string alert_id UK
        string station_id FK
        string severity
        datetime timestamp
        string trigger_reason
        string recommended_action
        boolean is_acknowledged
        string acknowledged_by
        datetime acknowledged_at
    }

    STATIONS ||--o{ PLATFORMS : "contains"
    STATIONS ||--o{ PASSENGER_READINGS : "records"
    STATIONS ||--o{ HISTORICAL_FORECASTS : "forecasts"
    STATIONS ||--o{ INCIDENTS : "logs"
    STATIONS ||--o{ CROWD_ALERTS : "triggers"
```

## 2. Table Specifications

### `users`
- Stores administrative and operator identities.
- Columns: `id`, `email`, `username`, `hashed_password`, `role` (`admin`, `operator`, `viewer`), `full_name`, `is_active`, `created_at`.
- Seed accounts: `admin@transitpulse.io` (Admin), `operator@transitpulse.io` (Operator), `viewer@transitpulse.io` (Viewer).

### `stations` & `platforms`
- Represents physical network infrastructure, design capacities, operational zones, and platform configurations.
- Foreign key: `platforms.station_id -> stations.station_id`.

### `passenger_readings`
- 5-minute interval telemetry records containing passenger volume, entry/exit throughput, weather, service delays, and crowd risk levels.

### `incidents` & `crowd_alerts`
- Operational register capturing active safety events, trigger thresholds, severity (`HIGH`, `MEDIUM`, `INFO`), status (`OPEN`, `INVESTIGATING`, `RESOLVED`), and operator assignment.
