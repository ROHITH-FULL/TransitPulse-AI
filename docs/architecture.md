# TransitPulse AI — System Architecture & Engineering Design

## 1. System Overview

**TransitPulse AI** is an industrial-grade crowd intelligence and predictive analytics platform for urban mass transit networks (metro rail and bus rapid transit). The system addresses platform congestion by projecting passenger density up to 90 minutes in advance, detecting real-time crowd anomalies, and providing actionable dispatch recommendations.

```mermaid
flowchart TD
    subgraph Data Layer
        A1[IoT Concourse Sensors] --> B1[Raw Sensor Ingestion]
        A2[CCTV Video Streams] --> B2[Computer Vision Engine]
        A3[Weather & Schedule APIs] --> B1
    end

    subgraph Processing & Machine Learning
        B1 --> C1[Data Cleaning & Quality Pipeline]
        C1 --> C2[Time-Series Feature Engineering]
        C2 --> D1[XGBoost Multi-Horizon Forecaster]
        C2 --> D2[Random Forest Regressor]
        C2 --> D3[Isolation Forest Anomaly Detector]
        B2 --> D4[YOLO / OpenCV Tracking & Line Counter]
    end

    subgraph Persistence & API Layer
        D1 & D2 & D3 --> E1[SQLAlchemy ORM]
        E1 --> E2[(PostgreSQL / SQLite Database)]
        E2 --> F1[FastAPI REST Microservice]
        F1 --> F2[JWT Auth & RBAC Middleware]
    end

    subgraph Presentation & Control Room
        F1 & E1 --> G1[Streamlit Operations Center]
        G1 --> H1[Network Command Center]
        G1 --> H2[Station & Platform Explorer]
        G1 --> H3[AI Forecast Lab]
        G1 --> H4[Computer Vision Console]
        G1 --> H5[Incident & Alert Manager]
    end
```

## 2. Component Specifications

### 2.1 Machine Learning Forecasting Engine
- **Champion Algorithm:** Gradient Boosted Decision Trees (`XGBoostRegressor`)
- **Evaluation Benchmark:** Scikit-learn `RandomForestRegressor`, Historical Average, and Persistence Baseline.
- **Prediction Horizons:** 15m, 30m, 45m, 60m, 90m multi-step forecasting.
- **Engineered Features:** 26 temporal, cyclical, momentum, and lag features (`lag_5m` to `lag_60m`, `rolling_mean_15m` to `rolling_mean_60m`, sine/cosine day and hour encodings).
- **Causality:** Chronological train/validation/test splits with zero lookahead bias.

### 2.2 Unsupervised Anomaly Detection
- **Algorithm:** Scikit-learn `IsolationForest`
- **Features Analyzed:** Passenger count, occupancy %, entries, exits, net passenger flow rate, service delay, and train headway frequency.
- **Classification:** Anomaly score threshold (< -0.05) flags surges, flow inversions, and sensor telemetry dropouts with automated rule-based causal explanations.

### 2.3 Edge Computer Vision & Tracking
- **Detection Backends:** Ultralytics YOLOv8 (person class) with CPU/offline fallback to OpenCV HOG People Detector (`cv2.HOGDescriptor`).
- **Tracking:** Euclidean Centroid + IoU multi-object tracking assigning persistent IDs across frames.
- **Virtual Tripwires:** Configurable horizontal/vertical counting lines detecting directional vectors (entry vs exit).
- **Safety:** No facial recognition or biometric storage; processes frames ephemerally.

### 2.4 FastAPI Microservice & Database
- **Dialect:** PostgreSQL (Neon Cloud / Render) with SQLite local fallback.
- **Security:** Bcrypt salted password hashing, JWT bearer token expiration, and Role-Based Access Control (Admin, Operator, Viewer).
- **Endpoints:** RESTful architecture supporting telemetry ingest, forecasts, incident state transitions, model registry, and CSV exports.
