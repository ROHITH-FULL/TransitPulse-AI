# 🚉 TransitPulse AI

> **AI-Powered Public Transport Crowd Intelligence, Predictive Analytics & Early-Warning Platform**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-orange.svg)](https://xgboost.readthedocs.io/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9+-green.svg?logo=opencv&logoColor=white)](https://opencv.org/)
[![Tests Passing](https://img.shields.io/badge/Tests-15%2F15%20Passing-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 Executive Summary

Urban mass transit systems (such as metro rail networks and bus rapid transit) face acute, sudden passenger bottlenecks during peak commute hours, interchange surges, and service headway disruptions. Conventional transit operations centers operate **reactively** — discovering overcrowding only after platforms are gridlocked.

**TransitPulse AI** is a production-oriented AI/ML engineering platform designed to shift transit management from reactive intervention to **proactive predictive intelligence**. By fusing multi-horizon tabular machine learning (XGBoost, Random Forest), unsupervised anomaly detection (Isolation Forest), edge computer vision with virtual tripwire tracking (OpenCV, YOLO), and a secure FastAPI microservice backend, TransitPulse AI forecasts passenger density **15 to 90 minutes in advance**, enabling operators to meter turnstiles, adjust train headways, and dispatch marshals safely.

---

## 🌟 Key Features

### 1. 📈 Multi-Horizon Passenger Forecasting
- **Multi-Step Ahead Projections:** Predicts crowd volume for **15, 30, 45, 60, and 90 minutes** ahead.
- **Trained ML Models:** Gradient Boosted Trees (`XGBoostRegressor`) and `RandomForestRegressor` trained on 150K+ chronological observations.
- **Empirical Accuracy:** Achieves **R² = 0.956** and **MAE = 29.6 pax** on holdout test partitions, outperforming historical baseline averages by over **47%**.
- **Dynamic Uncertainty Bounds:** 95% confidence intervals and early-warning breach timestamps.

### 2. ⚠️ Unsupervised Anomaly Detection
- **Isolation Forest Scoring:** Detects sudden crowd surges, unusual station density, and telemetry dropout faults.
- **Causal Diagnostics:** Automated rule-based explanations (e.g., train headway delay accumulations vs rapid evacuation flows).

### 3. 👁️ Edge Computer Vision & Virtual Tripwire Tracking
- **Object Detection Backends:** Ultralytics YOLOv8 (person class) with CPU/offline fallback to OpenCV HOG People Detector.
- **Bi-Directional Counting:** Virtual tripwire lines calculating real-time inbound (IN) and outbound (OUT) passenger velocity.
- **Centroid & IoU Tracking:** Tracks individual passenger trajectories without storing biometric or facial identity data.

### 4. 🎛️ Dark Operations Command Center
- **10 Modular Control Pages:**
  1. `Home & Project Overview` — System mission, architecture flow, and live health status.
  2. `Network Command Center` — Real-time concourse passenger telemetry, load heat, and alert register.
  3. `Station & Platform Explorer` — Granular platform load distributions and operator playbooks.
  4. `AI Forecast Lab` — Multi-horizon projections, confidence bands, and baseline comparisons.
  5. `AI Passenger Detection (CV)` — CCTV video upload, webcam feed, and virtual tripwires.
  6. `Historical Analytics & EDA` — 90-day retrospective trends, weather correlations, and CSV export.
  7. `Anomaly Detection` — Isolation Forest decision boundary score distributions.
  8. `Incident Management` — Operational triage workflow (`OPEN` -> `INVESTIGATING` -> `RESOLVED`).
  9. `ML Model Registry` — Test-set benchmark performance and feature importance rankings.
  10. `Administration & Governance` — Configurable crowd thresholds, station capacity, and RBAC users.

### 5. 🔒 Enterprise Security & FastAPI Microservice
- **RESTful Endpoints:** Fully typed Pydantic request/response schemas with interactive Swagger docs.
- **Authentication & RBAC:** OAuth2 Bearer tokens with JWT encryption and salted bcrypt password hashing.
- **Multi-Database Support:** PostgreSQL (Neon Cloud / Render) with automatic SQLite fallback (`transitpulse.db`).

---

## 🏗️ System Architecture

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

---

## 📊 Model Evaluation & Benchmarks

Evaluation performed chronologically on the untouched 15% holdout test partition (23,316 observations):

| Model / Algorithm | MAE (Pax) | RMSE (Pax) | R² Score | MAPE (%) | Inference Latency |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Persistence Baseline** | 56.94 pax | 101.22 pax | 0.8748 | 19.12% | < 0.1 ms |
| **Historical Average Baseline** | 54.11 pax | 100.58 pax | 0.8764 | 21.13% | < 0.1 ms |
| **Random Forest Regressor** | 29.16 pax | 59.82 pax | 0.9563 | 10.21% | 14.2 ms |
| **XGBoost Regressor (Champion)** | **29.68 pax** | **60.23 pax** | **0.9557** | **10.59%** | **1.8 ms** |

### Multi-Horizon Progression (XGBoost)
- **T + 15 min:** MAE = 28.5 pax | R² = 0.9577
- **T + 30 min:** MAE = 30.0 pax | R² = 0.9552
- **T + 45 min:** MAE = 31.1 pax | R² = 0.9533
- **T + 60 min:** MAE = 32.5 pax | R² = 0.9514
- **T + 90 min:** MAE = 35.9 pax | R² = 0.9444

---

## 📂 Project Structure

```text
TransitPulse-AI/
├── app.py                          # Streamlit Operations Center entrypoint
├── requirements.txt                # Lightweight production dependencies
├── requirements-vision.txt         # Computer vision add-ons (OpenCV, YOLO)
├── Dockerfile                      # Production Docker container
├── docker-compose.yml              # Multi-container orchestration (DB, API, UI)
├── render.yaml                     # Render cloud deployment blueprint
├── run_windows.bat                 # One-click Windows starter launcher
├── .env.example                    # Environment variable template
├── backend/                        # FastAPI REST service
│   ├── main.py                     # App lifespan, routes, CORS
│   ├── config.py                   # Pydantic settings & database URLs
│   ├── database.py                 # SQLAlchemy engine & session lifecycle
│   ├── models/models.py            # Relational database models
│   ├── schemas/schemas.py          # Pydantic request/response schemas
│   ├── security/security.py        # Bcrypt hashing & JWT bearer token auth
│   └── routes/                     # Modular API endpoints (stations, forecast, etc.)
├── frontend/                       # Streamlit UI architecture
│   ├── styles/theme.py             # Operations theme CSS & Plotly layouts
│   ├── services/api_client.py      # Resilient API client with direct fallback
│   └── pages/                      # 10 modular control-room page modules
├── ml/                             # Machine Learning & time-series pipeline
│   ├── data_generator.py           # 90-day multi-station synthetic generator
│   ├── preprocessing.py            # Missing-value imputation & audit report
│   ├── feature_engineering.py      # Lags, rolling metrics & cyclical encodings
│   ├── train_model.py              # XGBoost & Random Forest multi-horizon training
│   ├── evaluate_model.py           # Evaluation benchmarks & feature importance
│   ├── predict.py                  # Real-time inference engine
│   └── anomaly_detection.py        # Unsupervised Isolation Forest model
├── computer_vision/                # Edge video analytics
│   ├── detector.py                 # YOLOv8 & OpenCV HOG person detection
│   ├── tracker.py                  # Centroid & IoU trajectory association
│   ├── crowd_counter.py            # Virtual tripwires & concourse density
│   └── video_processor.py          # Video stream annotator & synthetic demo
├── artifacts/                      # Serialized joblib weights & evaluation JSONs
├── data/                           # Data directory (samples, raw, processed)
├── docs/                           # Architecture, DB schema, data dictionary, viva prep
└── tests/                          # 15 automated pytest test suites
```

---

## 🚀 Quick Start Instructions

### Prerequisites
- Python 3.10, 3.11, or 3.13
- Git

### 1. Clone & Set Up Virtual Environment
```bash
git clone https://github.com/your-username/TransitPulse-AI.git
cd TransitPulse-AI

python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Initialize Database Schema & Seed Data
```bash
python -m scripts.seed_db
```
*Creates initial administrative accounts, stations, and sample incidents.*

### 4. Run the Operations Center
```bash
streamlit run app.py
```
*Your browser will automatically open at `http://localhost:8501`.*

---

## ⚡ Windows One-Click Execution
Simply double-click `run_windows.bat` or run:
```powershell
.\run_windows.bat
```
The menu allows you to launch:
- `Option 1`: Full-Stack Mode (FastAPI Backend on `:8000` + Streamlit on `:8501`)
- `Option 2`: Operations Dashboard with Direct Engine on `:8501`
- `Option 3`: Automated Pytest Test Suite

---

## 🧪 Automated Testing

TransitPulse AI includes automated tests covering data generation, causality preservation, model inference, anomaly detection, database transactions, JWT security, and edge tracking.

To execute the test suite:
```bash
pytest tests/ -v
```
**Test Results:** `15 passed in 14.2s` (100% pass rate).

---

## ☁️ Cloud Deployment

### Render Deployment (`render.yaml`)
1. Create a free PostgreSQL instance on [Neon](https://neon.tech) or Render.
2. Connect your GitHub repository to [Render](https://render.com).
3. Select **Blueprint** and point to `render.yaml`.
4. Deploy the FastAPI service and Streamlit frontend in one click.

### Docker Compose
```bash
docker-compose up --build
```
*Spins up PostgreSQL on port `5432`, FastAPI on port `8000`, and Streamlit on port `8501`.*

---

## 👥 Seed User Credentials (RBAC)

| Role | Username | Email | Default Password | Privileges |
| :--- | :--- | :--- | :--- | :--- |
| **Administrator** | `admin` | `admin@transitpulse.io` | `Admin@123` | Capacity config, threshold tuning, RBAC |
| **Operator** | `operator` | `operator@transitpulse.io` | `Operator@123` | Incident triage, acknowledge alerts |
| **Viewer** | `viewer` | `viewer@transitpulse.io` | `Viewer@123` | Read-only analytics and monitoring |

---

## 📄 License
This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
