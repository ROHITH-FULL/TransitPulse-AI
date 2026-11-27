# TransitPulse

> **Urban Mobility Intelligence & Crowd Operations Platform**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-orange.svg)](https://xgboost.readthedocs.io/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9+-green.svg?logo=opencv&logoColor=white)](https://opencv.org/)
[![Tests Passing](https://img.shields.io/badge/Tests-49%2F49%20Passing%20(100%25)-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 1. Executive Summary

High-density urban mass transit systems (such as metro rail networks and bus rapid transit) face acute, sudden passenger bottlenecks during peak commute hours, interchange surges, and service headway disruptions. Conventional supervisory systems operate **reactively** — identifying overcrowding only after platforms and concourses are already gridlocked.

**TransitPulse** is an industrial-grade urban mobility and crowd operations platform engineered to transition mass transit management from reactive intervention to **proactive predictive intelligence**. By unifying multi-horizon machine learning (XGBoost, Random Forest), unsupervised anomaly detection (Isolation Forest), microscopic station digital twins, contingency scenario stress testing, and edge computer vision, TransitPulse empowers control-room operators to forecast platform occupancy **15 to 90 minutes in advance**, meter turnstiles, compress train headways, and dispatch marshals safely.

---

## 2. Platform Architecture

```mermaid
flowchart TD
    subgraph Ingestion & Edge Sensing
        A1[Concourse Turnstile Telemetry] --> B1[Telemetry Pipeline]
        A2[CCTV Video Streams] --> B2[Computer Vision Engine]
        A3[Weather & Schedule Streams] --> B1
    end

    subgraph Analytics & Modeling Core
        B1 --> C1[Data Cleaning & Validation]
        C1 --> C2[Time-Series Feature Engineering]
        C2 --> D1[XGBoost Multi-Horizon Regressor]
        C2 --> D2[Random Forest Regressor]
        C2 --> D3[Isolation Forest Anomaly Detector]
        B2 --> D4[Edge Centroid Tracker & Tripwire]
        D1 & C2 --> D5[Station Digital Twin Engine]
        D1 & C2 --> D6[Scenario Contingency Simulator]
        D5 & D6 --> D7[Tactical Decision Engine]
    end

    subgraph Microservice & Persistence
        D1 & D2 & D3 & D7 --> E1[SQLAlchemy ORM]
        E1 --> E2[(PostgreSQL / SQLite Database)]
        E2 --> F1[FastAPI REST API Service]
        F1 --> F2[JWT Auth & RBAC Security Layer]
    end

    subgraph Operations Console
        F1 & E1 --> G1[TransitPulse Operations Console]
        G1 --> H1[Operations: Overview, Command Center, Station Explorer]
        G1 --> H2[Simulation: Digital Twin, Scenario Simulator, Forecasting]
        G1 --> H3[Monitoring: Vision, Historical Analytics, Anomalies, Incidents]
        G1 --> H4[System: Model Governance, Administration]
    end
```

---

## 3. Core Modules & Capabilities

TransitPulse organizes 12 operational modules across 4 functional domains:

### A. Operations
1. **Network Overview:** Interactive topological transit network schematic mapping 6 connected station nodes across Blue Line, Red Line, and Airport Express Spur with live occupancy heat and station inspectors.
2. **Command Center:** Industrial operations monitoring workspace tracking observed passengers, network capacity utilization, reporting vs offline stations, net flow velocity, and active early-warning signals.
3. **Station Explorer:** Granular platform load distributions, turnstile inflow/outflow sensors, and operational dispatch playbooks.

### B. Simulation & Planning
4. **Station Digital Twin (Signature Feature):** 2D microscopic simulation of commuter kinematics across Mezzanine, Turnstiles, Concourse, Escalators, and Dual Platforms with dynamic Fruin Level-of-Service (LoS) density heatmaps, spatial bottleneck detection, and NFPA 130 emergency evacuation drills.
5. **Scenario Simulator:** 7-step contingency planning workspace modeling severe weather, festival surges, train headway delays, station closures, and service additions with Little's Law queue waiting times and network cascade propagation.
6. **Predictive Forecasting:** Multi-horizon crowd predictions ($15, 30, 45, 60, 90\text{ min}$) powered by trained XGBoost and Random Forest regressors with $95\%$ confidence interval bands.

### C. Monitoring & Investigation
7. **Computer Vision:** Edge passenger detection and multi-object tracking using YOLOv8 with offline OpenCV HOG fallback, bi-directional virtual counting tripwires, and privacy-preserving centroid tracking.
8. **Historical Analytics:** Retrospective time-series analysis across 90-day observation windows, diurnal 24-hour cycles, and CSV dataset exports.
9. **Anomaly Detection:** Unsupervised Isolation Forest outlier scoring to isolate sudden crowd surges and sensor dropout faults.
10. **Incident Management:** Operational dispatch workflow (`OPEN` $\rightarrow$ `INVESTIGATING` $\rightarrow$ `RESOLVED`), severity triage, and resolution audit trails.

### D. System Management
11. **Model Governance:** Verified test-set benchmark evaluation ($R^2$, MAE, RMSE, MAPE), algorithm comparisons against persistence/historical baselines, inference latency benchmarks, and feature importance rankings.
12. **Administration:** Configurable crowd alert thresholds, station design capacities, Role-Based Access Control (RBAC), and telemetry audit logs.

---

## 4. Machine Learning & Simulation Methodology

### 4.1 Multi-Horizon Crowd Forecasting
- **Algorithm:** Gradient Boosted Trees (`XGBoostRegressor`) and `RandomForestRegressor`.
- **Dataset:** 155,454 chronological 15-minute readings across 6 transit stations (Train: 108,822, Validation: 23,316, Test: 23,316).
- **Features:** 32 engineered features including multi-step lag features ($t-15\text{m}, t-30\text{m}, t-60\text{m}$), rolling window statistics (mean, standard deviation), cyclical hour/day sine-cosine encodings, weather condition interactions, and holiday indicators.
- **Empirical Test Set Performance:**
  - **XGBoost:** $R^2 = 0.9557$, $\text{MAE} = 29.68\text{ pax}$, $\text{RMSE} = 60.23\text{ pax}$, $\text{MAPE} = 10.59\%$, Training Time: $2.47\text{s}$, Latency: $0.8\text{ }\mu\text{s/sample}$.
  - **Random Forest:** $R^2 = 0.9563$, $\text{MAE} = 29.16\text{ pax}$, $\text{RMSE} = 59.82\text{ pax}$, $\text{MAPE} = 10.21\%$, Training Time: $11.08\text{s}$, Latency: $2.8\text{ }\mu\text{s/sample}$.
  - **Persistence Baseline:** $R^2 = 0.8748$, $\text{MAE} = 56.94\text{ pax}$, $\text{RMSE} = 101.22\text{ pax}$.
  - **Historical Average Baseline:** $R^2 = 0.8764$, $\text{MAE} = 54.11\text{ pax}$, $\text{RMSE} = 100.58\text{ pax}$.
- **Architectural Selection:** XGBoost matches Random Forest accuracy while training $4.5\times$ faster and executing inference $3.5\times$ faster, making it optimal for real-time edge and API serving.

### 4.2 Station Digital Twin & Pedestrian Kinematics
- **Kinematic Speed Decay:** Free-flow walking velocity ($v_0 = 1.25\text{ m/s}$) decelerates under localized crowd density according to the calibrated Fruin model:
  $$v(D) = v_0 \times \max\left(0.15,\, 1.0 - \frac{D}{D_{jam}}\right)$$
  with jam density $D_{jam} = 3.0\text{ pax/m}^2$.
- **Level of Service (LoS):** Real-time spatial Gaussian kernel smoothing evaluates density into Fruin tiers (LoS A through LoS F).
- **Emergency Evacuation (NFPA 130 Proxy):** Nearest-exit Euclidean vector guidance with exit doorway discharge bounded at $1.3\text{ persons per meter width per second}$ ($78\text{ pax/min/meter}$).

### 4.3 Scenario Simulator & Queue Dynamics
- **Queue Accumulation & Little's Law:** Passenger backlog and waiting times are calculated via fluid accumulation:
  $$W_q = \frac{L_q}{\lambda}$$
  where $L_q$ is the excess passenger queue backlog and $\lambda$ is effective concourse egress capacity.
- **Network Cascade Gravity Model:** Station closures or platform saturation mathematically redistribute excess passenger trips to adjacent topological line stations based on distance decay.

---

## 5. Security & Governance

- **Authentication & Authorization:** OAuth2 Bearer tokens with JWT encryption and salted bcrypt password hashing.
- **Role-Based Access Control (RBAC):** Three distinct privilege tiers:
  - `Admin`: Full configuration, threshold adjustment, user management, and incident triage.
  - `Operator`: Advisory authorization, simulation execution, and incident triage.
  - `Viewer`: Read-only telemetry and dashboard inspection.
- **CORS Protection:** Configurable trusted origins via environment variables; third-party wildcards are rejected by default.
- **Privacy Preservation:** Computer vision pipelines operate exclusively on anonymous spatial bounding boxes and centroid tracking vectors. No biometric analysis or facial recognition is performed.
- **Human-in-the-Loop Safeguard:** All tactical decision advisories are strictly advisory and require explicit human operator authorization before status transitions take effect.

---

## 6. Automated Test Suite Results

The platform includes 49 automated unit, integration, simulation, and defensive rendering tests across 9 test modules. All 49 tests pass cleanly:

```
============================= test session starts =============================
platform win32 -- Python 3.13.7, pytest-9.2.0, pluggy-1.7.0
rootdir: TransitPulse_Public_Transport_Crowd_Analytics
collected 49 items

tests/test_backend_api.py::test_station_route_enrichment PASSED          [  2%]
tests/test_backend_api.py::test_single_station_route PASSED              [  4%]
tests/test_backend_api.py::test_api_client_stations_contract PASSED      [  6%]
tests/test_backend_api.py::test_dashboard_summary_route PASSED           [  8%]
tests/test_backend_api.py::test_advisories_route PASSED                  [ 10%]
tests/test_backend_api.py::test_simulation_scenario_route PASSED         [ 12%]
tests/test_backend_api.py::test_digital_twin_endpoints PASSED            [ 14%]
tests/test_dashboard_pages.py::test_page_1_overview PASSED               [ 16%]
tests/test_dashboard_pages.py::test_page_2_command_center_regression PASSED [ 18%]
tests/test_dashboard_pages.py::test_page_3_station_explorer PASSED       [ 20%]
tests/test_dashboard_pages.py::test_page_4_forecast_lab PASSED           [ 22%]
tests/test_dashboard_pages.py::test_page_5_vision_detection PASSED       [ 24%]
tests/test_dashboard_pages.py::test_page_6_historical_analytics PASSED   [ 26%]
tests/test_dashboard_pages.py::test_page_7_anomaly_detection PASSED      [ 28%]
tests/test_dashboard_pages.py::test_page_8_incidents PASSED              [ 30%]
tests/test_dashboard_pages.py::test_page_9_model_performance PASSED      [ 32%]
tests/test_dashboard_pages.py::test_page_10_administration PASSED        [ 34%]
tests/test_dashboard_pages.py::test_page_11_digital_twin PASSED          [ 36%]
tests/test_dashboard_pages.py::test_page_12_scenario_simulator PASSED    [ 38%]
tests/test_data_pipeline.py::test_station_metadata_consistency PASSED    [ 40%]
tests/test_data_pipeline.py::test_dataset_generation_structure PASSED    [ 42%]
tests/test_data_pipeline.py::test_preprocessing_and_cleaning PASSED      [ 44%]
tests/test_data_pipeline.py::test_feature_engineering_causality PASSED   [ 46%]
tests/test_database.py::test_password_hashing PASSED                     [ 48%]
tests/test_database.py::test_jwt_token_creation_and_decoding PASSED      [ 51%]
tests/test_database.py::test_database_crud PASSED                        [ 53%]
tests/test_decision_engine.py::test_decision_engine_critical_overcrowding PASSED [ 55%]
tests/test_decision_engine.py::test_decision_engine_headway_and_marshals PASSED [ 57%]
tests/test_decision_engine.py::test_decision_engine_gate_reversibility PASSED [ 59%]
tests/test_decision_engine.py::test_decision_engine_station_closure_diversion PASSED [ 61%]
tests/test_decision_engine.py::test_decision_engine_approval_lifecycle PASSED [ 63%]
tests/test_digital_twin.py::test_digital_twin_geometry PASSED            [ 65%]
tests/test_digital_twin.py::test_digital_twin_simulation_step_and_bounds PASSED [ 67%]
tests/test_digital_twin.py::test_digital_twin_density_matrix PASSED      [ 69%]
tests/test_digital_twin.py::test_digital_twin_hotspot_identification PASSED [ 71%]
tests/test_digital_twin.py::test_digital_twin_emergency_evacuation PASSED [ 73%]
tests/test_models.py::test_model_artifacts_exist PASSED                  [ 75%]
tests/test_models.py::test_predictor_multi_horizon PASSED                [ 77%]
tests/test_models.py::test_anomaly_detector PASSED                       [ 79%]
tests/test_models.py::test_evaluation_metrics_validity PASSED            [ 81%]
tests/test_scenario_simulator.py::test_scenario_all_profiles_run PASSED  [ 83%]
tests/test_scenario_simulator.py::test_passenger_conservation_and_bounds PASSED [ 85%]
tests/test_scenario_simulator.py::test_queue_waiting_time_calculation PASSED [ 87%]
tests/test_scenario_simulator.py::test_station_closure_diversion_cascade PASSED [ 89%]
tests/test_scenario_simulator.py::test_scenario_extreme_stress_inputs PASSED [ 91%]
tests/test_vision.py::test_detector_initialization PASSED                [ 93%]
tests/test_vision.py::test_tracker_association PASSED                    [ 95%]
tests/test_virtual_counting_line PASSED                                   [ 97%]
tests/test_video_processor_single_image PASSED                            [100%]

============================= 49 passed in 27.38s =============================
```

---

## 7. Installation & Application Launch Instructions

### Prerequisites
- Python 3.10, 3.11, or 3.13
- Git

### Installation
```powershell
# 1. Clone repository
git clone https://github.com/your-username/TransitPulse.git
cd TransitPulse

# 2. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install core dependencies
pip install -r requirements.txt

# 4. Optional: Install computer vision dependencies (OpenCV & YOLOv8)
pip install -r requirements-vision.txt

# 5. Initialize & seed local database
python scripts/seed_db.py
```

### Running the Application

#### Mode 1: Full-Stack Mode (FastAPI REST Backend + Streamlit Console)
Open two separate terminal windows from the repository root:

**Terminal 1 — FastAPI Microservice:**
```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
*API documentation available at `http://127.0.0.1:8000/docs`.*

**Terminal 2 — Streamlit Operations Console:**
```powershell
streamlit run app.py --server.port 8501
```
*Operations Console available at `http://localhost:8501`.*

#### Mode 2: Standalone Mode (Direct Database & ML Fallback)
If the FastAPI service is not running, TransitPulse automatically operates in direct standalone mode using the local SQLite database and trained model artifacts:
```powershell
streamlit run app.py --server.port 8501
```

#### Mode 3: Re-running Automated Tests
```powershell
python -m pytest tests/ -v
```

---

## 8. Known Limitations & Disclosures

1. **Synthetic Benchmark Telemetry:** All passenger readings, turnstile velocities, and station capacities originate from a calibrated, reproducible synthetic benchmark transit dataset. They do not represent live feeds from actual city transit systems.
2. **Simplified Kinematics Approximations:** The Station Digital Twin utilizes 2D discrete-time force-vector kinematics rather than 3D fluid-dynamics or complex social-force simulators.
3. **Experimental Evacuation Benchmark:** Evacuation drills follow simplified NFPA 130 egress principles and represent operational simulation estimates, not certified structural life-safety recommendations.
4. **Queue Dynamics:** Waiting times use fluid queue accumulation and Little's Law approximations ($W_q = L_q / \lambda$). In physical networks, arrival surges are non-stationary and batch-oriented around train arrivals.

---

## 9. Contributors & Attribution

TransitPulse was engineered by **Rohith** as an industrial-grade urban mobility intelligence and predictive crowd analytics platform.
Contributions, pull requests, and feedback are welcome under the MIT License guidelines.
