# TransitPulse

> **Urban Mobility Intelligence & Crowd Operations Platform**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15+-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Stable--Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO-blue.svg)](https://stable-baselines3.readthedocs.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-orange.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-TreeExplainer-purple.svg)](https://shap.readthedocs.io/)
[![NetworkX](https://img.shields.io/badge/NetworkX-3.0+-blue.svg)](https://networkx.org/)
[![ReportLab](https://img.shields.io/badge/ReportLab-PDF%20Engine-red.svg)](https://www.reportlab.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9+-green.svg?logo=opencv&logoColor=white)](https://opencv.org/)
[![Tests Passing](https://img.shields.io/badge/Tests-142%2F142%20Passing%20(100%25)-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 1. Executive Summary

High-density urban mass transit systems (such as metro rail networks and bus rapid transit) face acute, sudden passenger bottlenecks during peak commute hours, interchange surges, and service headway disruptions. Conventional supervisory systems operate **reactively** — identifying overcrowding only after platforms and concourses are already gridlocked.

**TransitPulse** is an industrial-grade urban mobility and crowd operations platform engineered to transition mass transit management from reactive intervention to **proactive predictive intelligence**. By unifying multi-horizon machine learning (XGBoost, Random Forest), unsupervised anomaly detection (Isolation Forest), microscopic station digital twins, contingency scenario stress testing, TreeSHAP explainability, multi-objective commuter routing, and edge computer vision, TransitPulse empowers control-room operators to forecast platform occupancy **15 to 90 minutes in advance**, meter turnstiles, compress train headways, and dispatch marshals safely.

---

## 2. Platform Architecture

```
                                      [Edge CCTV Cameras / IoT Gates]
                                                     │
                                                     ▼
                                      [Computer Vision 2.0 Engine]
                                      (YOLOv8 + ByteTrack + Sampling)
                                                     │
                                                     ▼
[Raw Commuter Sensors] ──► [FastAPI Telemetry Pipeline] ──► [PostgreSQL / SQLite Database]
                                      │                              │
                    ┌─────────────────┴─────────────────┐            │
                    ▼                                   ▼            ▼
         [Feature Engineering]                [Isolation Forest] [Audit Logs]
         (Lag, Rolling, Sin/Cos)              (Unsupervised Radar)
                    │                                   │
                    ▼                                   │
         [Multi-Horizon Forecaster] ◄───────────────────┘
         (XGBoost + RF + Conformal PIs)
                    │
                    ├──────────────────────────┐
                    ▼                          ▼
          [TreeSHAP Explainer]       [Intelligent Decision Engine]
          (Local Attributions)       (Heuristic Optimization & Actions)
                    │                          │
                    └───────────┬──────────────┘
                                ▼
         [TransitPulse Operations Center (Streamlit + Canvas 2.0)]
           ├── Intelligent Train Scheduling (MaskablePPO Deep RL & 20-Seed Benchmarking)
           ├── Digital Twin 2.0 (3D WebGL & 2D Kinematics, NFPA 130 Egress)
           ├── Scenario Simulator 2.0 (Monte Carlo, Queue Modeling)
           ├── Operations Copilot (Grounded NLP Analytical Retrieval)
           ├── Smart Commuter Portal (Multi-Objective NetworkX Routing)
           └── Regulatory Reports (ReportLab ISO 9001 & PDF Audits)
```

---

## 3. Signature Features & Capabilities

### 1. Advanced Interactive 3D Digital Twin (Signature Feature)
- **Three.js & WebGL Architectural Simulation:** Full microscopic 3D simulation with procedural infrastructure (concourse, turnstiles, platform decks, yellow safety lines, escalators, elevators, PIDS boards, emergency exits).
- **6 Canonical Station Layouts:** Distinct layouts for `STN_001` (Central Interchange), `STN_002` (Tech Park), `STN_003` (City Market), `STN_004` (University Road), `STN_005` (Airport Terminal), and `STN_006` (Riverfront).
- **Multi-Car Animated Metro Trains:** Kinematic train arrivals, smooth deceleration, automated sliding doors, boarding and alighting passenger flows, and departure acceleration.
- **InstancedMesh 3D Passengers:** GPU-accelerated low-poly commuter agents running at 60 FPS with congestion-aware Fruin velocity decay and strict passenger conservation ($\Delta \equiv 0$).
- **Multi-Mode Camera System:** OrbitControls (orbit/pan/zoom), First-Person Navigation (WASD/arrows walk mode bounded within station walls), Isometric, Overhead, Platform-level trackside, and Concourse views.
- **Dynamic 3D Crowd Heatmaps:** Real-time spatial density floor overlay color-coded to Fruin Level-of-Service standards (LoS A–F) with interactive zone inspection.
- **Emergency Evacuation Drills:** Emergency strobe lighting, exit barrier drop, vector rerouting to open emergency stairs, and clearance timer ($T_{clear} < 360\text{s}$) proxying NFPA 130 guidelines.
- **Reinforcement Learning Ready:** Decoupled Gymnasium-compatible dispatch environment (`TransitSchedulingEnv`) with observation vector and discrete headway actions.
- **2D Kinematic Canvas Fallback:** Seamless toggle to 2D HTML5 Canvas engine for low-power or non-WebGL environments.

### 2. Intelligent Train Scheduling (MaskablePPO Deep Reinforcement Learning)
- **Trained Deep RL Agent:** Genuine Maskable Proximal Policy Optimization (PPO V2) agent trained on CPU (100,000 timesteps) using sb3-contrib and PyTorch.
- **Gymnasium-Compatible Dispatch Environment:** Standardized 10-dimensional continuous observation vector, 6 discrete dispatch actions, and strict physical passenger conservation (delta == 0).
- **Action Masking & Safety Signaling:** Integrated invalid action masking (action_masks()) enforcing minimum safety headway (20s), maximum SLA headway (120s), reserve fleet availability, and turnaround cooldowns (0.0% invalid action rejections).
- **True FIFO Cohort Wait Time Tracking:** Discrete queue tracking of commuter arrival cohorts for boarded and unserved passengers, replacing arbitrary caps.
- **Balanced Multi-Objective Reward Function:** Convex quadratic queue penalties, platform service imbalance penalties, and throughput reward preventing single-platform starvation.
- **Rigorous 20-Seed Empirical Benchmark:** Evaluated against Fixed Statutory, Rule-Based Heuristic, Uniform Random, and Baseline PPO V1 across 9 operational scenarios and 20 held-out evaluation seeds (201-220). PPO V2 achieves a 9.7% wait time reduction vs Fixed, +364.2 boarded passengers, and 0.0% invalid action rejections.
- **Dedicated Interactive Operations Dashboard:** Simulated Operational Snapshot, single-step and 30-minute / 120-step episodic simulation, V1 vs V2 training convergence curves, and synthetic simulation disclaimer.

### 3. TransitPulse Operations Copilot
- **Grounded Analytical Natural Language Engine:** Answers operational questions strictly grounded in database telemetry, ML models, and decision heuristics (zero hallucinations).
- **Zero Paid LLM Dependencies:** Fully deterministic tool retrieval engine with optional local Ollama integration.
- **Role-Based Safety (RBAC):** Restricts operational commands (approving advisories, dispatching staff) when queried by `viewer` role accounts (`RBAC_DENIED`).
- **Interactive Prompts:** Quick operational actions for Busiest Station, 30m Concourse Forecast, Anomaly Radar, and Scenario Impacts.

### 4. Explainable AI (TreeSHAP) Engine
- **Genuine Shapley Feature Attributions:** Exact TreeSHAP computation for multi-horizon XGBoost and Random Forest models.
- **Local Waterfall Attributions:** Quantifies exact positive and negative passenger impacts ($\pm\text{pax}$) for rolling averages, lag telemetry, weather, and calendar cycles.
- **Human-Readable Explanations:** Converts mathematical Shapley vectors into clear operations summaries.

### 5. Split-Conformal Prediction Intervals
- **Distribution-Free Calibration:** Replaces arbitrary Gaussian bands with empirical residual quantiles computed on temporal holdout validation.
- **Calibrated Uncertainty Bounds:** Dispatches distribution-free 80% and 95% split conformal prediction intervals calibrated on temporal validation residuals (finite-sample marginal coverage under exchangeability; empirical coverage reported under non-stationary shifts) across all 15m–90m forecast horizons.

### 6. Smart Passenger Portal & Intelligent Route Optimizer
- **Public-Facing Commuter Interface:** Commuters can plan journeys across the 3 rail lines (Blue Line, Red Line, Airport Express).
- **Multi-Objective NetworkX Routing:**
  - *Fastest Journey:* Shortest total travel time (Dijkstra).
  - *Least Crowded:* Exponential congestion penalties prioritizing uncrowded platforms.
  - *Balanced Commute:* Trade-off between travel time and crowd comfort.
- **Transfer Detection & Carbon Metrics:** Accounts for walking transfers at Central Interchange and calculates carbon savings ($142\text{g CO}_2\text{/km}$ saved vs driving).

### 7. Official PDF & CSV Report Generator
- **ReportLab PDF Generation:** Creates branded, publication-grade executive briefs for transit authorities:
  - *Daily Operational Network Summary (PDF)*
  - *Incident & Security Dispatch Audit (PDF)*
- **Data Quality & CSV Exports:** Instant CSV exports of sensor readings, historical crowd records, and incident registers.
- **Historical Data Import Pipeline:** Upload CSVs with automated schema validation, non-negative value checks, duplicate dropping, and preview table.

### 8. Predictive Crowd Safety Intelligence (Feature 10)
- **Multi-Horizon Spatial Hazard Forecasting:** Blends 5-minute kinematic continuity extrapolation with 15m, 30m, and 60m multi-step XGBoost forecasters and conformal prediction quantiles ($q_{0.95}$) to project platform queues and ingress surges before physical manifestation.
- **Zone-Level Spatial Micro-Density Modeling:** Configurable spatial layout across all 6 canonical stations (`STN_001` through `STN_006`) with representative zones (Platform 1, Platform 2, Main Concourse, Entry Gates, Exit Gates, Escalators/Stairs, Ticketing, Interchange Corridors) tracking usable area ($A_z$), nominal capacity ($C_z$), passenger density ($\text{pax/m}^2$), and Fruin Level-of-Service (LoS A through F).
- **Strict Passenger Conservation Invariant ($\Delta \equiv 0$):** Mathematical guarantee within the simulation model that all arriving, circulating, queued, and departed passengers strictly conserve mass ($N_{\text{total}} = N_{\text{concourse}} + \sum Q_{\text{platform}} + N_{\text{circulation}} + N_{\text{metered}}$) across all simulation steps with zero passenger leakage.
- **Interpretable Multi-Factor Risk Index (0–100):** Weighted multi-factor risk formulation ($w_{\text{dens}}=0.35, w_{\text{growth}}=0.20, w_{\text{cap}}=0.20, w_{\text{tt}}=0.15, w_{\text{unc}}=0.10$) mapped to 5 standardized risk categories (LOW, MODERATE, ELEVATED, HIGH, CRITICAL) alongside dynamic Time-to-Threshold ($T_{\text{TT}}$) countdowns.
- **Counterfactual Preventive Intervention Simulator:** Controlled 4-way comparative simulation across identical seeds and deterministic arrival traces comparing Baseline, Rule-Based Metering, Deep RL Scheduling (MaskablePPO V2), and Combined Coordinated Strategy. Evaluates peak density, maximum queue, wait times, passenger throughput, operational cost, and secondary bottleneck detection.
- **Early Warning & Alert Intelligence:** Early warning alert generation with unique alert IDs, lead time, confidence %, contributing risk factors, actionable operator recommendations, deduplication, cooldowns, and full audit lifecycle (Acknowledge, Resolve, Dismiss).
- **Interactive 2D Spatial Heatmap & 3D Twin Integration:** Real-time 2D Plotly floorplans with bounding box zone overlays and 3D Digital Twin Predictive Safety hazard overlays and pulsing bottleneck beacons.
- **Operations Copilot Grounded Queries:** Real-time grounded querying for critical station bottlenecks, time-to-threshold countdowns, Fruin LoS ratings, and intervention recommendations.

### 9. Real-World Transport Data Intelligence (Feature 11)
- **Multi-Agency Open Data Registry:** Registry of public transit data feeds and calibrated open-data models. Bengaluru Namma Metro GIS uses authentic WGS84 station positions and route alignments; bundled BMRCL GTFS schedules are a calibrated demonstration subset (2 sample trips validating daytime and midnight >24h departures); and Chicago Transit Authority (CTA) daily ridership is a calibrated synthetic reconstruction adhering to open data portal schemas (`5neh-572f`), not original measured turnstile recordings.
- **Replicable GTFS Ingestion Pipeline:** Standardized parsing for `agency.txt`, `stops.txt`, `routes.txt`, `trips.txt`, `stop_times.txt`, `calendar.txt`, `transfers.txt`, and `frequencies.txt` with Zip Slip defense, Zip Bomb size quotas (100MB), and extended midnight hours handling (`>24:00:00`).
- **Bengaluru Metro Geographic Network:** High-precision WGS84 geographic coordinates for all 66 stations across the Purple Line (Whitefield to Challaghatta) and Green Line (Madavara to Silk Institute), Kempegowda Majestic interchange, interactive OpenStreetMap visualization, and offline Cartesian schematic fallback. Concourse polygon footprints are procedural approximations derived from track geometry.
- **Real vs. Synthetic Mode Decoupling:** Strict decoupling ensuring real-world transit networks and historical turnstile records are never confused with 15-minute concourse simulation streams or synthetic models. Real stations use authentic agency prefixes (`BMRCL_`, `CTA_`) to prevent identifier collision with synthetic stations (`STN_001`–`STN_006`).
- **Historical Passenger Demand Analytics:** Day-of-week influx analysis, weekday-to-weekend ratios (1.93x commuter multiplier), monthly seasonality curves, and anomaly detection (e.g. blizzards, festival crowd surges).
- **Chronological Machine Learning Benchmark:** Reproducible chronological 70/15/15 train/val/test forecasting experiment on the reconstructed CTA turnstile ridership dataset. Random Forest (MAE 561.7 rides, R² 0.977) and XGBoost (MAE 537.2 rides, R² 0.977) benchmarked against Persistence (MAE 3,163.6) and Seasonal (MAE 637.4) baselines with 90% split-conformal prediction intervals (96.2% empirical coverage). Demonstrates daily station turnstile boardings (~14,500 rides/day, 3.7% error), while 15-minute concourse crowd density is modeled separately via the micro-simulation hazard engine.
- **SSRF Defense & Security Hardening:** Strict external URL verification with domain whitelisting, IP subnet checks (blocking private, loopback, and cloud metadata 169.254.169.254), and role-based access control (RBAC) on ingestion operations.
- **Operations Copilot Grounded Real-World Intelligence:** Real-time grounded answers for available datasets, station provenance, update freshness, routes serving stations, historical peak periods, and transparent disclosures of unavailable open data.

---

## 4. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & APIs** | Python 3.13, FastAPI, Pydantic v2, SQLAlchemy ORM, Uvicorn |
| **Machine Learning & XAI** | Stable-Baselines3, sb3-contrib, PyTorch, Gymnasium, XGBoost 2.0+, Scikit-Learn, SHAP (TreeExplainer), Joblib |
| **Graph & Simulation** | NetworkX, NumPy, SciPy, HTML5 Canvas, JavaScript |
| **Computer Vision** | OpenCV, Ultralytics YOLOv8, ByteTrack |
| **Reports & Export** | ReportLab 5.1+, Pandas, Polars |
| **Frontend & UI/UX** | Streamlit, Plotly, HTML5/CSS3 Custom Design System |
| **Testing & Quality** | Pytest (142 automated tests across 19 test suites, 100% pass rate) |

---

## 5. Quickstart & Installation

### Prerequisites
- Python 3.10, 3.11, or 3.13
- Git

### 1. Clone & Set Up Virtual Environment
```bash
git clone https://github.com/your-username/TransitPulse_Public_Transport_Crowd_Analytics.git
cd TransitPulse_Public_Transport_Crowd_Analytics

python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Initialize & Seed Database
```bash
python scripts/seed_db.py
```

### 4. Run Automated Test Suite (142 Tests)
On Windows PowerShell:
```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; python -m pytest tests/ -v
```

---

## 6. Running the Application

### Option A: Run Streamlit Operations Center (All 17 Modules)
The dashboard features automatic fallback to direct database and ML engine services:
```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; streamlit run app.py
```
*Open your browser at `http://localhost:8501`.*

### Option B: Run Full-Stack Mode (FastAPI Backend + Streamlit)
**Terminal 1 (FastAPI Backend):**
```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
*API Documentation available at `http://127.0.0.1:8000/docs`.*

**Terminal 2 (Streamlit Dashboard):**
```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; streamlit run app.py
```

---

## 7. Operational Roles (RBAC)

TransitPulse includes three preconfigured accounts for local demonstration and evaluation:

| Role | Username | Local Demo Password | Privileges |
| :---: | :---: | :---: | :--- |
| **Administrator** | `admin` | `Admin@123` | Full access: modify alert thresholds, approve advisories, commit CSV data. |
| **Operator** | `operator` | `Operator@123` | Control-room access: Digital twin, scenario simulator, evacuation drills. |
| **Viewer** | `viewer` | `Viewer@123` | Read-only access: telemetry inspection, commuter portal, executive briefs. |

> **Production Security Notice:** In cloud production deployments (`ENVIRONMENT=production`), initial account passwords must be configured securely via `ADMIN_PASSWORD`, `OPERATOR_PASSWORD`, and `VIEWER_PASSWORD` environment variables (minimum 12 characters). Default or placeholder passwords are strictly rejected at startup during database initialization (`python scripts/seed_db.py`).

---

## 8. Documentation Artifacts

- **[INTERVIEW_GUIDE.md](file:///c:/Users/Rohith/Downloads/TransitPulse_Public_Transport_Crowd_Analytics/INTERVIEW_GUIDE.md):** Deep-dive technical explanations covering ML theory, TreeSHAP derivations, Fruin Level of Service transit standards, and Little's Law queueing models.
- **[DEVELOPMENT_STATUS.md](file:///c:/Users/Rohith/Downloads/TransitPulse_Public_Transport_Crowd_Analytics/DEVELOPMENT_STATUS.md):** Detailed upgrade milestone tracking and complete 135-test breakdown.
- **[CONTRIBUTORS.md](file:///c:/Users/Rohith/Downloads/TransitPulse_Public_Transport_Crowd_Analytics/CONTRIBUTORS.md):** Engineering principles, pull request checklists, and Windows OpenBLAS concurrency rules.

---

## 9. License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 10. Third-Party Data & Asset Attribution

TransitPulse integrates geographic network data, transit schedules, and calibrated ridership benchmarks. The project's root MIT License applies to the TransitPulse application source code and simulation architecture; it does **not** override or alter the original licenses governing bundled third-party datasets:

- **OpenStreetMap Geospatial Data:**
  - Station coordinates, line alignments, and track geometry in `data/real_world/geo/bmrcl_network.geojson` and `data/real_world/gtfs/bmrcl_namma_metro.zip` (stops) are derived from OpenStreetMap (Relation 6837424).
  - **Attribution:** © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
  - **License:** Open Data Commons [Open Database License (ODbL v1.0)](https://opendatacommons.org/licenses/odbl/1-0/). Any derivative database produced from this data is subject to ODbL Share-Alike obligations. Station concourse polygon footprints are procedural approximations created by TransitPulse.
- **BMRCL Demonstration GTFS Timetable:**
  - Bundled under `data/real_world/gtfs/bmrcl_namma_metro.zip`. Combines authentic WGS84 station positions (ODbL) with a calibrated demonstration timetable subset (2 sample trips, 19 stop-times) designed for GTFS parser verification.
- **Chicago Transit Authority (CTA) Turnstile Benchmark:**
  - `data/real_world/ridership/cta_daily_station_entries.csv` is a calibrated synthetic reconstruction modeled after the City of Chicago Open Data Portal (schema `5neh-572f`) under the City of Chicago Open Data License / Public Domain terms.
- **Bengaluru Metro (BMRCL) Ridership Benchmark:**
  - `data/real_world/ridership/bmrcl_monthly_station_ridership.csv` is a calibrated synthetic reconstruction based on OpenCity.in and BMRCL published RTI disclosures under Open Government Data (OGD) India / Public Domain terms.
- **Computer Vision Benchmarks:**
  - `data/samples/demo_passenger_stream.mp4` and `data/samples/realistic_transit_sample.jpg` are procedurally generated synthetic benchmarks created by the TransitPulse Project (MIT License) for offline pipeline testing.
