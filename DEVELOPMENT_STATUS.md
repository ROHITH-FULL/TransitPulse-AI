# TransitPulse — Development & Upgrade Status Tracker

**Project:** TransitPulse — Urban Mobility Intelligence  
**Current Milestone:** Phase 5 — Feature 9: Reinforcement Learning Intelligent Train Scheduling & MaskablePPO V2 Optimization (Completed)  
**Status Date:** 2026-11-28  
**Test Baseline:** 113/113 Tests Passing (100% Pass Rate across 16 test suites in ~50s)  

---

## 1. Upgrade Phase Progress & Completed Milestones

| Component | Target Description | Status |
| :--- | :--- | :---: |
| **Project Baseline & Checkpoint** | Full inspection, dependency verification (`gymnasium`, `stable-baselines3`, `sb3-contrib`, `torch`, `shap`, `networkx`), local git checkpoints | ✅ Completed |
| **Feature 9: RL Intelligent Train Scheduling (PPO V2)** | Genuine MaskablePPO deep reinforcement learning agent trained on CPU (100,000 steps) with `sb3-contrib`, Gymnasium-compatible `TransitSchedulingEnv`, action masking (`action_masks()`), true FIFO cohort queue wait time tracking without arbitrary caps, convex quadratic queue penalties ($Q_1^2 + Q_2^2$), platform imbalance penalties ($-0.15 \cdot \|Q_1 - Q_2\| / (Q_1 + Q_2)$), and $+0.30$ throughput reward. 20-seed empirical benchmarking across 9 scenarios, PPO V1 model archival in `artifacts/models/ppo_scheduling/v1/`, interactive Streamlit scheduling center with "Simulated Operational Snapshot", V1 vs V2 training curves, and grounded Copilot decision answering | ✅ Completed |
| **Feature 8: Advanced 3D Digital Twin** | Three.js & WebGL 3D architectural simulation, procedural infrastructure, 6 canonical station layouts (`STN_001` to `STN_006`), 60 FPS InstancedMesh humanoid commuters with walking gait animations, balanced lighting, rolling stock with bogies/headlights/pantographs, grounded foundation plinths and tunnel portals, Fruin LoS heatmaps, First-Person WASD navigation, and emergency egress drills | ✅ Completed |
| **Digital Twin 2D (Fallback Engine)** | 6 distinct station floor plans (`STN_001` to `STN_006`), 60 FPS HTML5 Canvas automatic animation, train arrivals/dwell/departure, boarding/alighting particles, queue dynamics, strict passenger conservation ($\Delta = 0$), Fruin LoS A–F density calibration, NFPA 130 evacuation drill proxy | ✅ Completed |
| **Operations Copilot 2.0** | Grounded analytics assistant, multi-intent composite query routing, comparative network-wide forecasts, contextual follow-up memory, stale telemetry detection (>30m), TreeSHAP explainability, RL scheduling decision explanations, RBAC safety guardrails | ✅ Completed |
| **Explainable AI (TreeSHAP)** | Genuine TreeSHAP explanations for XGBoost multi-horizon models and Random Forest regressors, local feature attributions, waterfall breakdowns, Copilot and Forecast Lab integration | ✅ Completed |
| **Forecasting & Conformal Uncertainty** | Calibrated empirical prediction intervals via split-conformal residual quantiles (80% and 95%), multi-horizon error breakdown (15m–90m) | ✅ Completed |
| **Dual-Mode Computer Vision** | Synthetic simulation ground-truth tracker (contour/centroid extraction) vs genuine YOLOv8/HOG neural inference; explicit active engine badges; realistic transit sample bundled | ✅ Completed |
| **Anomaly Detection Workspace** | Standardized threshold cutoff at `-0.150` across KPI cards, Plotly charts (`add_hline`), and outlier register; non-overlapping chart margins; 2.0% contamination methodology card | ✅ Completed |
| **Scenario Simulator 2.0** | Combined disruption profiles (primary + compounding), Monte Carlo uncertainty bounds, Little's Law queue waiting times, network cascade matrix | ✅ Completed |
| **Intelligent Decision Engine** | Heuristic ranking / constrained intervention optimizer, objective function, resource tradeoffs, HitL advisory approval lifecycle with RBAC | ✅ Completed |
| **Smart Passenger Portal** | Separate public commuter interface (`passenger_portal.py`), origin-destination trip planner, crowd comfort scoring, carbon savings (142g CO₂/km), accessibility notes | ✅ Completed |
| **Intelligent Route Optimization** | NetworkX multi-objective graph routing (Fastest, Least Crowded, Balanced), transfer penalties, corridor explanations | ✅ Completed |
| **Operational Reports & Exports** | Branded ReportLab PDF generator (`network_summary.pdf`, `incident_audit.pdf`) and CSV exports with audit timestamps, separate telemetry snapshot timestamps, and NFPA 130 proxy benchmark | ✅ Completed |
| **Security & RBAC Hardening** | Role-based access control (`admin`, `operator`, `viewer`) on advisory actions, scheduling dispatches, and incident mutations; synchronous streaming file upload validation | ✅ Completed |
| **Comprehensive Testing** | Expanded test suite to 108 automated tests across 16 test suites (100% pass rate in ~59s) | ✅ Completed |

---

## 2. Test Suite Breakdown (113 Passing Tests)

1. `tests/test_scheduling_rl.py` (17 tests) — Gymnasium environment interface, deterministic seeds, operational headway bounds (20s–120s), reserve train availability & turnaround cooldown, strict passenger conservation ($\Delta \equiv 0$), multi-objective reward breakdown (wait, quadratic queue, platform imbalance, LoS density, throughput, dispatch cost, stability), 11 scenario profiles, baseline policies (Fixed, Rule-Based, Random), PPO policy inference, multi-policy benchmark execution, backend REST routes, Copilot grounded scheduling inquiries, action masking constraints, discrete FIFO cohort wait time calculations, asymmetric platform congestion penalties, dual PPO V1 & MaskablePPO V2 model loading, and 20-seed deterministic evaluation consistency.
2. `tests/test_backend_api.py` (7 tests) — Station enrichment, single station, API contracts, advisories, digital twin routes.
3. `tests/test_database.py` (3 tests) — Password hashing, JWT token lifecycle, database CRUD operations.
4. `tests/test_data_pipeline.py` (4 tests) — Station metadata consistency, preprocessing, feature engineering causality.
5. `tests/test_decision_engine.py` (6 tests) — Overcrowding triage, headways/marshals, gate reversibility, station closure diversion, approval lifecycle, objective ranking.
6. `tests/test_digital_twin.py` (7 tests) — Concourse geometry, simulation kinematics, Fruin density matrix, hotspot identification, NFPA 130 evacuation, passenger conservation ($\Delta = 0$), 6 architectural floor plans.
7. `tests/test_digital_twin_3d.py` (9 tests) — 3D station configurations for all 6 canonical stations, Three.js HTML generation, graphics quality presets, evacuation mode, RL scheduling environment spaces, action stepping, deterministic seeds, passenger conservation, 2D/3D metadata consistency.
8. `tests/test_models.py` (4 tests) — Model artifacts existence, multi-horizon predictor, anomaly detector, evaluation metrics validity.
9. `tests/test_scenario_simulator.py` (6 tests) — 7 scenario profiles, passenger conservation bounds, queue waiting times, station closure cascade, stress inputs, Monte Carlo uncertainty bounds.
10. `tests/test_vision.py` (5 tests) — Detector initialization, tracker association, virtual counting lines, video processor single-image, ROI queue monitoring.
11. `tests/test_copilot.py` (6 tests) — Busiest station intent, multi-horizon forecast & SHAP explainability, scenario & model benchmarks, RBAC viewer safety guardrails, multi-intent & comparative network forecast, contextual follow-up memory.
12. `tests/test_explainability_conformal.py` (3 tests) — TreeSHAP XGBoost multi-horizon, TreeSHAP Random Forest, conformal prediction intervals.
13. `tests/test_route_optimizer.py` (5 tests) — Direct leg routing, transfer detection at STN_001, congestion penalty routing, invalid stations, passenger portal headless rendering.
14. `tests/test_reports.py` (5 tests) — Network summary PDF generation, incident audit PDF generation, PDF network route, PDF incidents route, CSV export route.
15. `tests/test_dashboard_pages.py` (14 tests) — All 14 Streamlit pages render defensively without KeyError under normal, degraded, and empty data states.
16. `tests/test_phase4.py` (10 tests) — Multi-intent separation, comparative network forecast ranking, contextual station follow-ups, synthetic CV ground-truth detection, neural CV detector, anomaly threshold standardization (-0.150), PDF telemetry snapshot separation, passenger portal carbon savings, RBAC viewer rejection, media upload validation.

---

## 3. Application Launch Commands

> **Important:** The Streamlit application entry point is `app.py` in the root workspace directory.

### Start the FastAPI Backend (Port 8000)
```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### Launch Streamlit Operations Center (Port 8501)
```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"
python -m streamlit run app.py --server.port 8501 --server.address localhost
```
