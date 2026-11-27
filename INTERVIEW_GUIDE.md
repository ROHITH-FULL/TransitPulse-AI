# TransitPulse — Technical Architecture & Interview Deep-Dive Guide

This technical guide provides comprehensive, senior-level architectural explanations, mathematical derivations, and engineering trade-offs implemented in **TransitPulse — Urban Mobility Intelligence**.

---

## 1. Executive Architecture Overview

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
           ├── Digital Twin 2.0 (60 FPS Kinematics, NFPA 130 Egress)
           ├── Scenario Simulator 2.0 (Monte Carlo, Queue Modeling)
           ├── Operations Copilot (Grounded NLP Analytical Retrieval)
           ├── Smart Commuter Portal (Multi-Objective NetworkX Routing)
           └── Regulatory Reports (ReportLab ISO 9001 & PDF Audits)
```

---

## 2. Machine Learning Architecture & Multi-Horizon Forecasting

### Why Direct Multi-Horizon Forecasting Instead of Recursive Autoregression?
- **Error Accumulation Risk:** In recursive autoregression ($\hat{y}_{t+1} = f(y_t)$, $\hat{y}_{t+2} = f(\hat{y}_{t+1})$), prediction errors compound quadratically over longer horizons ($+60\text{m}$, $+90\text{m}$).
- **Direct Multi-Model Strategy:** TransitPulse trains dedicated XGBoost regressors for each step $h \in \{1, 2, 3, 4, 6\}$ (corresponding to $+15\text{m}$, $+30\text{m}$, $+45\text{m}$, $+60\text{m}$, $+90\text{m}$).
- **Benefits:** No error compounding, horizon-specific feature sensitivity (e.g. weather impacts $+60\text{m}$ more than $+15\text{m}$), and sub-millisecond inference latency ($1.2\text{ ms}$).

### Feature Engineering & Causality Protection
- **Lag Telemetry:** $y_{t-1}, y_{t-2}, y_{t-4}$ capturing short-term flow momentum.
- **Rolling Statistics:** 15m, 30m, and 60m rolling mean and standard deviation to capture local volatility without leaking future data.
- **Diurnal & Weekly Cyclical Encodings:**
  $$\sin\left(\frac{2\pi \cdot \text{hour}}{24}\right), \quad \cos\left(\frac{2\pi \cdot \text{hour}}{24}\right), \quad \sin\left(\frac{2\pi \cdot \text{dow}}{7}\right), \quad \cos\left(\frac{2\pi \cdot \text{dow}}{7}\right)$$
  Preserves topological continuity between 23:59 and 00:00.
- **Capacity & Exogenous Signals:** Rated station capacity, platform count, rainfall rate, temperature, service delay indicators.

### Split-Conformal Prediction Intervals
Instead of assuming arbitrary Gaussian $\pm 10\%$ bands, TransitPulse employs distribution-free **Split-Conformal Calibration**:
1. Compute absolute calibration residuals on held-out out-of-fold temporal validation:
   $$R_i = |y_i - \hat{y}_i|$$
2. Determine the empirical conformal quantile for target miscoverage $\alpha = 0.10$ ($90\%$ coverage):
   $$\hat{q} = \text{Quantile}_{1 - \alpha}\left(R_1, \dots, R_n\right)$$
3. Construct finite-sample guaranteed bounds:
   $$\hat{C}(x) = [\max(0, \hat{y} - \hat{q}), \min(\text{Capacity}, \hat{y} + \hat{q})]$$

---

## 3. Explainable AI: TreeSHAP Attribution Engine

### Theoretical Grounding
TransitPulse uses **TreeSHAP** (Lundberg et al., Nature Machine Intelligence 2020) rather than model-agnostic perturbation methods (such as KernelSHAP or LIME) because:
- **Exact Shapley Values:** Computes mathematically exact attributions satisfying Efficiency, Symmetry, Dummy, and Additivity axioms:
  $$\hat{f}(x) = \phi_0 + \sum_{i=1}^{M} \phi_i(x)$$
- **Computational Complexity:** Reduced from exponential $O(TL2^M)$ to polynomial $O(TLD^2)$, where $T$ is the number of trees, $L$ is max leaves, and $D$ is maximum tree depth.
- **Operational Value:** Dispatches clear explanations to transit operators: "Expected base crowd is $580\text{ pax}$. Surge is driven $+84.2\text{ pax}$ by recent 15m rolling velocity and $+42.1\text{ pax}$ by diurnal peak rush hour, moderated by $-18.0\text{ pax}$ due to dry weather."

---

## 4. Architectural Digital Twin 2.0 & Transit Engineering

### John J. Fruin Level of Service (LoS) Standards
TransitPulse abandons arbitrary density thresholds in favor of the **Transit Capacity and Quality of Service Manual (TCQSM)** and John J. Fruin pedestrian planning standards:

| Level of Service (LoS) | Pedestrian Walkway Density | Platform Queue Density | Commuter Experience |
| :---: | :---: | :---: | :--- |
| **LoS A** | $< 0.31\text{ pax/m}^2$ | $< 0.8\text{ pax/m}^2$ | Free flow; freely selected walking speeds; bypassing unhindered. |
| **LoS B** | $0.31 - 0.43\text{ pax/m}^2$ | $0.8 - 1.2\text{ pax/m}^2$ | Normal flow; slight restrictions on passing slower pedestrians. |
| **LoS C** | $0.43 - 0.72\text{ pax/m}^2$ | $1.2 - 1.8\text{ pax/m}^2$ | Stable flow; walking speeds constrained; directional conflicts possible. |
| **LoS D** | $0.72 - 1.08\text{ pax/m}^2$ | $1.8 - 2.5\text{ pax/m}^2$ | Crowded flow; restricted movement; significant physical friction. |
| **LoS E** | $1.08 - 2.17\text{ pax/m}^2$ | $2.5 - 3.3\text{ pax/m}^2$ | Unstable flow; intermittent shuffling; capacity limit of facility. |
| **LoS F** | $> 2.17\text{ pax/m}^2$ | $> 3.3\text{ pax/m}^2$ | Breakdown / Jam density; complete physical contact; crush risk. |

### Speed-Density Decay Law
Agent kinematics in the microscopic Canvas simulation are governed by Fruin's speed decay formulation:
$$v(D) = v_0 \times \max\left(0.15,\, 1.0 - \frac{D}{D_{jam}}\right)$$
where unimpeded velocity $v_0 = 1.25\text{ m/s}$ and jam density $D_{jam} = 3.0\text{ pax/m}^2$.

### Strict Passenger Conservation Ledger
Every commuter agent in the simulation adheres strictly to conservation of mass:
$$N_{active}(t) = N_{spawned}(t) + N_{alighted}(t) - N_{boarded}(t) - N_{exited}(t) - N_{evacuated}(t)$$
$$\Delta = N_{active}(t) - \left(N_{inflow} - N_{outflow}\right) \equiv 0$$

### NFPA 130 Emergency Evacuation Drills
Evacuation clearance adheres to the **NFPA 130 Standard for Fixed Guideway Transit and Passenger Rail Systems**:
- **Boundary Egress Discharge:** $1.3\text{ persons per meter width per second}$ ($78\text{ pax/min/m}$).
- **Target Benchmark:** Facility concourse and platforms must be fully evacuated within $T_{clear} \le 360\text{ seconds}$ ($6.0\text{ minutes}$).

---

## 5. Contingency Modeling & Little's Law Queue Dynamics

In the Scenario Simulator 2.0:
- **Arrival Rate ($\lambda$):** Scaled by scenario surge multiplier and decay functions:
  $$\lambda(t) = \lambda_{base} \times S(t)$$
- **Service Rate ($\mu$):** Governed by platform train headway $H$ and train capacity $C_{train}$:
  $$\mu = \frac{C_{train}}{H}$$
- **Queue Accumulation ($L_q$):**
  $$L_q(t + \Delta t) = \max\left(0,\, L_q(t) + (\lambda(t) - \mu) \cdot \Delta t\right)$$
- **Commuter Wait Time ($W_q$):** Derived from Little's Law:
  $$W_q(t) = \frac{H}{2} + \frac{L_q(t)}{\mu}$$

---

## 6. Multi-Objective NetworkX Route Optimizer

TransitPulse models the 6-station rapid transit system as an undirected attributed graph $G = (V, E)$:
- **Nodes ($V$):** Stations with real-time crowd occupancies and step-free accessibility metadata.
- **Edges ($E$):** Track corridors with travel times $t_e$ and distances $d_e$.

### Objective Functions:
1. **Fastest Route (Dijkstra):**
   $$w_e = t_e$$
2. **Least Crowded (Comfort First):**
   $$w_e = t_e \times \left(1.0 + 3.0 \times \bar{\text{Occ}}_e^2\right)$$
   Exponentially penalizes corridors serving stations near capacity.
3. **Balanced Route:**
   $$w_e = 0.7 \cdot t_e + 0.3 \cdot \left[t_e \times (1.0 + 1.5 \cdot \bar{\text{Occ}}_e)\right]$$
4. **Transfer Penalty:** Line changes at `STN_001` automatically inject a $+3.5\text{ minute}$ transfer penalty.

---

## 7. Security, RBAC & Defensive Engineering

1. **Role-Based Access Control (RBAC):**
   - `viewer`: Read-only access to telemetry, forecasts, and public transit portals.
   - `operator`: Authorized to trigger evacuations, run scenario simulations, and step digital twin flows.
   - `admin`: Authorized to approve/reject operational advisories, configure alert thresholds, and commit CSV ingestion pipelines.
2. **Deterministic Copilot Guardrails:**
   - Zero hallucinated statistics.
   - If user asks for operational actions under `viewer` role, the Copilot enforces `RBAC_DENIED`.
3. **OpenBLAS Windows Process Stability:**
   - Multi-threaded OpenBLAS concurrency is explicitly restricted via `$env:OPENBLAS_NUM_THREADS="1"` and `$env:OMP_NUM_THREADS="1"` to prevent Windows heap corruptions (`0xc0000374`).
