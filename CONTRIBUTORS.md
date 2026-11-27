# TransitPulse — Contributor & Engineering Guidelines

Welcome to **TransitPulse — Urban Mobility Intelligence**. This project implements industry-standard software engineering, ML pipelines, simulation kinematics, and transit operations center standards.

---

## 1. Development Principles

1. **Non-Breaking Architecture:**
   - Preserve all existing 14 operational dashboard modules, 75 automated tests, trained ML models, and database schemas.
   - Do not replace or overwrite working models unless explicit drift criteria are met.

2. **Telemetry Data Integrity:**
   - Missing or degraded sensor telemetry must be represented accurately as `Unavailable` rather than fabricating zero values.
   - Maintain strict passenger conservation equations across all simulations ($\Delta = 0$).

3. **Causality Protection:**
   - Features must only use backward-looking historical observations (e.g. lag, rolling averages). Never leak future targets into training or inference vectors.

4. **Distribution-Free Calibration:**
   - Multi-horizon prediction intervals must use Split-Conformal empirical residual quantiles rather than uncalibrated arbitrary percentage bands.

5. **Local Grounding & Determinism:**
   - Operations Copilot responses must be strictly grounded in database telemetry, trained models, and decision engine playbooks. Never introduce paid external LLM dependencies for core operations.

---

## 2. Environment & OpenBLAS Memory Rules (Windows)

When running Python or pytest commands on Windows platforms, always configure the thread pool limits to avoid OpenBLAS memory allocation failures:

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
python -m pytest tests/ -v
```

---

## 3. Pull Request Checklist

Before submitting a PR:
- [ ] Run full automated test suite: `python -m pytest tests/ -v` (Must achieve 75+ passing tests).
- [ ] Verify both Desktop and Mobile views render without clipped labels or empty containers.
- [ ] Ensure all multiline HTML strings in Streamlit components have zero leading spaces (prevent CommonMark `<pre><code>` code block conversion).
- [ ] Update `DEVELOPMENT_STATUS.md` with relevant milestone completions.
