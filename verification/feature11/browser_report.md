# TransitPulse — Feature 11 Browser Verification Report

**Date:** 2026-11-29  
**Feature:** Phase 5 — Feature 11: Real-World Transport Data Intelligence  
**Verified Origin:** `http://localhost:8501/`  
**FastAPI Backend:** `http://127.0.0.1:8000/`  
**Execution Environment:** Chromium Headless (1440x900 viewport)  
**Host Facts Verification:** Host-observed origin `http://localhost:8501`, blocked origins: none.  
**Verified Evidence Screenshot:** `verification/feature11/screenshots/final_step_34.png`

---

## 1. Verified Dashboard Sections

### Tab A: Data Source Overview
- **Executive Metric Ribbon:**
  - `Registered Sources`: 6 Feeds across 2 transit agencies (BMRCL & CTA) + 1 benchmark (MBTA).
  - `Real-World Stations`: 66 physical stations across Bengaluru Purple and Green lines.
  - `Imported Records`: 3,108 cryptographically verified records.
  - `Weekday/Weekend Ratio`: 1.93x commuter cyclicality.
  - `Data Quality Status`: 100% Validated (0 corrupt feeds).
- **Registered Feed Cards:**
  1. `Bengaluru Namma Metro GTFS Schedule` (`REAL_STATIC`, v2026.1, 68 records)
  2. `Bengaluru Metro Geographic Network & Station Coordinates` (`REAL_STATIC`, v2026.2, 66 records)
  3. `Chicago Transit Authority 'L' Station Entries - Daily Totals` (`REAL_HISTORICAL`, 5neh-572f, 2,920 records)
  4. `Bengaluru Metro Station-Level Footfall & Ridership Statistics` (`REAL_HISTORICAL`, 2025-2026, 120 records)
  5. `MBTA Public Transit GTFS Schedule` (`REAL_STATIC`, 2026-Q1, 7,800 records)
  6. `TransitPulse Synthetic 15-Minute Concourse Telemetry (V2)` (`SYNTHETIC`, 2.1.0, 5,000 records)
- **Mode Decoupling Policy:** Verified clear banner emphasizing strict isolation between real datasets and synthetic simulation models.

### Tab B: Geographic Explorer
- **Interactive OpenStreetMap Map:** Rendered Purple Line corridor (37 stations) and Green Line corridor (31 stations) with Kempegowda Majestic interchange star marker.
- **Corridor & Station Filters:** Interactively switched corridor filter to `Purple Line` and inspected `Whitefield (Kadugodi)` (`BMRCL_P01`, 12.9961°N, 77.7609°E).
- **Honest Telemetry Disclosure:** Confirmed `Real-Time Concourse Density` explicitly displayed `<span style='color: #F59E0B;'>Unavailable in Open Feed</span>`.
- **Offline Schematic Fallback:** Checked the offline fallback toggle; confirmed high-contrast Cartesian schematic grid rendered without tile server dependencies.

### Tab C: Historical Ridership Analytics
- **Day-of-Week Influx Profile:** Rendered bar chart of mean daily boardings by day of the week with weekend differentiation.
- **Station Rankings:** Verified table ranking top stations (`Chicago/State`, `Clark/Lake`, `Lake/State`, `Fullerton`, etc.).
- **Monthly Seasonality:** Line chart verified showing summer travel peaks vs winter dips.
- **Real-World Anomaly Detection:** Verified outlier table listing z-score anomalies (blizzard drop on 2025-02-15, festival surge on 2025-07-05).

### Tab D: Quality & Ingestion
- **Secure GTFS Upload:** Verified upload card with ZIP format enforcement and Zip Slip/Bomb quotas.
- **Feed Refresh:** Verified URL input with pre-populated `https://cdn.mbta.com/MBTA_GTFS.zip` and SSRF protection.
- **Audit Trail:** Verified recent ingestion audit records with SHA-256 integrity hashes.

### Tab E: ML Research Lab
- **Comparative Model Performance Table (Clark/Lake Station):**
  - Persistence Baseline: MAE 3,163.6 rides, RMSE 5,115.0, R² -0.390
  - Seasonal Baseline (Lag-7): MAE 637.4 rides, RMSE 850.0, R² 0.962
  - Random Forest Regressor: MAE 561.7 rides, RMSE 656.6, R² 0.977, 90% Conformal Coverage 98.1%
  - XGBoost Regressor: MAE 537.2 rides, RMSE 656.1, R² 0.977, 90% Conformal Coverage 91.2%
- **Actual vs Predicted Plot:** Verified time series with shaded 90% conformal prediction interval band.
- **Scientific Methodology Card:** Confirmed chronological split, zero future leakage, and honest limitation disclosures.

### Tab F: Provenance & Lineage
- Verified complete provenance table with Source IDs, Publishers, Regions, Licenses (ODbL, CC-BY 4.0, Chicago Open Data), and SHA-256 hashes.
- Verified redistribution notices for BMRCL, CTA, and MBTA open data.

---

## 2. Operations Copilot Grounded Query Verification
- Query: *"Which real-world datasets are available?"*
- Verified Response: Returned structured breakdown of all 5 verified open-data feeds with publishers, licenses, record counts, and provenance payload (`{"source":"DataSourceRegistry", "count":5}`) with zero hallucination.

---

## 3. Visual & Technical Verdict
- **Console Errors:** None.
- **Network Errors:** None.
- **Visual Integrity:** Dark theme `#0b0f19` consistent, responsive layouts, zero clipped text after layout polish.
- **Automated Tests:** 135/135 tests passing (100% pass rate).
