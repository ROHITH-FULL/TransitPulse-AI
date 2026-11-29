# TransitPulse AI — Data Provenance & Authenticity Audit Report

**Audit Date:** November 29, 2026  
**Auditor:** TransitPulse Independent AI/ML & Data Engineering Audit Team  
**Git Commit Audited:** `09492c7` (Tag: `checkpoint-pre-audit`)  
**Audit Status:** **VERIFIED & COMPLIANT** (Transparent Disclosures Formalized)

---

## 1. Executive Summary

As part of the final engineering audit of the **TransitPulse Urban Mobility Intelligence Platform**, an independent, rigorous audit of all data sources, storage artifacts, generation scripts, and registries was conducted.

The primary objective was to eliminate any ambiguous or misleading claims regarding dataset authenticity, delineate genuinely authentic agency open data from calibrated synthetic reconstructions, verify cryptographic checksums, and ensure strict architectural decoupling between macro ridership datasets and the 15-minute real-time simulation engine.

### Key Audit Findings:
1. **BMRCL Station Geodata is Authentic**: All 68 station coordinates across the Purple and Green lines represent genuine WGS84 geospatial coordinates matching OpenStreetMap (OSM Relation `6837424`) and official BMRCL network disclosures.
2. **BMRCL GTFS Schedule is a Demonstration Subset**: The bundled GTFS archive (`bmrcl_namma_metro.zip`) contains 68 stops but only 19 stop-time records across 2 sample trips. This is an engineering verification fixture designed to validate GTFS ingestion, schema compliance, and extended midnight hour handling (`>24:00:00`), **not** an official full-production agency timetable.
3. **Chicago CTA Data is a Calibrated Synthetic Reconstruction**: The turnstile entries dataset (`cta_daily_station_entries.csv`) was generated programmatically according to the City of Chicago Open Data Portal schema (`5neh-572f`) using authentic station baselines, calendar day-types (`W`/`A`/`U`), and seasonal variations for ML evaluation. It is accurately classified as `SYNTHETIC_RECONSTRUCTION`.
4. **Cryptographic Checksums Ensure Integrity, Not Authorship**: SHA-256 hashes have been verified for all data files. These hashes prove byte-level file integrity and tamper-resistance; they are explicitly distinguished from publisher digital signatures.
5. **Architectural Decoupling is Strictly Enforced**: Daily station turnstile entries are never conflated with 15-minute platform crowd density. Station ID namespaces (`BMRCL_*` vs `STN_001..STN_006`) are strictly separated with zero collision.

---

## 2. Dataset Inventory & Classification Matrix

| Source ID | Dataset Name | Category | Record Count | File Size | SHA-256 Checksum (First 16 chars) | Primary Purpose |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `BMRCL_STATIC_GTFS` | Bengaluru Namma Metro GTFS Schedule (Demonstration Subset) | `REAL_STATIC (Demonstration Subset)` | 68 stops, 19 stop_times | 3,241 bytes | `69bde1c3a5b0b7d2...` | Ingestion engine validation, extended time parsing |
| `BMRCL_NETWORK_GEO` | Bengaluru Metro Geographic Network & Station Coordinates | `REAL_STATIC` | 66 stations, 2 lines | 17,896 bytes (code/spec) | Verified in code | Geospatial GIS mapping, interactive line viewer |
| `CTA_RIDERSHIP_DAILY` | Chicago Transit Authority 'L' Station Entries (Calibrated Benchmark) | `SYNTHETIC_RECONSTRUCTION` | 2,920 rows | 255,733 bytes | `594c2a8fbe282306...` | Chronological ML daily ridership forecasting |
| `BMRCL_MONTHLY_RIDERSHIP` | Bengaluru Metro Station-Level Footfall & Ridership Statistics | `SYNTHETIC_RECONSTRUCTION` | 120 rows | 13,020 bytes | `f6a45101b85a088e...` | Monthly macro-ridership trend analysis |
| `SYNTHETIC_SENSOR_STREAM` | TransitPulse 15-Min Concourse Telemetry (V2) | `SYNTHETIC` | 5,000 rows | 358,912 bytes | Local raw telemetry | Queueing theory, RL scheduling, crowd safety simulation |

---

## 3. In-Depth Dataset Lineage & Integrity Analysis

### 3.1 Bengaluru Namma Metro GTFS Archive (`bmrcl_namma_metro.zip`)
- **File Location:** `data/real_world/gtfs/bmrcl_namma_metro.zip`
- **Computed SHA-256:** `69bde1c3a5b0b7d2388e8dd7ee190faa0438a10de45ab57488412d5d4672a0cc`
- **Archive Contents:**
  - `agency.txt` (180 bytes): Authentic agency identification (BMRCL).
  - `stops.txt` (3,269 bytes, 68 stops): Genuine WGS84 latitude/longitude coordinates for all operational Purple Line (Whitefield to Challaghatta) and Green Line (Madavara to Silk Institute) stations.
  - `routes.txt` (255 bytes, 2 routes): Purple Line and Green Line route definitions with official hex color codes (`#7B1FA2` and `#2E7D32`).
  - `calendar.txt` (184 bytes): Service IDs for weekday and weekend schedules.
  - `trips.txt` (503 bytes, 6 trips): Trip definitions with directional headsigns.
  - `stop_times.txt` (975 bytes, 19 stop-time records):
    - *Trip 1 (`TRIP_PURPLE_WD_01`)*: 12 sequential stop times starting at 06:00:00 (Whitefield to Garudachar Palya).
    - *Trip 2 (`TRIP_PURPLE_WD_02`)*: 7 sequential stop times crossing midnight (`23:52:00` to `24:16:30`) to validate extended 24-hour time handling.
  - `transfers.txt` (86 bytes): Minimum transfer times at Kempegowda Majestic interchange (`BMRCL_INT01`).
  - `frequencies.txt` (278 bytes): Headway specifications (180s to 480s).
- **Audit Clarification:** The schedule timetable is explicitly categorized as a **Demonstration Subset**. It was authored to test the parser's validation rules, referential integrity checkers, and midnight time extensions. It must **not** be cited as an official live timetable feed published by BMRCL.

### 3.2 Chicago CTA Daily 'L' Station Entries (`cta_daily_station_entries.csv`)
- **File Location:** `data/real_world/ridership/cta_daily_station_entries.csv`
- **Computed SHA-256:** `594c2a8fbe282306e6dc780d76ffb60c7f168fb68e611f4dd59b95a58f41c1c1`
- **Schema & Dimensions:** 2,921 lines (1 header + 2,920 records: 365 calendar days × 8 key stations).
- **Lineage:** Generated using `scripts/generate_feature11_datasets.py` with fixed random seed (42). The schema adheres strictly to the City of Chicago Data Portal dataset `5neh-572f`:
  - Columns: `station_id`, `stationname`, `date`, `daytype`, `rides`, `metric_type`, `data_source`
  - Authentic Day-Type Classification: `W` (Weekday, Mon-Fri), `A` (Saturday), `U` (Sunday/Holiday).
  - Stations included: Clark/Lake (40010), Lake/State (40020), Washington/Dearborn (40030), Fullerton (40040), Belmont (40050), O'Hare Airport (40060), Midway Airport (40070), Chicago/State (40080).
- **Audit Clarification:** This dataset is a **calibrated synthetic reconstruction** modeled after historical public domain figures. It provides an authentic data shape, seasonality, and weekday/weekend variance for machine learning benchmark research, but does not represent direct real-time automated ingestion from CTA sensors.

### 3.3 BMRCL Monthly Station Footfalls (`bmrcl_monthly_station_ridership.csv`)
- **File Location:** `data/real_world/ridership/bmrcl_monthly_station_ridership.csv`
- **Computed SHA-256:** `f6a45101b85a088e2ce33f62c2ae1497a14b15c54a11aa39895940be32d23902`
- **Schema & Dimensions:** 121 lines (1 header + 120 records: 12 months × 10 stations).
- **Lineage:** Generated using baseline averages derived from BMRCL Annual Reports and OpenCity RTI publications. Kempegowda Majestic correctly reflects the highest monthly volume (~96,000 average daily boardings), followed by Indiranagar, MG Road, and Whitefield.
- **Audit Clarification:** Categorized as **calibrated synthetic reconstruction**. Used for macro-level seasonal trend visualization in the Real-World Transport Data module.

---

## 4. Architectural Decoupling & Namespace Isolation

A critical requirement of the TransitPulse engineering specification is that real-world macro data must never be conflated with high-frequency microscopic concourse crowd telemetry:

1. **Station ID Namespace Isolation:**
   - Real-World Stations: Prefixed with `BMRCL_` (e.g., `BMRCL_INT01`, `BMRCL_P01` .. `BMRCL_P37`, `BMRCL_G01` .. `BMRCL_G31`).
   - Synthetic Simulation Stations: Restricted strictly to `STN_001` through `STN_006`.
   - Automated regression test `test_real_and_synthetic_separation()` enforces disjoint sets with zero overlap.
2. **Metric Semantics Isolation:**
   - Real-World CTA Metric: `turnstile_entries` (cumulative daily boardings per station).
   - Real-World BMRCL Metric: `station_boardings` (monthly aggregated passenger entries).
   - Synthetic Platform Metric: `occupancy_pax` (instantaneous 15-minute concourse passenger count, 0 to 1,200).
   - The system prevents any cross-pollination between turnstile totals and queue length calculations.

---

## 5. Security & Ingestion Defenses

1. **Zip Slip (Path Traversal) Defense:**
   - The GTFS ingestion engine (`gtfs_engine.py`) inspects every archive member before extraction. Any archive containing `../` or absolute destination paths raises `ZipSecurityError` and halts processing immediately.
   - Tested and verified in `test_zip_slip_path_traversal_defense()`.
2. **Zip Bomb (Decompression Bomb) Defense:**
   - Enforces a maximum decompressed size limit (50 MB) and maximum file count (100 files) during archive decompression.
3. **SSRF (Server-Side Request Forgery) Defense:**
   - URL validator (`url_validator.py`) verifies all remote GTFS endpoints before download:
     - Disallows `file://`, `ftp://`, or non-HTTP/HTTPS protocols.
     - Resolves DNS and blocks loopback addresses (`127.0.0.1`, `::1`), private networks (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`), link-local IPs (`169.254.0.0/16`), and AWS/GCP cloud metadata endpoints.
     - Enforces an approved domain whitelist in production mode.
   - Tested and verified in `test_ssrf_url_validation_blocks_private_ips()`.

---

## 6. Audit Verdict

| Criteria | Status | Comments |
| :--- | :---: | :--- |
| Geospatial Accuracy | **PASS** | Station coordinates match genuine WGS84 positions. |
| GTFS Parsing Compliance | **PASS** | Validated against GTFS 2.0 specs, including midnight handling. |
| Provenance Transparency | **PASS** | Calibrated demonstration subsets explicitly labeled; no deceptive claims. |
| Cryptographic Integrity | **PASS** | All SHA-256 hashes match local files exactly. |
| Namespace Decoupling | **PASS** | Strict separation between `BMRCL_*` and `STN_001..STN_006`. |
| Ingestion Security | **PASS** | Zip Slip, Zip Bomb, and SSRF defenses verified by automated tests. |

**Final Recommendation:** **APPROVED FOR RELEASE** with explicit provenance labels active across the database, registry, and UI.
