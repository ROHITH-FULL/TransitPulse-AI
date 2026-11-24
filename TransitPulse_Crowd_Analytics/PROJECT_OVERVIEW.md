# Project Overview

## Project title
**TransitPulse: Intelligent Public Transport Crowd Analytics and Early-Warning System**

## Problem statement
Public transport operators often lack a unified real-time view of passenger density across stations and platforms. Delayed awareness of crowd build-up can lead to long queues, uncomfortable travel, unsafe congestion and inefficient staff allocation.

## Objective
Build a dashboard that consolidates passenger-flow indicators, estimates station occupancy, highlights crowd hotspots and provides short-horizon warnings to support faster operational decisions.

## Proposed modules
1. Network Command Center
2. Station and Platform Explorer
3. Crowd Forecast Lab
4. Incident and Alert Register
5. Configurable threshold controls and downloadable reports

## Analytics approach in this prototype
Passenger counts are simulated per station. Occupancy is calculated as:

`Occupancy (%) = (Estimated passengers / Station design capacity) × 100`

The forecast module applies a simple time-of-day trend and small variation to provide an explainable demonstration. It is intentionally labelled as a prototype forecast rather than a trained ML model.

## Future enhancement path
- Connect a CCTV stream and detect/count people using YOLO + OpenCV.
- Track people across frames to reduce duplicate counts.
- Store time-series readings in MongoDB or PostgreSQL.
- Train an LSTM/Prophet/XGBoost model on historical station data.
- Send notifications to operator devices when thresholds are crossed.
- Add role-based access for control-room staff and transport administrators.
