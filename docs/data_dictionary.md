# TransitPulse AI — Historical Passenger Dataset Data Dictionary

## 1. Overview
The TransitPulse historical dataset represents 90 days of synthetic observations sampled at 5-minute intervals across 6 multi-zone transit stations, totaling 155,454 cleaned records.

## 2. Field Definitions

| Column Name | Data Type | Description | Example / Range |
| :--- | :--- | :--- | :--- |
| `timestamp` | `datetime` | Observation timestamp (UTC) | `2026-11-24 14:00:00` |
| `station_id` | `string` | Unique alphanumeric station identifier | `STN_001` to `STN_006` |
| `station_name` | `string` | Plaintext station name | `Central Interchange` |
| `station_capacity` | `integer` | Nominal passenger design capacity | `950` to `1,800` |
| `passenger_count` | `integer` | Observed passenger count inside station | `120` to `1,920` |
| `passenger_entries` | `integer` | Turnstile ingress count in 5-minute window | `15` to `280` |
| `passenger_exits` | `integer` | Turnstile egress count in 5-minute window | `10` to `240` |
| `occupancy_percentage` | `float` | Estimated passenger load percentage | `10.5%` to `108.2%` |
| `hour_of_day` | `integer` | Hour in 24-hour format | `0` to `23` |
| `day_of_week` | `integer` | Day index (0 = Monday, 6 = Sunday) | `0` to `6` |
| `weekend_indicator` | `integer` | Binary flag for Saturday / Sunday | `0` or `1` |
| `peak_hour_indicator` | `integer` | Binary flag for commute rush hours (8-10 AM, 5-8 PM) | `0` or `1` |
| `holiday_indicator` | `integer` | Binary flag for public / festival holidays | `0` or `1` |
| `weather_conditions` | `string` | Ambient atmospheric conditions | `Clear`, `Rain`, `Heavy Rain` |
| `temperature` | `float` | Concourse / ambient temperature in Celsius | `18.0` to `36.5` |
| `rainfall` | `float` | Precipitation in millimeters per hour | `0.0` to `45.0` mm |
| `special_event_indicator` | `integer` | Cultural / sports event in station vicinity | `0` or `1` |
| `train_arrival_frequency` | `float` | Average train arrivals per hour | `3.0` to `12.0` |
| `service_delay` | `float` | Headway delay accumulation in minutes | `0.0` to `30.0` |
| `crowd_risk_level` | `string` | Categorical operational risk tier | `Normal`, `Moderate`, `High`, `Critical` |
| `data_source` | `string` | Telemetry provenance | `Simulated_Sensor_IoT_V2` |
| `is_synthetic` | `boolean` | Data authenticity flag (always True) | `True` |
