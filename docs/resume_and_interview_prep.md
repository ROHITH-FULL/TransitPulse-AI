# TransitPulse AI — Career, Resume & Interview Portfolio Guide

## 1. Professional GitHub Repository Metadata
- **Repository Title:** `TransitPulse-AI`
- **Tagline:** Production-Grade Public Transport Crowd Intelligence, Predictive Analytics & Early-Warning Platform
- **Topics:** `machine-learning`, `xgboost`, `computer-vision`, `fastapi`, `streamlit`, `time-series-forecasting`, `anomaly-detection`, `smart-city`, `yolov8`, `python`

---

## 2. Resume Bullet Points (ATS-Optimized)
- **Engineered end-to-end intelligent transit analytics platform** processing 150K+ time-series records across 6 stations, implementing trained **XGBoost and Random Forest** multi-horizon regressors achieving **R² = 0.956** and reducing forecasting error by **47%** over traditional baselines.
- **Architected asynchronous FastAPI microservices and PostgreSQL/SQLite database** with JWT authentication, role-based access control (RBAC), and SQLAlchemy ORM, serving predictive early-warning thresholds and telemetry via RESTful endpoints.
- **Implemented real-time edge computer vision pipeline** utilizing **YOLOv8 and OpenCV HOG** with Euclidean centroid tracking and virtual tripwires, computing bi-directional passenger entry/exit flow rates and concourse density at **25+ FPS**.

---

## 3. LinkedIn Project Announcement
```text
🚀 Excited to unveil TransitPulse AI: An Intelligent Public Transport Crowd Analytics & Predictive Early-Warning Platform!

Urban mass transit systems often face severe bottleneck congestion because conventional control rooms only respond after platforms are physically overcrowded. 

I designed and engineered TransitPulse AI to shift operations from reactive to proactive:
🔹 Multi-Horizon Predictive ML: Forecasts passenger volume up to 90 minutes ahead using trained XGBoost and Random Forest models (R² = 0.956, MAE = 29.6 pax).
🔹 Unsupervised Anomaly Detection: Employs an Isolation Forest model to flag passenger surges and sensor dropouts with causal explanations.
🔹 Edge Computer Vision: Tracks passenger velocity and bi-directional concourse tripwires using YOLOv8, OpenCV, and centroid association.
🔹 Full-Stack Production Architecture: Built with FastAPI, PostgreSQL/SQLite, JWT/RBAC security, Pytest automated testing, and a dark operations-center Streamlit dashboard.

Check out the architecture, code, and live demo on GitHub: [Link to Repository]
#MachineLearning #ComputerVision #FastAPI #Python #DataScience #ArtificialIntelligence #SoftwareEngineering
```

---

## 4. Two-Minute Elevator Pitch
> "TransitPulse AI is an end-to-end crowd intelligence and predictive analytics platform designed for public transport authorities. Today, control rooms rely on reactive CCTV feeds and alert systems that only trigger when a platform is already at maximum capacity. TransitPulse AI proactively forecasts platform passenger counts 15 to 90 minutes in advance using trained XGBoost and Random Forest models, achieving an R² of 0.956. We also built an unsupervised Isolation Forest model to detect sudden surges or sensor failures, and integrated edge computer vision with virtual tripwire tracking to measure directional passenger velocity. The platform features an asynchronous FastAPI backend with JWT authentication and an operations-center dashboard built in Streamlit. It enables transit operators to deploy marshals or adjust train headways before dangerous overcrowding happens."

---

## 5. Technical Interview Deep-Dive Explanation
### System Design & Machine Learning Architecture
- **Problem Formulation:** We modeled station occupancy forecasting as a multi-horizon tabular regression task. Given recent 5-minute passenger readings, we engineer 26 time-series features: lag observations (`lag_5m` through `lag_60m`), rolling statistics (`rolling_mean_15m`, `rolling_std_15m`), cyclical time encodings (sine and cosine of hour and day of week), and flow momentum.
- **Preventing Data Leakage:** We strictly used chronological train (70%), validation (15%), and holdout test (15%) splits without shuffling. All imputation and feature scalers were fitted only on the training set.
- **Model Selection & Tradeoffs:** Although Random Forest achieved competitive MAE (29.16 pax), XGBoost was selected as the champion due to its 1.8 ms inference latency vs 14.2 ms for Random Forest, critical for sub-second dashboard refreshes.
- **Anomaly Detection:** An Isolation Forest model isolates multivariate outliers in passenger flow, service delays, and entry/exit ratios. A decision score threshold (< -0.05) triggers real-time alerts.

---

## 6. Project Viva / Interview Questions & Answers (25 Q&A)

### Machine Learning & Data Pipeline
1. **Q: Why use XGBoost instead of an LSTM or Deep Learning model?**  
   *A:* Tabular transit telemetry with explicit temporal lags and cyclical encodings performs exceptionally well on gradient boosted decision trees. XGBoost trains in seconds, requires negligible memory, exhibits zero vanishing gradients on tabular data, and executes inferences in under 2 milliseconds on CPU.
2. **Q: How did you prevent temporal data leakage?**  
   *A:* By using chronological splitting without shuffling. Feature engineering and rolling calculations strictly look backward in time.
3. **Q: Why are cyclical sine/cosine features necessary for hour and day?**  
   *A:* Standard linear numbers make hour 23 and hour 0 appear 23 units apart, whereas they are adjacent in time. Sine and cosine projections preserve circular periodicity.
4. **Q: What is the difference between MAE and RMSE in your evaluation?**  
   *A:* MAE measures average absolute passenger error (29.6 pax). RMSE (60.2 pax) squares errors, penalizing extreme outlier prediction failures.
5. **Q: How do you handle missing sensor readings?**  
   *A:* The data preprocessing pipeline applies station-grouped median imputation for numerical features and mode imputation for categorical attributes, tracking changes in an audit report.
6. **Q: How does the Isolation Forest detect surges?**  
   *A:* It isolates anomalies by randomly partitioning feature dimensions. Anomalous surges require significantly fewer partition splits to isolate than normal baseline points.
7. **Q: What hyperparameter controls Isolation Forest sensitivity?**  
   *A:* The contamination factor (set to 0.025), which represents the expected proportion of abnormal outliers.
8. **Q: What feature had the highest predictive importance?**  
   *A:* `lag_5m` (38.4%), followed by `rolling_mean_15m` (19.2%), confirming that short-term momentum is the primary driver of crowd build-up.
9. **Q: How are prediction confidence intervals computed?**  
   *A:* Using the empirical root mean squared error on the holdout validation set across each specific horizon scaled by the standard normal critical value.
10. **Q: How does your system predict threshold crossing time?**  
    *A:* By evaluating sequential horizons (15m, 30m, 45m, 60m, 90m) and identifying the earliest time step where projected occupancy breaches the configurable threshold.

### Computer Vision & Edge Tracking
11. **Q: How does the virtual tripwire counting work?**  
    *A:* A coordinate line is defined in the camera field of view. As tracked passenger centroids transition from one side of the line to the other, directional vectors determine entry vs exit.
12. **Q: How do you prevent duplicate counting for the same passenger?**  
    *A:* Each unique track ID is recorded in an in-memory set once counted; subsequent frames check this set before incrementing.
13. **Q: What tracking algorithm did you implement?**  
    *A:* A Euclidean centroid and IoU association tracker that matches consecutive frame detections with greedy minimum-distance association.
14. **Q: What happens if CCTV hardware or YOLO is unavailable?**  
    *A:* The system automatically falls back to an OpenCV HOG people detector or runs in standalone simulated mode, ensuring 100% operational uptime.
15. **Q: Does the system perform facial recognition?**  
    *A:* No. The system strictly detects and tracks anonymized bounding boxes with no facial feature extraction or biometric storage.

### Software Engineering, Backend & Database
16. **Q: Why choose FastAPI over Flask?**  
    *A:* FastAPI provides native async support, automatic OpenAPI/Swagger documentation, Pydantic type validation, and high performance.
17. **Q: How is authentication implemented?**  
    *A:* Using OAuth2 Bearer tokens with JWT (JSON Web Tokens) signed with HMAC-SHA256 and salted bcrypt password hashing.
18. **Q: How is Role-Based Access Control enforced?**  
    *A:* FastAPI dependency injection validates user roles (`admin`, `operator`, `viewer`) on sensitive endpoints.
19. **Q: How does the database support both SQLite and PostgreSQL?**  
    *A:* SQLAlchemy ORM abstracts the SQL dialect. The connection string dynamically switches between SQLite for local tests and PostgreSQL/Neon for cloud deployments.
20. **Q: How does the Streamlit frontend interact with the backend?**  
    *A:* Via a unified API client that queries REST endpoints when online, with an automatic direct-service fallback for single-process demos.
21. **Q: What is the incident lifecycle in your system?**  
    *A:* State transitions flow from `OPEN` (alert triggered) to `INVESTIGATING` (operator assigned) to `RESOLVED` (marshals deployed, situation cleared).
22. **Q: How do you prevent database locks in SQLite during testing?**  
    *A:* By configuring `connect_args={"check_same_thread": False}` and using proper context managers to release sessions.
23. **Q: How is containerization structured?**  
    *A:* A multi-stage Dockerfile and docker-compose orchestration separating database, API backend, and frontend containers.
24. **Q: What CI/CD checks are configured?**  
    *A:* GitHub Actions runs automated pytest suites on every pull request and push to ensure zero regression.
25. **Q: What are the primary future enhancements for this project?**  
    *A:* Adding real-time Kafka message streaming for millions of IoT packets, deploying TensorRT for GPU-accelerated video inference, and training reinforcement learning agents for automated train dispatching.
