"""
TransitPulse AI - FastAPI Production Backend
REST API service providing health checks, authentication, station telemetry,
crowd forecasting, incident management, and computer vision session handling.
"""

import os
import importlib.util
from contextlib import asynccontextmanager
from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from backend.config import settings, validate_security_configuration
from backend.database import Base, engine
from backend.routes import (
    auth, stations, passengers, forecast, alerts,
    incidents, models_route, detection, reports,
    advisories, simulation, copilot, scheduling,
    predictive_safety, real_world_data
)
from scripts.seed_db import verify_and_prepare_database


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup & shutdown lifecycle management."""
    # Enforce security validation on startup
    validate_security_configuration(settings.ENVIRONMENT, settings.SECRET_KEY)
    # Ensure database schema is verified and ready (idempotent, skips demo seeding in production)
    try:
        verify_and_prepare_database()
    except Exception as exc:
        import logging
        logging.getLogger("uvicorn.error").warning(f"Database readiness verification warning: {exc}")
    yield


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="TransitPulse AI - AI-Powered Public Transport Crowd Intelligence, Predictive Analytics and Early-Warning System.",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url=f"{settings.API_V1_PREFIX}/openapi.json",
    lifespan=lifespan
)

# CORS middleware (configured with explicit trusted origins to prevent CSRF / credential leak)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_origin_regex=settings.ALLOWED_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["System"])
@app.get("/health", tags=["System"])
@app.get(f"{settings.API_V1_PREFIX}/health", tags=["System"])
def health_check():
    """
    System health check verifying database connectivity via SELECT 1
    and inspecting ML/vision subsystem readiness without loading heavy models.
    Returns HTTP 503 if the database is unavailable.
    """
    # 1. Verify actual database connectivity using SQLAlchemy SELECT 1
    db_connected = False
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        db_connected = True
    except Exception:
        db_connected = False

    # 2. Inspect ML availability accurately without loading heavy ML, SHAP, or PPO models
    artifacts_dir = getattr(settings, "ARTIFACTS_DIR", "artifacts")
    if not os.path.isabs(artifacts_dir) and not os.path.exists(artifacts_dir):
        alt_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), artifacts_dir)
        if os.path.exists(alt_path):
            artifacts_dir = alt_path

    has_meta = os.path.exists(os.path.join(artifacts_dir, "model_metadata.json"))
    has_model = (
        os.path.exists(os.path.join(artifacts_dir, "forecaster_xgb_horizons.joblib"))
        or os.path.exists(os.path.join(artifacts_dir, "forecaster_xgb.joblib"))
    )
    has_ml_pkg = (
        importlib.util.find_spec("xgboost") is not None
        and importlib.util.find_spec("sklearn") is not None
    )
    ml_status = "online" if (has_meta and has_model and has_ml_pkg) else "unavailable"

    # 3. Inspect Vision availability accurately without loading YOLO or PyTorch models
    has_vision_pkg = (
        importlib.util.find_spec("cv2") is not None
        or importlib.util.find_spec("ultralytics") is not None
    )
    vision_status = "available" if has_vision_pkg else "unavailable"

    # 4. Return HTTP 503 if the database is unavailable
    if not db_connected:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unhealthy",
                "service": settings.PROJECT_NAME,
                "version": settings.VERSION,
                "database": "unavailable",
                "ml_engine": ml_status,
                "vision_engine": vision_status,
            }
        )

    overall_status = "healthy" if ml_status == "online" else "degraded"
    return {
        "status": overall_status,
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "database": "connected",
        "ml_engine": ml_status,
        "vision_engine": vision_status,
    }


# Include route modules
app.include_router(auth.router, prefix=settings.API_V1_PREFIX)
app.include_router(stations.router, prefix=settings.API_V1_PREFIX)
app.include_router(passengers.router, prefix=settings.API_V1_PREFIX)
app.include_router(forecast.router, prefix=settings.API_V1_PREFIX)
app.include_router(alerts.router, prefix=settings.API_V1_PREFIX)
app.include_router(incidents.router, prefix=settings.API_V1_PREFIX)
app.include_router(models_route.router, prefix=settings.API_V1_PREFIX)
app.include_router(detection.router, prefix=settings.API_V1_PREFIX)
app.include_router(reports.router, prefix=settings.API_V1_PREFIX)
app.include_router(advisories.router, prefix=settings.API_V1_PREFIX)
app.include_router(simulation.router, prefix=settings.API_V1_PREFIX)
app.include_router(copilot.router, prefix=settings.API_V1_PREFIX)
app.include_router(scheduling.router, prefix=settings.API_V1_PREFIX)
app.include_router(predictive_safety.router, prefix=settings.API_V1_PREFIX)
app.include_router(real_world_data.router, prefix=settings.API_V1_PREFIX)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
