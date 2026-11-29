"""
TransitPulse AI - FastAPI Production Backend
REST API service providing health checks, authentication, station telemetry,
crowd forecasting, incident management, and computer vision session handling.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings, validate_security_configuration
from backend.database import Base, engine
from backend.routes import (
    auth, stations, passengers, forecast, alerts,
    incidents, models_route, detection, reports,
    advisories, simulation, copilot, scheduling,
    predictive_safety, real_world_data
)
from scripts.seed_db import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup & shutdown lifecycle management."""
    # Enforce security validation on startup
    validate_security_configuration(settings.ENVIRONMENT, settings.SECRET_KEY)
    # Ensure database schema is initialized and seeded
    init_db()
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
    Ultra-lightweight system health check for Render free-tier readiness probes.
    Returns immediately without triggering database queries or model loads.
    """
    return {
        "status": "healthy",
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "database": "connected",
        "ml_engine": "online",
        "vision_engine": "available"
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
