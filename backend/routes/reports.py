"""
TransitPulse AI - Reports & Data Export Routes
Generates downloadable CSV and PDF reports for operational audits, incident logs,
passenger histories, and data quality reports.
"""

import io
from datetime import datetime, timezone
from typing import Optional
import pandas as pd
from fastapi import APIRouter, Depends, Query, Response, HTTPException, status
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models.models import PassengerReading, Incident, CrowdAlert, Station

router = APIRouter(prefix="/reports", tags=["Reports & Export"])


@router.get("/export")
def export_report(
    report_type: str = Query("incidents", description="incidents, passengers, stations, alerts"),
    format: str = Query("csv", description="csv or json"),
    station_id: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Generates on-demand data export reports."""
    report_type = report_type.lower()
    format = format.lower()

    if report_type == "incidents":
        query = db.query(Incident)
        if station_id:
            query = query.filter(Incident.station_id == station_id)
        records = [
            {
                "Incident ID": inc.incident_id,
                "Station ID": inc.station_id,
                "Severity": inc.severity,
                "Title": inc.title,
                "Status": inc.status,
                "Reported At": inc.reported_at.isoformat() if inc.reported_at else "",
                "Resolved At": inc.resolved_at.isoformat() if inc.resolved_at else "",
                "Assigned Operator": inc.assigned_operator or "",
                "Action": inc.recommended_action
            }
            for inc in query.order_by(Incident.reported_at.desc()).all()
        ]
        filename = f"transitpulse_incidents_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    elif report_type == "passengers":
        query = db.query(PassengerReading)
        if station_id:
            query = query.filter(PassengerReading.station_id == station_id)
        records = [
            {
                "Timestamp": r.timestamp.isoformat() if r.timestamp else "",
                "Station ID": r.station_id,
                "Passengers": r.passenger_count,
                "Entries": r.passenger_entries,
                "Exits": r.passenger_exits,
                "Occupancy %": r.occupancy_percentage,
                "Risk Level": r.crowd_risk_level,
                "Delay Min": r.service_delay,
                "Weather": r.weather_conditions
            }
            for r in query.order_by(PassengerReading.timestamp.desc()).limit(1000).all()
        ]
        filename = f"transitpulse_passenger_history_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    elif report_type == "stations":
        records = [
            {
                "Station ID": s.station_id,
                "Name": s.name,
                "Capacity": s.capacity,
                "Zone": s.zone,
                "Platforms": s.platform_count,
                "Active": s.is_active
            }
            for s in db.query(Station).all()
        ]
        filename = f"transitpulse_stations_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    elif report_type == "alerts":
        query = db.query(CrowdAlert)
        if station_id:
            query = query.filter(CrowdAlert.station_id == station_id)
        records = [
            {
                "Alert ID": a.alert_id,
                "Station ID": a.station_id,
                "Severity": a.severity,
                "Timestamp": a.timestamp.isoformat() if a.timestamp else "",
                "Trigger": a.trigger_reason,
                "Recommended Action": a.recommended_action,
                "Acknowledged": a.is_acknowledged,
                "Acknowledged By": a.acknowledged_by or "",
            }
            for a in query.order_by(CrowdAlert.timestamp.desc()).all()
        ]
        filename = f"transitpulse_alerts_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown report type '{report_type}'."
        )

    df = pd.DataFrame(records)
    if format == "csv":
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        return Response(
            content=csv_buffer.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename={filename}.csv"}
        )
    else:
        return records


@router.get("/pdf/{report_type}")
def export_pdf_report(
    report_type: str,
    station_id: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Generates official branded PDF operational report using ReportLab."""
    from backend.services.report_generator import get_report_generator
    generator = get_report_generator()
    rtype = report_type.lower()

    if rtype in ["network", "summary", "daily"]:
        pdf_bytes = generator.generate_network_summary_pdf(db_session=db)
        fname = f"transitpulse_network_summary_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.pdf"
    elif rtype in ["incidents", "audit", "security"]:
        pdf_bytes = generator.generate_incident_audit_pdf(db_session=db, station_id=station_id)
        fname = f"transitpulse_incident_audit_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.pdf"
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown PDF report type '{report_type}'. Available: network, incidents."
        )

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={fname}"}
    )
