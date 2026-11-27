"""
TransitPulse AI - Test Suite: Operational Reports & PDF Exports
Verifies ReportLab PDF generation, metadata inclusion, and export routes.
"""

import pytest
from backend.services.report_generator import TransitReportGenerator, get_report_generator
from backend.routes.reports import export_pdf_report, export_report
from backend.database import SessionLocal


@pytest.fixture
def report_gen():
    return get_report_generator()


@pytest.fixture
def db_session():
    session = SessionLocal()
    yield session
    session.close()


def test_pdf_network_summary_generation(report_gen, db_session):
    """Verifies that the network summary PDF is generated with valid PDF magic bytes."""
    pdf_bytes = report_gen.generate_network_summary_pdf(db_session=db_session)
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 1000
    # PDF magic bytes
    assert pdf_bytes.startswith(b"%PDF")


def test_pdf_incident_audit_generation(report_gen, db_session):
    """Verifies that the incident audit PDF is generated with valid PDF magic bytes."""
    pdf_bytes = report_gen.generate_incident_audit_pdf(db_session=db_session)
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 500
    assert pdf_bytes.startswith(b"%PDF")


def test_reports_pdf_route_network(db_session):
    """Verifies GET /api/reports/pdf/network endpoint returns 200 and application/pdf."""
    resp = export_pdf_report(report_type="network", db=db_session)
    assert resp.status_code == 200
    assert resp.media_type == "application/pdf"
    assert resp.body.startswith(b"%PDF")
    assert "attachment" in resp.headers["Content-Disposition"]


def test_reports_pdf_route_incidents(db_session):
    """Verifies GET /api/reports/pdf/incidents endpoint returns 200 and application/pdf."""
    resp = export_pdf_report(report_type="incidents", db=db_session)
    assert resp.status_code == 200
    assert resp.media_type == "application/pdf"
    assert resp.body.startswith(b"%PDF")


def test_reports_csv_export_route(db_session):
    """Verifies GET /api/reports/export returns valid CSV content."""
    resp = export_report(report_type="incidents", format="csv", db=db_session)
    assert resp.status_code == 200
    assert resp.media_type == "text/csv"
    assert b"Incident ID" in resp.body or b"Station ID" in resp.body
