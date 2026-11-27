"""
TransitPulse AI - Computer Vision Detection Routes
API endpoints for image/video upload, inference session logging, and statistics.
"""

import os
import uuid
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException, status
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models.models import DetectionSession
from backend.schemas.schemas import DetectionSessionResponse

router = APIRouter(prefix="/detection", tags=["Computer Vision"])
UPLOAD_DIR = "data/samples/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.post("/upload", response_model=DetectionSessionResponse)
async def upload_detection_media(
    file: UploadFile = File(...),
    source_type: str = Form("video"),
    db: Session = Depends(get_db)
):
    """
    Receives image or video file for passenger counting and tracking.
    Validates file extension and size, saves to upload staging directory,
    and initializes detection session record.
    """
    allowed_exts = [".mp4", ".avi", ".mov", ".jpg", ".jpeg", ".png"]
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{ext}'. Allowed: {allowed_exts}"
        )

    now_utc = datetime.now(timezone.utc)
    session_id = f"CV-{now_utc.year}-{uuid.uuid4().hex[:8].upper()}"
    save_filename = f"{session_id}_{file.filename}"
    save_path = os.path.join(UPLOAD_DIR, save_filename)

    # Stream file to disk with 50MB limit
    max_size = 50 * 1024 * 1024  # 50MB
    size = 0
    with open(save_path, "wb") as f_out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > max_size:
                f_out.close()
                os.remove(save_path)
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail="File exceeds maximum allowed upload size (50 MB)."
                )
            f_out.write(chunk)

    # Initialize session record
    session = DetectionSession(
        session_id=session_id,
        source_type="image" if ext in [".jpg", ".jpeg", ".png"] else "video",
        filename=save_filename,
        total_frames=1 if ext in [".jpg", ".jpeg", ".png"] else 0,
        total_detected_passengers=0,
        unique_tracked_persons=0,
        processing_speed_fps=0.0,
        created_at=now_utc
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


@router.get("/{session_id}", response_model=DetectionSessionResponse)
def get_detection_session(session_id: str, db: Session = Depends(get_db)):
    """Retrieves detection session details and statistics."""
    session = db.query(DetectionSession).filter(DetectionSession.session_id == session_id).first()
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Detection session '{session_id}' not found."
        )
    return session
