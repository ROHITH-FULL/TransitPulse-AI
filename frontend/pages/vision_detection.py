"""
TransitPulse - Computer Vision
Passenger detection, multi-object tracking, bi-directional virtual tripwire flow analytics,
and concourse density visualization with edge OpenCV/YOLO inference.
"""

import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from frontend.styles.theme import (
    get_plotly_layout_defaults, THEME_GREEN, THEME_AMBER, THEME_RED, THEME_ACCENT
)
from frontend.components.brand import render_page_header
from frontend.components.metrics import render_kpi_card, render_data_provenance_badge
from computer_vision.video_processor import VideoProcessor
from computer_vision.detector import PassengerDetector

# File upload safety limits
MAX_IMAGE_MB = 10
MAX_VIDEO_MB = 50


def render_vision_detection_page():
    """Renders Computer Vision edge tracking workspace."""
    st.markdown(
        render_page_header(
            title="Computer Vision",
            subtitle="Edge passenger detection, trajectory tracking, and bi-directional virtual tripwire flow analytics",
            category="MONITORING & INVESTIGATION",
            status_pill="EDGE VISION ACTIVE"
        ),
        unsafe_allow_html=True
    )

    processor = VideoProcessor()

    # Privacy & Safety Disclosure
    st.markdown(f"""
        <div style="display: flex; justify-content: space-between; align-items: center; background: #0F1722; border: 1px solid #1E2C3D; border-radius: 6px; padding: 7px 14px; margin-bottom: 14px; font-size: 11px;">
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="color: #10B981; font-weight: 700;">● PRIVACY COMPLIANT</span>
                <span style="color: #8DA5C0;">No facial recognition or biometric identification. Anonymous centroid spatial vectors only.</span>
            </div>
            <div style="color: #647B96; font-family: monospace;">
                ENGINE: OPENCV HOG / YOLOv8 PIPELINE
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Ingestion Source Selector
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    c_src, c_conf = st.columns([2, 1])
    with c_src:
        source_type = st.radio(
            "Video / Ingestion Source:",
            ["Benchmark Concourse Video Stream (Calibrated Demo)", "Upload Station Video / Image", "Live Terminal Camera (WebRTC)"],
            horizontal=True
        )
    with c_conf:
        conf_thresh = st.slider("Detection Confidence Threshold:", 0.2, 0.9, 0.45, 0.05)
    st.markdown("</div>", unsafe_allow_html=True)

    if "Benchmark Concourse" in source_type:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Benchmark Concourse CCTV Stream")
        st.caption("Processes pre-rendered station concourse video to demonstrate multi-object bounding boxes, ID assignment, and virtual line crossing.")

        col_btn, col_badge = st.columns([1, 2])
        with col_btn:
            run_demo = st.button("Run Concourse Vision Pipeline", type="primary", use_container_width=True)
        with col_badge:
            st.write("")
            st.markdown(f"<div style='margin-top: 4px;'>{render_data_provenance_badge('synthetic')}</div>", unsafe_allow_html=True)

        if run_demo:
            with st.spinner("Processing CCTV frames with multi-object tracker..."):
                demo_path = "data/samples/demo_passenger_stream.mp4"
                if not os.path.exists(demo_path):
                    demo_path = VideoProcessor.generate_demo_video()

                out_path = "data/samples/demo_output_annotated.mp4"
                report = processor.process_video_file(
                    video_path=demo_path,
                    output_path=out_path,
                    max_frames=45,
                    frame_skip=1
                )

            st.success("CCTV stream processing completed.")

            # Metric Cards Row
            m1, m2, m3, m4, m5 = st.columns(5)
            with m1:
                st.markdown(render_kpi_card("Frames Evaluated", f"{report.get('frames_processed', 0)}", "Full frame pass", "accent"), unsafe_allow_html=True)
            with m2:
                st.markdown(render_kpi_card("Inference Rate", f"{report.get('average_fps', 0):.1f} FPS", "Real-time edge", "nominal"), unsafe_allow_html=True)
            with m3:
                st.markdown(render_kpi_card("Unique Tracked", f"{report.get('unique_tracked_persons', 0)}", "Persistent IDs", "accent"), unsafe_allow_html=True)
            with m4:
                st.markdown(render_kpi_card("Inbound (IN)", f"{report.get('entry_count', 0)}", "Tripwire crosses", "nominal"), unsafe_allow_html=True)
            with m5:
                st.markdown(render_kpi_card("Outbound (OUT)", f"{report.get('exit_count', 0)}", "Tripwire crosses", "neutral"), unsafe_allow_html=True)

            st.write("")

            # Frame preview with HUD
            cap = cv2.VideoCapture(demo_path)
            ret, frame = cap.read()
            cap.release()
            if ret:
                annotated_frame, frame_stats = processor.process_image(frame)
                st.image(
                    cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB),
                    caption="CCTV Concourse Frame with Bounding Boxes, Tracking Vectors, and Virtual Counting Tripwire",
                    use_container_width=True
                )

        st.markdown("</div>", unsafe_allow_html=True)

    elif "Upload" in source_type:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Upload Station Image or Video Clip")
        st.caption(f"Accepted formats: JPG, PNG, MP4. File size limit: {MAX_VIDEO_MB}MB for video, {MAX_IMAGE_MB}MB for images.")

        uploaded_file = st.file_uploader(
            "Select CCTV media file:",
            type=["jpg", "jpeg", "png", "mp4"]
        )

        if uploaded_file is not None:
            # File size check
            file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
            if uploaded_file.name.lower().endswith((".jpg", ".jpeg", ".png")) and file_size_mb > MAX_IMAGE_MB:
                st.error(f"Image file exceeds maximum allowable limit ({MAX_IMAGE_MB} MB).")
                return
            elif uploaded_file.name.lower().endswith(".mp4") and file_size_mb > MAX_VIDEO_MB:
                st.error(f"Video file exceeds maximum allowable limit ({MAX_VIDEO_MB} MB).")
                return

            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)

            if uploaded_file.name.lower().endswith((".jpg", ".jpeg", ".png")):
                image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                if image is not None:
                    with st.spinner("Executing passenger detection and density calculation..."):
                        annotated, stats = processor.process_image(image)

                    st.markdown("### Detection Telemetry Output")
                    col_img, col_data = st.columns([1.5, 1.0])
                    with col_img:
                        st.image(
                            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                            caption=f"Annotated Output: {stats['visible_count']} Passengers Detected",
                            use_container_width=True
                        )

                    with col_data:
                        st.markdown(
                            render_kpi_card(
                                label="Detected Occupants",
                                value=f"{stats['visible_count']}",
                                note=f"Spatial Density: {stats['density_percentage']:.1f}%",
                                status="accent"
                            ),
                            unsafe_allow_html=True
                        )
                        st.markdown(f"""
                            <div style="background: #131E2D; border: 1px solid #1E2C3D; border-radius: 6px; padding: 12px; margin-top: 10px; font-size: 12px;">
                                <div><span style="color: #647B96;">Inference Latency:</span> <strong style="color: #FFFFFF;">{stats['latency_ms']} ms</strong></div>
                                <div style="margin-top: 4px;"><span style="color: #647B96;">Risk Status:</span> <strong style="color: #10B981;">{stats['risk_status']}</strong></div>
                                <div style="margin-top: 4px;"><span style="color: #647B96;">Vision Engine:</span> <strong style="color: #00A3FF;">{stats['backend'].upper()}</strong></div>
                            </div>
                        """, unsafe_allow_html=True)

            elif uploaded_file.name.lower().endswith(".mp4"):
                save_path = f"data/samples/uploads/{uploaded_file.name}"
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                with open(save_path, "wb") as f:
                    f.write(file_bytes)

                with st.spinner("Processing video frames and computing travel vectors..."):
                    out_vid = f"data/samples/uploads/annotated_{uploaded_file.name}"
                    report = processor.process_video_file(save_path, output_path=out_vid, max_frames=50)

                st.success(f"Video evaluated. Unique passengers tracked: {report.get('unique_tracked_persons', 0)}")
                st.json(report)

        st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Terminal Camera Input")
        camera_img = st.camera_input("Capture frame from local terminal or webcam:")
        if camera_img:
            bytes_data = camera_img.getvalue()
            cv_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
            annotated, stats = processor.process_image(cv_img)
            st.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                caption="Terminal Camera Passenger HUD",
                use_container_width=True
            )
            st.markdown(f"**Detected Persons:** {stats['visible_count']} | **Inference Time:** {stats['latency_ms']} ms")
        st.markdown("</div>", unsafe_allow_html=True)
