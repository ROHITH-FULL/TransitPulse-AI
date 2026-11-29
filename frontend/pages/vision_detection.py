"""
TransitPulse - Computer Vision 2.0
Edge passenger detection, multi-object trajectory tracking, configurable ROI queue zone,
CPU-friendly frame sampling, side-by-side comparison, and bi-directional tripwire analytics.
"""

import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from frontend.components.brand import render_page_header
from frontend.components.metrics import render_kpi_card, render_data_provenance_badge
from frontend.styles.theme import get_widget_width_kw
from computer_vision.video_processor import VideoProcessor

MAX_IMAGE_MB = 10
MAX_VIDEO_MB = 50


def render_vision_detection_page():
    """Renders Computer Vision 2.0 edge tracking workspace."""
    st.markdown(
        render_page_header(
            title="Computer Vision",
            subtitle="Edge passenger detection, trajectory vectors, configurable ROI queue tracking, and side-by-side HUD validation",
            category="MONITORING & INVESTIGATION",
            status_pill="EDGE VISION 2.0"
        ),
        unsafe_allow_html=True
    )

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

    # Ingestion, ROI & CPU Sampling Controls
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    c_src, c_conf, c_skip = st.columns([1.8, 0.9, 0.9])
    with c_src:
        source_type = st.radio(
            "Video / Ingestion Source:",
            [
                "Benchmark Concourse Video Stream (Calibrated Simulation Demo)",
                "Realistic Transit Station CCTV Sample (Photo Demo)",
                "Upload Station Video / Image",
                "Live Terminal Camera (WebRTC)"
            ],
            horizontal=True
        )
    with c_conf:
        conf_thresh = st.slider("Detection Confidence:", 0.2, 0.9, 0.45, 0.05)
    with c_skip:
        frame_skip = st.slider("CPU Frame Sampling (1/N):", 1, 5, 2, 1)

    c_roi1, c_roi2, c_roi3, c_roi4 = st.columns(4)
    with c_roi1:
        roi_x1 = st.slider("ROI Left (%)", 0.05, 0.45, 0.15, 0.05)
    with c_roi2:
        roi_x2 = st.slider("ROI Right (%)", 0.55, 0.95, 0.85, 0.05)
    with c_roi3:
        roi_y1 = st.slider("ROI Top (%)", 0.05, 0.45, 0.25, 0.05)
    with c_roi4:
        roi_y2 = st.slider("ROI Bottom (%)", 0.55, 0.95, 0.80, 0.05)
    st.markdown("</div>", unsafe_allow_html=True)

    processor = VideoProcessor(
        confidence_threshold=conf_thresh,
        roi_box_ratios=(roi_x1, roi_y1, roi_x2, roi_y2),
    )

    if "Benchmark Concourse" in source_type:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Benchmark Concourse CCTV Stream")
        st.caption("Evaluates multi-object persistent tracking, virtual tripwires, and ROI queue accumulation using the calibrated synthetic ground-truth engine.")

        col_btn, col_badge = st.columns([1.2, 1.8])
        with col_btn:
            run_demo = st.button("Run Concourse Vision Pipeline", type="primary", **get_widget_width_kw(st.image))
        with col_badge:
            st.markdown(
                "<div style='background:#101B2B; border:1px solid #1E2C3D; border-left:3px solid #10B981; border-radius:4px; padding:6px 12px; font-size:11px; color:#A0B3C6;'>"
                "<strong>ACTIVE ENGINE:</strong> <span style='color:#10B981; font-family:monospace;'>SYNTHETIC SIMULATION GROUND-TRUTH TRACKER</span><br/>"
                "Ground-truth kinematic commuter tracking avoiding neural texture false-negatives on synthetic geometry."
                "</div>",
                unsafe_allow_html=True
            )

        if run_demo:
            with st.spinner("Processing CCTV frames with ground-truth tracker..."):
                demo_path = "data/samples/demo_passenger_stream.mp4"
                if not os.path.exists(demo_path):
                    demo_path = VideoProcessor.generate_demo_video()

                out_path = "data/samples/demo_output_annotated.mp4"
                report = processor.process_video_file(
                    video_path=demo_path,
                    output_path=out_path,
                    max_frames=45,
                    frame_skip=frame_skip,
                    is_synthetic=True,
                )

            st.success(f"CCTV stream evaluation completed. Engine: {report.get('detection_engine', 'GROUND-TRUTH TRACKER')}")

            m1, m2, m3, m4, m5, m6 = st.columns(6)
            with m1:
                st.markdown(render_kpi_card("Frames Evaluated", f"{report.get('frames_processed', 0)}", f"Skip: 1/{frame_skip}", "accent"), unsafe_allow_html=True)
            with m2:
                st.markdown(render_kpi_card("Inference Rate", f"{report.get('average_fps', 0):.1f} FPS", "CPU-friendly", "nominal"), unsafe_allow_html=True)
            with m3:
                st.markdown(render_kpi_card("Unique Tracked", f"{report.get('unique_tracked_persons', 0)}", "Persistent IDs", "accent"), unsafe_allow_html=True)
            with m4:
                st.markdown(render_kpi_card("ROI Queue Zone", f"{report.get('roi_occupancy_count', 0)}", f"Queued: {report.get('queue_dwell_count', 0)}", "warning"), unsafe_allow_html=True)
            with m5:
                st.markdown(render_kpi_card("Inbound (IN)", f"{report.get('entry_count', 0)}", "Tripwire crosses", "nominal"), unsafe_allow_html=True)
            with m6:
                st.markdown(render_kpi_card("Outbound (OUT)", f"{report.get('exit_count', 0)}", "Tripwire crosses", "neutral"), unsafe_allow_html=True)

            st.write("")

            cap = cv2.VideoCapture(demo_path)
            ret, frame = cap.read()
            cap.release()
            if ret:
                annotated_frame, frame_stats = processor.process_image(frame, is_synthetic=True)
                c_orig, c_proc = st.columns(2)
                with c_orig:
                    st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption="Original Raw Concourse Frame", **get_widget_width_kw(st.image))
                with c_proc:
                    st.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), caption="Processed Frame (ROI Queue, Tripwire & Vectors)", **get_widget_width_kw(st.image))

                traj = frame_stats.get("trajectory_vectors", [])
                if traj:
                    st.markdown("#### Active Trajectory Vectors")
                    st.dataframe(pd.DataFrame(traj), **get_widget_width_kw(st.image), hide_index=True)

        st.markdown("</div>", unsafe_allow_html=True)

    elif "Realistic Transit" in source_type:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Realistic Transit Station CCTV Sample (Photo Demo)")
        st.caption("Demonstrates genuine neural passenger detection using YOLOv8 with OpenCV HOG fallback on photographic station imagery.")

        col_btn, col_badge = st.columns([1.2, 1.8])
        with col_btn:
            run_photo = st.button("Run Neural Detection on Station Sample", type="primary", **get_widget_width_kw(st.image))
        with col_badge:
            st.markdown(
                "<div style='background:#101B2B; border:1px solid #1E2C3D; border-left:3px solid #00A3FF; border-radius:4px; padding:6px 12px; font-size:11px; color:#A0B3C6;'>"
                "<strong>ACTIVE ENGINE:</strong> <span style='color:#00A3FF; font-family:monospace;'>YOLOV8 / OPENCV HOG NEURAL DETECTOR</span><br/>"
                "Genuine neural object detection pipeline executing on realistic CCTV concourse imagery."
                "</div>",
                unsafe_allow_html=True
            )

        sample_path = "data/samples/realistic_transit_sample.jpg"
        if not os.path.exists(sample_path):
            sample_path = VideoProcessor.generate_demo_video()

        img = cv2.imread(sample_path)
        if img is not None:
            if run_photo:
                with st.spinner("Executing neural passenger detection..."):
                    annotated_img, stats = processor.process_image(img, is_synthetic=False)

                c_orig, c_proc = st.columns(2)
                with c_orig:
                    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Original Station Concourse Frame", **get_widget_width_kw(st.image))
                with c_proc:
                    st.image(cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB), caption=f"Neural Detections: {stats['visible_count']} Detected | ROI: {stats.get('roi_occupancy_count', 0)}", **get_widget_width_kw(st.image))

                st.markdown(f"**Inference Latency:** `{stats['latency_ms']} ms` · **Detection Engine:** `{stats.get('detection_engine', 'NEURAL')}` · **Risk Level:** `{stats['risk_status']}`")
            else:
                st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Station CCTV Concourse Sample Frame", **get_widget_width_kw(st.image))

        st.markdown("</div>", unsafe_allow_html=True)

    elif "Upload" in source_type:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Upload Station Image or Video Clip")
        st.caption(f"Accepted formats: JPG, PNG, MP4. File size limit: {MAX_VIDEO_MB}MB for video, {MAX_IMAGE_MB}MB for images.")

        uploaded_file = st.file_uploader("Select CCTV media file:", type=["jpg", "jpeg", "png", "mp4"])
        if uploaded_file is not None:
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
                    with st.spinner("Executing passenger detection and ROI queue calculation..."):
                        annotated, stats = processor.process_image(image)

                    c_orig, c_proc = st.columns(2)
                    with c_orig:
                        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Original Frame", **get_widget_width_kw(st.image))
                    with c_proc:
                        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"Processed: {stats['visible_count']} Detected | ROI: {stats.get('roi_occupancy_count', 0)}", **get_widget_width_kw(st.image))

                    st.markdown(f"**Latency:** `{stats['latency_ms']} ms` · **ROI Queue:** `{stats.get('roi_occupancy_count', 0)} pax` · **Risk:** `{stats['risk_status']}` · **Backend:** `{stats['backend'].upper()}`")

            elif uploaded_file.name.lower().endswith(".mp4"):
                safe_name = os.path.basename(uploaded_file.name)
                save_path = os.path.join("data", "samples", "uploads", safe_name)
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                with open(save_path, "wb") as f:
                    f.write(file_bytes)

                with st.spinner("Processing video frames and computing travel vectors..."):
                    out_vid = os.path.join("data", "samples", "uploads", f"annotated_{safe_name}")
                    report = processor.process_video_file(save_path, output_path=out_vid, max_frames=50, frame_skip=frame_skip)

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
            c_orig, c_proc = st.columns(2)
            with c_orig:
                st.image(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB), caption="Original Capture", **get_widget_width_kw(st.image))
            with c_proc:
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Terminal Camera Passenger HUD", **get_widget_width_kw(st.image))
            st.markdown(f"**Detected Persons:** {stats['visible_count']} | **ROI Queue:** {stats.get('roi_occupancy_count', 0)} | **Inference Time:** {stats['latency_ms']} ms")
        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    from frontend.streamlit_app import run_app
    run_app(target_page="Computer Vision")
