"""
TransitPulse AI - Page 5: AI Passenger Detection & Tracking (Computer Vision)
Provides uploaded video/image passenger detection, tracking, virtual tripwire counting,
and concourse density analytics with full offline fallback.
"""

import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from computer_vision.video_processor import VideoProcessor
from computer_vision.detector import PassengerDetector


def render_vision_detection_page():
    """Renders AI Passenger Detection & Tracking interface."""
    st.markdown("""
        <div style="margin-bottom: 18px;">
            <h2 style="margin: 0;">AI Passenger Detection & Computer Vision</h2>
            <p style="color: #91a6bf; font-size: 14px; margin-top: 4px;">
                Edge passenger detection, trajectory tracking, and bi-directional virtual tripwire flow analytics
            </p>
        </div>
    """, unsafe_allow_html=True)

    processor = VideoProcessor()

    # Source Selection
    st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
    source_type = st.radio(
        "Select Video / Telemetry Ingestion Source:",
        ["🎬 Sample Concourse CCTV Stream (Fast Demo)", "📁 Upload Image / Video File", "📷 Live Webcam Feed (Browser Support)"],
        horizontal=True
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if "Sample Concourse" in source_type:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Synthetic Station Concourse Video Feed")
        st.caption("Demonstrates person detection, continuous multi-object tracking, and virtual line crossing in an isolated environment.")

        col_btn, col_stats = st.columns([1, 2])
        with col_btn:
            run_demo = st.button("▶ Run Concourse Vision Pipeline", type="primary")

        if run_demo:
            with st.spinner("Processing CCTV stream with OpenCV/HOG Tracking Pipeline..."):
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

            st.success("CCTV stream processing completed!")

            # Metric cards
            m1, m2, m3, m4, m5 = st.columns(5)
            with m1:
                st.metric("Total Frames", report.get("frames_processed", 0))
            with m2:
                st.metric("Inference FPS", f"{report.get('average_fps', 0):.1f}")
            with m3:
                st.metric("Unique Passengers", report.get("unique_tracked_persons", 0))
            with m4:
                st.metric("Inbound (IN)", report.get("entry_count", 0))
            with m5:
                st.metric("Outbound (OUT)", report.get("exit_count", 0))

            # Sample Frame Preview
            cap = cv2.VideoCapture(demo_path)
            ret, frame = cap.read()
            cap.release()
            if ret:
                annotated_frame, frame_stats = processor.process_image(frame)
                st.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), caption="Processed CCTV Concourse Frame with Live HUD & Virtual Tripwire", use_column_width=True)

        st.markdown("</div>", unsafe_allow_html=True)

    elif "Upload Image" in source_type:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload station CCTV image or video clip (JPG, PNG, MP4):",
            type=["jpg", "jpeg", "png", "mp4"]
        )

        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)

            if uploaded_file.name.lower().endswith((".jpg", ".jpeg", ".png")):
                image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                if image is not None:
                    with st.spinner("Detecting passengers and estimating concourse density..."):
                        annotated, stats = processor.process_image(image)

                    st.markdown("### Detection Results & Telemetry")
                    col_img, col_data = st.columns([1.5, 1.0])
                    with col_img:
                        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Annotated Passenger Bounding Boxes & HUD", use_column_width=True)

                    with col_data:
                        st.markdown(f"""
                            <div class="metric-card" style="margin-bottom: 12px;">
                                <div class="metric-label">Detected Passengers</div>
                                <div class="metric-value">{stats['visible_count']}</div>
                                <div class="metric-note">Concourse Density: {stats['density_percentage']:.1f}%</div>
                            </div>
                        """, unsafe_allow_html=True)
                        st.markdown(f"**Inference Latency:** {stats['latency_ms']} ms")
                        st.markdown(f"**Risk Classification:** {stats['risk_status']}")
                        st.markdown(f"**Backend Engine:** {stats['backend'].upper()}")

            elif uploaded_file.name.lower().endswith(".mp4"):
                save_path = f"data/samples/uploads/{uploaded_file.name}"
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                with open(save_path, "wb") as f:
                    f.write(file_bytes)

                with st.spinner("Processing video frames and computing travel vectors..."):
                    out_vid = f"data/samples/uploads/annotated_{uploaded_file.name}"
                    report = processor.process_video_file(save_path, output_path=out_vid, max_frames=50)

                st.success(f"Video processed! Total unique passengers: {report.get('unique_tracked_persons', 0)}")
                st.json(report)

        st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.markdown("<div class='tp-section'>", unsafe_allow_html=True)
        st.markdown("### Web Camera Input")
        camera_img = st.camera_input("Capture frame from local terminal or webcam:")
        if camera_img:
            bytes_data = camera_img.getvalue()
            cv_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
            annotated, stats = processor.process_image(cv_img)
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Real-time Web Camera Passenger HUD", use_column_width=True)
            st.markdown(f"**Visible People Count:** {stats['visible_count']} | **Inference Time:** {stats['latency_ms']} ms")
        st.markdown("</div>", unsafe_allow_html=True)
