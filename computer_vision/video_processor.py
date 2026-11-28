"""
TransitPulse AI - Video & Media Stream Processor
Coordinates passenger detection, tracking, line counting, HUD rendering,
and telemetry extraction for uploaded transit videos and CCTV feeds.
"""

import os
import time
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import cv2

from computer_vision.detector import PassengerDetector
from computer_vision.tracker import PassengerTracker
from computer_vision.crowd_counter import CrowdCounter


class VideoProcessor:
    """
    End-to-end computer vision pipeline processor.
    Renders analytics overlays, computes performance metrics, and yields processed frames.
    """

    # Color palette (BGR for OpenCV)
    COLOR_CYAN = (235, 206, 135)
    COLOR_BLUE = (255, 128, 0)
    COLOR_GREEN = (100, 220, 50)
    COLOR_AMBER = (50, 180, 240)
    COLOR_RED = (60, 60, 240)
    COLOR_WHITE = (245, 245, 245)
    COLOR_DARK = (20, 20, 25)

    def __init__(
        self,
        confidence_threshold: float = 0.40,
        design_capacity: int = 50,
        counting_line_ratio: float = 0.55,
        roi_box_ratios: Tuple[float, float, float, float] = (0.15, 0.25, 0.85, 0.80),
    ):
        self.detector = PassengerDetector(confidence_threshold=confidence_threshold)
        self.tracker = PassengerTracker()
        self.counter = CrowdCounter(roi_box_ratios=roi_box_ratios)
        self.design_capacity = design_capacity
        self.counting_line_ratio = counting_line_ratio
        self.roi_box_ratios = roi_box_ratios

    def process_image(self, image: np.ndarray, is_synthetic: bool = False) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Processes a single still image.

        Returns:
            Tuple of (annotated_image, statistics_dict)
        """
        t0 = time.time()
        h, w = image.shape[:2]
        self.counter.set_line_position(h, self.counting_line_ratio)

        detections = self.detector.detect(image, is_synthetic=is_synthetic)
        tracks = self.tracker.update(detections)
        self.counter.evaluate_line_crossing(tracks)
        density_info = self.counter.calculate_density(tracks, (h, w), self.design_capacity)
        roi_info = self.counter.evaluate_roi_queue(tracks, (h, w))
        latency_ms = round((time.time() - t0) * 1000.0, 1)

        annotated = self._draw_overlay(
            frame=image.copy(),
            tracks=tracks,
            density_info=density_info,
            fps=round(1000.0 / max(1.0, latency_ms), 1),
            roi_info=roi_info,
        )

        trajectory_vectors = [
            {
                "track_id": tid,
                "centroid_x": tr.centroid[0],
                "centroid_y": tr.centroid[1],
                "dx": tr.direction_vector[0],
                "dy": tr.direction_vector[1],
            }
            for tid, tr in tracks.items()
        ]

        active_backend = "synthetic_sim_tracker" if is_synthetic else self.detector.backend
        active_engine = "SYNTHETIC SIMULATION CENTROID TRACKER" if is_synthetic else f"YOLOv8 NEURAL DETECTOR ({self.detector.backend.upper()})"

        stats = {
            "visible_count": len(tracks),
            "total_unique": self.tracker.total_unique_passengers,
            "in_count": self.counter.in_count,
            "out_count": self.counter.out_count,
            "density_percentage": density_info["density_percentage"],
            "risk_status": density_info["status"],
            "roi_occupancy_count": roi_info["roi_occupancy_count"],
            "queue_dwell_count": roi_info["queue_dwell_count"],
            "mean_displacement_px": roi_info["mean_displacement_px"],
            "trajectory_vectors": trajectory_vectors,
            "latency_ms": latency_ms,
            "detections": len(detections),
            "backend": active_backend,
            "detection_engine": active_engine,
        }
        return annotated, stats

    def process_video_file(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        max_frames: int = 300,
        frame_skip: int = 2,
        is_synthetic: bool = False,
    ) -> Dict[str, Any]:
        """
        Processes a video file and records statistics.

        Returns:
            Summary report dictionary.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {"error": f"Could not open video file: {video_path}"}

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_in_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self.counter.set_line_position(h, self.counting_line_ratio)

        writer = None
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps_in / frame_skip, (w, h))

        frame_idx = 0
        processed_count = 0
        t_start = time.time()
        peak_passengers = 0

        while cap.isOpened() and processed_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            if frame_idx % frame_skip != 0:
                continue

            t_frame = time.time()
            detections = self.detector.detect(frame, is_synthetic=is_synthetic)
            tracks = self.tracker.update(detections)
            self.counter.evaluate_line_crossing(tracks)
            density_info = self.counter.calculate_density(tracks, (h, w), self.design_capacity)
            roi_info = self.counter.evaluate_roi_queue(tracks, (h, w))
            peak_passengers = max(peak_passengers, len(tracks))

            current_fps = round(1.0 / max(0.001, time.time() - t_frame), 1)
            annotated = self._draw_overlay(frame, tracks, density_info, current_fps, roi_info=roi_info)

            if writer:
                writer.write(annotated)

            processed_count += 1

        cap.release()
        if writer:
            writer.release()

        total_time = max(0.001, time.time() - t_start)
        avg_fps = round(processed_count / total_time, 1)

        active_backend = "synthetic_sim_tracker" if is_synthetic else self.detector.backend
        active_engine = "SYNTHETIC SIMULATION GROUND-TRUTH TRACKER" if is_synthetic else f"YOLOv8 NEURAL DETECTOR ({self.detector.backend.upper()})"

        return {
            "frames_processed": processed_count,
            "total_video_frames": total_in_frames,
            "processing_time_sec": round(total_time, 2),
            "average_fps": avg_fps,
            "unique_tracked_persons": self.tracker.total_unique_passengers,
            "peak_visible_passengers": peak_passengers,
            "entry_count": self.counter.in_count,
            "exit_count": self.counter.out_count,
            "net_flow": self.counter.in_count - self.counter.out_count,
            "roi_occupancy_count": roi_info["roi_occupancy_count"] if processed_count > 0 else 0,
            "queue_dwell_count": roi_info["queue_dwell_count"] if processed_count > 0 else 0,
            "detection_backend": active_backend,
            "detection_engine": active_engine,
            "output_video_path": output_path
        }

    def _draw_overlay(
        self,
        frame: np.ndarray,
        tracks: Dict[int, Any],
        density_info: Dict[str, Any],
        fps: float,
        roi_info: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Renders bounding boxes, ROI queue zone, tracking paths, virtual line, and HUD metrics."""
        h, w = frame.shape[:2]
        line_y = self.counter.line_y

        # 0. Draw ROI Queue Tracking Zone
        if roi_info and "roi_pixel_box" in roi_info:
            rx1, ry1, rx2, ry2 = roi_info["roi_pixel_box"]
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), self.COLOR_AMBER, 1, cv2.LINE_AA)
            cv2.putText(
                frame,
                f"ROI QUEUE ZONE ({roi_info['roi_occupancy_count']} pax | {roi_info['queue_dwell_count']} queued)",
                (rx1 + 6, max(16, ry1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, self.COLOR_AMBER, 1, cv2.LINE_AA
            )

        # 1. Draw Virtual Counting Line
        if line_y is not None:
            cv2.line(frame, (0, line_y), (w, line_y), self.COLOR_CYAN, 2, cv2.LINE_AA)
            cv2.putText(
                frame, "ENTRY ZONE [IN] v", (15, line_y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.COLOR_CYAN, 1, cv2.LINE_AA
            )
            cv2.putText(
                frame, "^ EXIT ZONE [OUT]", (15, line_y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.COLOR_CYAN, 1, cv2.LINE_AA
            )

        # 2. Draw Tracked Passengers
        for tid, track in tracks.items():
            x1, y1, x2, y2 = track.bbox
            color = self.COLOR_GREEN
            if track.counted_entry:
                color = self.COLOR_CYAN
            elif track.counted_exit:
                color = self.COLOR_AMBER

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Draw track ID label
            label = f"ID: {tid}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 6, y1), color, -1)
            cv2.putText(
                frame, label, (x1 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.COLOR_DARK, 1, cv2.LINE_AA
            )

            # Draw movement trajectory trail
            if len(track.history) > 1:
                pts = np.array(track.history, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=1, lineType=cv2.LINE_AA)

        # 3. Heads-Up Display (HUD) Panel
        hud_h, hud_w = 75, 360
        sub_img = frame[10:10 + hud_h, 10:10 + hud_w]
        white_rect = np.full(sub_img.shape, 20, dtype=np.uint8)
        cv2.addWeighted(sub_img, 0.35, white_rect, 0.65, 0, sub_img)
        cv2.rectangle(frame, (10, 10), (10 + hud_w, 10 + hud_h), self.COLOR_CYAN, 1)

        # HUD Text
        status_color = self.COLOR_GREEN
        if density_info["status"] == "CRITICAL":
            status_color = self.COLOR_RED
        elif density_info["status"] in ("HIGH", "MODERATE"):
            status_color = self.COLOR_AMBER

        cv2.putText(
            frame, f"TRANSITPULSE CV | {density_info['status']}", (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2, cv2.LINE_AA
        )
        cv2.putText(
            frame,
            f"Visible: {density_info['visible_count']} | Cap: {density_info['density_percentage']}%",
            (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.COLOR_WHITE, 1, cv2.LINE_AA
        )
        cv2.putText(
            frame,
            f"IN: {density_info['in_count']} | OUT: {density_info['out_count']} | FPS: {fps}",
            (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.COLOR_WHITE, 1, cv2.LINE_AA
        )

        return frame

    @classmethod
    def generate_demo_video(cls, output_path: str = "data/samples/demo_passenger_stream.mp4", num_frames: int = 90):
        """Generates a synthetic transit video stream for instant demonstration."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        w, h = 640, 480
        fps = 20
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        # Simulated pedestrians with random speeds and start points
        rng = np.random.default_rng(42)
        pedestrians = []
        for i in range(12):
            pedestrians.append({
                "x": rng.integers(80, w - 80),
                "y": rng.integers(20, h - 100),
                "vx": rng.uniform(-1.5, 1.5),
                "vy": rng.choice([-3.0, 3.0]) + rng.uniform(-0.5, 0.5),
                "w": rng.integers(28, 42),
                "h": rng.integers(70, 95),
                "color": tuple(int(c) for c in (rng.integers(140, 240), rng.integers(140, 240), rng.integers(140, 240)))
            })

        for frame_idx in range(num_frames):
            # Station concourse background
            frame = np.full((h, w, 3), (35, 30, 25), dtype=np.uint8)

            # Draw concourse flooring grid
            for y_line in range(0, h, 60):
                cv2.line(frame, (0, y_line), (w, y_line), (48, 42, 38), 1)
            for x_line in range(0, w, 80):
                cv2.line(frame, (x_line, 0), (x_line, h), (48, 42, 38), 1)

            # Draw station platform edge line
            cv2.line(frame, (0, int(h * 0.55)), (w, int(h * 0.55)), (15, 160, 230), 2)

            # Move and render pedestrians
            for p in pedestrians:
                p["x"] += p["vx"]
                p["y"] += p["vy"]

                # Bounce or wrap
                if p["y"] > h - 40:
                    p["y"] = 30
                    p["x"] = rng.integers(80, w - 80)
                elif p["y"] < 20:
                    p["y"] = h - 50
                    p["x"] = rng.integers(80, w - 80)

                x = int(p["x"])
                y = int(p["y"])
                bw = int(p["w"])
                bh = int(p["h"])

                # Draw simplified person (head + torso)
                head_r = int(bw * 0.3)
                cv2.circle(frame, (x, y), head_r, (210, 190, 180), -1)
                cv2.rectangle(frame, (x - head_r, y + head_r), (x + head_r, y + bh), p["color"], -1)

            writer.write(frame)

        writer.release()
        return output_path
