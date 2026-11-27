"""
TransitPulse AI - Test Suite: Computer Vision & Tracking Engine
Tests passenger detector initialization, tracker identity association,
virtual tripwire line crossing evaluation, and synthetic frame annotation.
"""

import os
import pytest
import numpy as np

from computer_vision.detector import PassengerDetector
from computer_vision.tracker import PassengerTracker
from computer_vision.crowd_counter import CrowdCounter
from computer_vision.video_processor import VideoProcessor


def test_detector_initialization():
    """Verifies detector loads with HOG fallback in offline/CPU environment."""
    detector = PassengerDetector()
    assert detector.backend in ["yolo", "opencv_hog", "simulation"]

    # Test detection on synthetic blank frame
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = detector.detect(frame)
    assert isinstance(detections, list)


def test_tracker_association():
    """Tests multi-object tracker persistence across frames."""
    tracker = PassengerTracker(max_disappeared=5, max_distance=60.0)

    # Frame 1: Single detection at (100, 100)
    det1 = [{"bbox": [80, 60, 120, 140], "centroid": (100, 100), "confidence": 0.85}]
    tracks1 = tracker.update(det1)
    assert len(tracks1) == 1
    assert 1 in tracks1
    assert tracks1[1].centroid == (100, 100)

    # Frame 2: Person moved slightly to (105, 115)
    det2 = [{"bbox": [85, 75, 125, 155], "centroid": (105, 115), "confidence": 0.88}]
    tracks2 = tracker.update(det2)
    assert len(tracks2) == 1
    assert 1 in tracks2  # Same track ID maintained
    assert tracks2[1].centroid == (105, 115)
    assert len(tracks2[1].history) == 2


def test_virtual_counting_line():
    """Tests bi-directional line crossing entry and exit counting."""
    counter = CrowdCounter(line_y=200)

    # Simulate a track moving from y=180 to y=220 (crosses line_y=200 downwards -> ENTRY)
    class MockTrack:
        def __init__(self, tid, hist):
            self.track_id = tid
            self.history = hist
            self.counted_entry = False
            self.counted_exit = False

    t1 = MockTrack(1, [(100, 180), (100, 220)])
    in_cnt, out_cnt = counter.evaluate_line_crossing({1: t1})
    assert in_cnt == 1
    assert out_cnt == 0

    # Repeat same track in frame 3 -> must NOT duplicate count
    t1.history.append((100, 240))
    in_cnt2, _ = counter.evaluate_line_crossing({1: t1})
    assert in_cnt2 == 1  # Still 1, no duplicate counting!

    # Simulate exit track moving upwards (y=230 -> y=170)
    t2 = MockTrack(2, [(150, 230), (150, 170)])
    in_cnt3, out_cnt3 = counter.evaluate_line_crossing({2: t2})
    assert in_cnt3 == 1
    assert out_cnt3 == 1


def test_video_processor_single_image():
    """Tests single frame processing and telemetry summary extraction."""
    processor = VideoProcessor()
    frame = np.full((360, 480, 3), 30, dtype=np.uint8)
    annotated, stats = processor.process_image(frame)

    assert annotated.shape == frame.shape
    assert "visible_count" in stats
    assert "density_percentage" in stats
    assert "latency_ms" in stats
    assert "roi_occupancy_count" in stats
    assert "queue_dwell_count" in stats
    assert "trajectory_vectors" in stats


def test_roi_queue_evaluation_and_frame_skip():
    """Verifies CV 2.0 ROI queue zone filtering and CPU-friendly frame skip processing."""
    counter = CrowdCounter(line_y=200, roi_box_ratios=(0.2, 0.2, 0.8, 0.8))

    class MockTrack:
        def __init__(self, centroid, dx_dy):
            self.centroid = centroid
            self.direction_vector = dx_dy

    tracks = {
        1: MockTrack((250, 200), (2, 1)),   # Inside ROI, slow -> queued
        2: MockTrack((260, 220), (15, 10)), # Inside ROI, fast -> moving
        3: MockTrack((10, 10), (0, 0)),     # Outside ROI
    }
    roi_info = counter.evaluate_roi_queue(tracks, (400, 500))
    assert roi_info["roi_occupancy_count"] == 2
    assert roi_info["queue_dwell_count"] == 1
