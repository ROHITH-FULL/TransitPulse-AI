"""
TransitPulse AI - Multi-Object Passenger Tracker
Associates bounding boxes across frames to assign persistent tracking IDs,
maintain movement trajectories, and calculate passenger travel vectors.
"""

from collections import OrderedDict
from typing import Dict, List, Tuple, Any, Optional
import numpy as np


class TrackedPassenger:
    """Represents a tracked individual passenger trajectory."""

    def __init__(self, track_id: int, bbox: List[int], centroid: Tuple[int, int]):
        self.track_id = track_id
        self.bbox = bbox
        self.centroid = centroid
        self.history = [centroid]  # List of past centroids (cx, cy)
        self.disappeared = 0
        self.counted_entry = False
        self.counted_exit = False

    def update(self, bbox: List[int], centroid: Tuple[int, int]):
        """Updates location and history."""
        self.bbox = bbox
        self.centroid = centroid
        self.history.append(centroid)
        if len(self.history) > 30:
            self.history.pop(0)
        self.disappeared = 0

    @property
    def direction_vector(self) -> Tuple[int, int]:
        """Calculates net movement vector (dx, dy) over recent trajectory."""
        if len(self.history) < 2:
            return (0, 0)
        first = self.history[0]
        last = self.history[-1]
        return (last[0] - first[0], last[1] - first[1])


class PassengerTracker:
    """
    Centroid and IoU association multi-object tracker.
    Provides fast, deterministic, CPU-efficient tracking without heavy C++ runtime dependencies.
    """

    def __init__(self, max_disappeared: int = 25, max_distance: float = 75.0):
        self.next_id = 1
        self.tracks: Dict[int, TrackedPassenger] = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.total_unique_passengers = 0

    def register(self, bbox: List[int], centroid: Tuple[int, int]) -> int:
        """Registers new passenger track."""
        track_id = self.next_id
        self.tracks[track_id] = TrackedPassenger(track_id, bbox, centroid)
        self.next_id += 1
        self.total_unique_passengers += 1
        return track_id

    def deregister(self, track_id: int):
        """Removes expired track."""
        if track_id in self.tracks:
            del self.tracks[track_id]

    def update(self, detections: List[Dict[str, Any]]) -> Dict[int, TrackedPassenger]:
        """
        Updates tracks given detections in the current frame.

        Args:
            detections: List of dicts with 'bbox' and 'centroid'.

        Returns:
            Dict of active track_id -> TrackedPassenger
        """
        # If no detections in current frame
        if len(detections) == 0:
            for track_id in list(self.tracks.keys()):
                self.tracks[track_id].disappeared += 1
                if self.tracks[track_id].disappeared > self.max_disappeared:
                    self.deregister(track_id)
            return self.tracks

        # Extract current input centroids
        input_centroids = np.array([d["centroid"] for d in detections], dtype="int")
        input_bboxes = [d["bbox"] for d in detections]

        # If currently tracking no objects, register all detections
        if len(self.tracks) == 0:
            for i in range(len(detections)):
                self.register(input_bboxes[i], tuple(input_centroids[i]))
            return self.tracks

        # Match existing tracks to input centroids based on Euclidean distance
        track_ids = list(self.tracks.keys())
        track_centroids = np.array([self.tracks[tid].centroid for tid in track_ids], dtype="int")

        # Compute Euclidean distance matrix (tracks x inputs)
        D = np.linalg.norm(track_centroids[:, np.newaxis] - input_centroids, axis=2)

        # Greedy association by smallest distance
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        for (row, col) in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue

            # Check if distance exceeds threshold
            if D[row, col] > self.max_distance:
                continue

            track_id = track_ids[row]
            self.tracks[track_id].update(input_bboxes[col], tuple(input_centroids[col]))

            used_rows.add(row)
            used_cols.add(col)

        # Handle unmatched existing tracks
        unused_rows = set(range(len(track_ids))).difference(used_rows)
        for row in unused_rows:
            track_id = track_ids[row]
            self.tracks[track_id].disappeared += 1
            if self.tracks[track_id].disappeared > self.max_disappeared:
                self.deregister(track_id)

        # Handle unmatched new detections
        unused_cols = set(range(len(detections))).difference(used_cols)
        for col in unused_cols:
            self.register(input_bboxes[col], tuple(input_centroids[col]))

        return self.tracks
