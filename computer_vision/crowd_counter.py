"""
TransitPulse AI - Virtual Counting Line & Density Analyzer
Monitors virtual tripwires for passenger entry/exit flow and evaluates
crowd density within defined Regions of Interest (ROI).
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np


class CrowdCounter:
    """
    Manages bi-directional passenger counting lines and density estimation zones.
    Prevents duplicate counting by recording unique track IDs.
    """

    def __init__(
        self,
        line_y: Optional[int] = None,
        roi_polygon: Optional[List[Tuple[int, int]]] = None,
        direction_mode: str = "vertical"  # "vertical" (top-down / down-top) or "horizontal"
    ):
        self.line_y = line_y
        self.roi_polygon = roi_polygon
        self.direction_mode = direction_mode

        self.in_count = 0
        self.out_count = 0
        self.counted_in_ids = set()
        self.counted_out_ids = set()

    def set_line_position(self, frame_height: int, ratio: float = 0.5):
        """Sets horizontal counting line at specified height percentage."""
        self.line_y = int(frame_height * ratio)

    def evaluate_line_crossing(
        self,
        tracks: Dict[int, Any]
    ) -> Tuple[int, int]:
        """
        Detects track crossings across the virtual counting line.

        For a horizontal line at line_y:
        - Moving top-to-bottom (cy_prev < line_y and cy_curr >= line_y) -> ENTRY (IN)
        - Moving bottom-to-top (cy_prev > line_y and cy_curr <= line_y) -> EXIT (OUT)

        Returns:
            Tuple of (in_count, out_count)
        """
        if self.line_y is None:
            return (self.in_count, self.out_count)

        for track_id, track in tracks.items():
            if len(track.history) < 2:
                continue

            prev_pt = track.history[-2]
            curr_pt = track.history[-1]

            prev_y = prev_pt[1]
            curr_y = curr_pt[1]

            # Top to bottom crossing -> Entry
            if prev_y < self.line_y and curr_y >= self.line_y:
                if track_id not in self.counted_in_ids:
                    self.in_count += 1
                    self.counted_in_ids.add(track_id)
                    track.counted_entry = True

            # Bottom to top crossing -> Exit
            elif prev_y > self.line_y and curr_y <= self.line_y:
                if track_id not in self.counted_out_ids:
                    self.out_count += 1
                    self.counted_out_ids.add(track_id)
                    track.counted_exit = True

        return (self.in_count, self.out_count)

    def calculate_density(
        self,
        tracks: Dict[int, Any],
        frame_shape: Tuple[int, int],
        design_capacity: int = 50
    ) -> Dict[str, Any]:
        """
        Calculates occupancy and density level within current camera field of view.

        Returns:
            Dict containing current count, density percentage, and crowd status.
        """
        visible_count = len(tracks)
        density_pct = min(100.0, round((visible_count / max(1, design_capacity)) * 100.0, 1))

        if density_pct >= 85.0:
            status = "CRITICAL"
        elif density_pct >= 75.0:
            status = "HIGH"
        elif density_pct >= 60.0:
            status = "MODERATE"
        else:
            status = "NORMAL"

        return {
            "visible_count": visible_count,
            "design_capacity": design_capacity,
            "density_percentage": density_pct,
            "status": status,
            "in_count": self.in_count,
            "out_count": self.out_count,
            "net_flow": self.in_count - self.out_count
        }
