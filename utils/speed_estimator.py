"""
Speed Estimator
Estimates vehicle speed using:
  - Tracked centroid displacement across frames
  - Known pixel-to-meter ratio (calibrated per camera)
  - FPS from capture device

Usage:
    estimator = SpeedEstimator(fps=25, pixels_per_meter=10)
    speed = estimator.estimate(obj_id, current_centroid)
"""

import time
import logging
from collections import defaultdict, deque

logger = logging.getLogger(__name__)

# Default calibration: pixels per meter at typical Indian road camera mounting
DEFAULT_PIXELS_PER_METER = 12   # Calibrate per camera
DEFAULT_FPS = 25


class SpeedEstimator:
    def __init__(self, fps=DEFAULT_FPS, pixels_per_meter=DEFAULT_PIXELS_PER_METER, history_frames=10):
        self.fps = fps
        self.pixels_per_meter = pixels_per_meter
        self.history = defaultdict(lambda: deque(maxlen=history_frames))
        self.speeds = {}  # {obj_id: speed_kmh}

    def update(self, tracked_objects):
        """
        tracked_objects: dict {id: (cx, cy, class_name)} from VehicleTracker
        Returns: dict {id: speed_kmh}
        """
        results = {}
        for obj_id, data in tracked_objects.items():
            cx, cy = data[0], data[1]
            self.history[obj_id].append((cx, cy, time.time()))

            hist = self.history[obj_id]
            if len(hist) >= 2:
                dx = hist[-1][0] - hist[0][0]
                dy = hist[-1][1] - hist[0][1]
                pixel_dist = (dx**2 + dy**2) ** 0.5
                time_delta = hist[-1][2] - hist[0][2]
                if time_delta > 0:
                    meters_per_sec = (pixel_dist / self.pixels_per_meter) / time_delta
                    kmh = meters_per_sec * 3.6
                    results[obj_id] = round(kmh, 1)
                    self.speeds[obj_id] = round(kmh, 1)

        # Clean up ids no longer tracked
        old_ids = set(self.history.keys()) - set(tracked_objects.keys())
        for oid in old_ids:
            del self.history[oid]
            self.speeds.pop(oid, None)

        return results

    def get_average_speed(self):
        if not self.speeds:
            return 0.0
        return round(sum(self.speeds.values()) / len(self.speeds), 1)

    def flag_overspeeding(self, speed_limit_kmh=60):
        """Returns list of obj_ids exceeding speed limit."""
        return [oid for oid, spd in self.speeds.items() if spd > speed_limit_kmh]

    def calibrate(self, known_distance_pixels, known_distance_meters):
        self.pixels_per_meter = known_distance_pixels / known_distance_meters
        logger.info(f"Calibrated: {self.pixels_per_meter:.2f} px/m")
