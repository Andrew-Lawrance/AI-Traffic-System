"""
Wrong-Way / Contra-flow Vehicle Detection
Detects vehicles moving in the wrong direction using:
  - Centroid trajectory vector comparison
  - Expected flow direction per lane (configured at setup)
  - Triggers immediate alert + red signal for that lane
"""

import cv2
import numpy as np
import math
import logging
import time
from collections import defaultdict, deque

logger = logging.getLogger(__name__)


class WrongWayDetector:
    def __init__(self, alert_callback=None):
        """
        alert_callback: function(lane_id, obj_id, speed) called on wrong-way detection
        """
        # Expected direction per lane: angle in degrees (0=right, 90=up, 180=left, 270=down)
        # Configure based on your road layout
        self.expected_directions = {}  # {lane_id: angle_degrees}
        self.tolerance_degrees = 60    # ±60° tolerance
        self.track_history = defaultdict(lambda: deque(maxlen=20))
        self.alerts = {}               # {obj_id: alert_ts}
        self.alert_cooldown = 5.0      # seconds between repeat alerts
        self.alert_callback = alert_callback

    def set_expected_direction(self, lane_id, angle_degrees):
        """
        Set the expected travel direction for a lane.
        angle_degrees: 0=right(→), 90=up(↑), 180=left(←), 270=down(↓)
        """
        self.expected_directions[lane_id] = angle_degrees
        logger.info(f"Lane {lane_id} expected direction: {angle_degrees}°")

    def update(self, lane_id, tracked_objects):
        """
        tracked_objects: dict {id: (cx, cy, class_name)}
        Returns: list of wrong-way obj_ids
        """
        wrong_way = []
        expected = self.expected_directions.get(lane_id)

        for obj_id, data in tracked_objects.items():
            cx, cy = data[0], data[1]
            self.track_history[obj_id].append((cx, cy, time.time()))

            if expected is None:
                continue

            history = self.track_history[obj_id]
            if len(history) < 5:
                continue

            # Compute movement vector
            dx = history[-1][0] - history[0][0]
            dy = history[-1][1] - history[0][1]
            dist = math.sqrt(dx*dx + dy*dy)

            if dist < 15:  # Not moving enough to classify
                continue

            travel_angle = math.degrees(math.atan2(-dy, dx)) % 360

            # Check if direction is wrong
            diff = abs(travel_angle - expected) % 360
            if diff > 180:
                diff = 360 - diff

            if diff > (180 - self.tolerance_degrees):
                # Wrong way detected
                now = time.time()
                if now - self.alerts.get(obj_id, 0) > self.alert_cooldown:
                    self.alerts[obj_id] = now
                    wrong_way.append(obj_id)
                    logger.warning(f"⚠️ Wrong-way vehicle: Lane {lane_id}, ObjID {obj_id}, "
                                   f"angle={travel_angle:.0f}° expected={expected}°")
                    if self.alert_callback:
                        self.alert_callback(lane_id, obj_id, dist)

        return wrong_way

    def draw_trajectories(self, frame, tracked_objects, wrong_way_ids):
        """Draw movement arrows, highlight wrong-way vehicles in red."""
        for obj_id, data in tracked_objects.items():
            cx, cy = data[0], data[1]
            history = self.track_history.get(obj_id, deque())
            if len(history) < 2:
                continue

            color = (0, 0, 255) if obj_id in wrong_way_ids else (0, 255, 100)
            pts = [(int(p[0]), int(p[1])) for p in history]
            for i in range(1, len(pts)):
                cv2.line(frame, pts[i-1], pts[i], color, 2)

            # Arrow at current position
            if len(pts) >= 2:
                dx = pts[-1][0] - pts[-2][0]
                dy = pts[-1][1] - pts[-2][1]
                end = (cx + dx*3, cy + dy*3)
                cv2.arrowedLine(frame, (cx, cy), end, color, 2, tipLength=0.5)

            if obj_id in wrong_way_ids:
                cv2.putText(frame, '⚠ WRONG WAY', (cx - 40, cy - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        return frame

    def cleanup_lost_objects(self, active_ids):
        """Remove history for vehicles no longer tracked."""
        lost = set(self.track_history.keys()) - set(active_ids)
        for oid in lost:
            del self.track_history[oid]
