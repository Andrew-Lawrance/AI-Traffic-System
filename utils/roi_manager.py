"""
ROI Manager — Region of Interest per Lane
Allows defining polygonal lane boundaries so detection only 
counts vehicles inside the lane, not adjacent lanes.
Saves/loads ROI configs from JSON.
"""

import cv2
import numpy as np
import json
import os
import logging

logger = logging.getLogger(__name__)

ROI_CONFIG_PATH = 'data/roi_config.json'


class ROIManager:
    def __init__(self):
        self.rois = {}   # {lane_id: [(x,y), ...]}
        self._load()

    def set_roi(self, lane_id, polygon_points):
        """
        polygon_points: list of (x, y) tuples
        """
        self.rois[lane_id] = polygon_points
        self._save()
        logger.info(f"ROI set for lane {lane_id}: {polygon_points}")

    def get_roi(self, lane_id):
        return self.rois.get(lane_id, None)

    def apply_mask(self, frame, lane_id):
        """
        Returns masked frame where only the ROI polygon is visible.
        If no ROI defined, returns original frame.
        """
        roi = self.get_roi(lane_id)
        if roi is None:
            return frame
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        pts = np.array(roi, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
        return cv2.bitwise_and(frame, frame, mask=mask)

    def draw_roi(self, frame, lane_id, color=(0, 200, 255)):
        """Draw the ROI polygon border on the frame."""
        roi = self.get_roi(lane_id)
        if roi is None:
            return frame
        pts = np.array(roi, dtype=np.int32)
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
        return frame

    def is_point_inside(self, lane_id, point):
        """Check if a point (cx, cy) is inside the lane's ROI."""
        roi = self.get_roi(lane_id)
        if roi is None:
            return True   # No ROI = accept all
        pts = np.array(roi, dtype=np.int32)
        result = cv2.pointPolygonTest(pts, point, False)
        return result >= 0

    def generate_default_roi(self, frame_width, frame_height, lane_id, num_lanes):
        """
        Auto-generate a default horizontal strip ROI for lane_id out of num_lanes.
        Splits frame into equal vertical strips.
        """
        strip_w = frame_width // num_lanes
        x1 = (lane_id - 1) * strip_w
        x2 = x1 + strip_w
        y1, y2 = 0, frame_height
        roi = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        self.set_roi(lane_id, roi)
        return roi

    def _save(self):
        os.makedirs('data', exist_ok=True)
        with open(ROI_CONFIG_PATH, 'w') as f:
            json.dump({str(k): v for k, v in self.rois.items()}, f, indent=2)

    def _load(self):
        if os.path.exists(ROI_CONFIG_PATH):
            try:
                with open(ROI_CONFIG_PATH) as f:
                    raw = json.load(f)
                    self.rois = {int(k): [tuple(p) for p in v] for k, v in raw.items()}
                logger.info(f"ROI config loaded: {len(self.rois)} lanes")
            except Exception as e:
                logger.warning(f"ROI config load failed: {e}")
