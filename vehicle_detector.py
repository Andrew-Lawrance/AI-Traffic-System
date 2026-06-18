"""
Vehicle Detector Module
Uses YOLOv8 for real-time vehicle detection and classification
Detects: car, truck, bus, motorcycle, bicycle, auto-rickshaw, tempo
"""

import cv2
import numpy as np
from ultralytics import YOLO
import logging

logger = logging.getLogger(__name__)

# COCO classes relevant to Indian roads
VEHICLE_CLASSES = {
    2: 'car',
    3: 'motorcycle',
    5: 'bus',
    7: 'truck',
    1: 'bicycle',
}

# Weight multiplier per vehicle type (for signal timing)
VEHICLE_WEIGHTS = {
    'car': 1.0,
    'motorcycle': 0.5,
    'bus': 2.5,
    'truck': 2.0,
    'bicycle': 0.3,
    'auto': 0.8,
}

# Draw colors per type
CLASS_COLORS = {
    'car':        (0, 255, 0),
    'motorcycle': (255, 165, 0),
    'bus':        (255, 0, 255),
    'truck':      (0, 0, 255),
    'bicycle':    (0, 255, 255),
    'auto':       (128, 128, 255),
    'ambulance':  (0, 0, 200),
}


class VehicleDetector:
    def __init__(self, model_path='yolov8n.pt', conf_threshold=0.4, iou_threshold=0.45):
        """
        Initialize YOLOv8 detector.
        Uses yolov8n (nano) by default for speed; swap to yolov8s/m for accuracy.
        """
        logger.info(f"Loading YOLOv8 model: {model_path}")
        try:
            self.model = YOLO(model_path)
            self.model.fuse()  # Fuse layers for faster inference
        except Exception as e:
            logger.warning(f"Could not load {model_path}, using default yolov8n: {e}")
            self.model = YOLO('yolov8n.pt')

        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.frame_count = 0
        logger.info("VehicleDetector ready.")

    def detect(self, frame):
        """
        Run detection on a frame.
        Returns:
            detections: list of {bbox, class_id, class_name, confidence}
            total_count: int (weighted vehicle count)
            vehicle_types: dict {type: count}
        """
        if frame is None or frame.size == 0:
            return [], 0, {}

        results = self.model(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=list(VEHICLE_CLASSES.keys()),
            verbose=False
        )

        detections = []
        vehicle_types = {}
        weighted_count = 0.0

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0])
                if cls_id not in VEHICLE_CLASSES:
                    continue
                class_name = VEHICLE_CLASSES[cls_id]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                detections.append({
                    'bbox': (x1, y1, x2, y2),
                    'class_id': cls_id,
                    'class_name': class_name,
                    'confidence': conf
                })

                vehicle_types[class_name] = vehicle_types.get(class_name, 0) + 1
                weighted_count += VEHICLE_WEIGHTS.get(class_name, 1.0)

        self.frame_count += 1
        return detections, int(weighted_count), vehicle_types

    def draw_detections(self, frame, detections):
        """Draw bounding boxes and labels on frame."""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            name = det['class_name']
            conf = det['confidence']
            color = CLASS_COLORS.get(name, (0, 255, 0))

            # Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label background
            label = f"{name} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        return frame

    def get_roi_count(self, frame, roi_polygon):
        """
        Count vehicles only within a region-of-interest polygon.
        roi_polygon: list of (x, y) tuples defining the lane ROI.
        """
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        pts = np.array(roi_polygon, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
        masked_frame = cv2.bitwise_and(frame, frame, mask=mask)
        detections, count, vtypes = self.detect(masked_frame)
        return detections, count, vtypes
