"""
Ambulance / Emergency Vehicle Detector
Multi-modal detection:
  1. Visual: YOLOv8 custom class OR color/shape heuristics (red cross, emergency livery)
  2. OPTIONAL: Sound-based siren detection hook (future hardware integration)
"""

import cv2
import numpy as np
from ultralytics import YOLO
import logging

logger = logging.getLogger(__name__)


class AmbulanceDetector:
    def __init__(self, model_path='yolov8n.pt', conf_threshold=0.45):
        """
        Uses base YOLOv8 + heuristic color detection for ambulance/emergency vehicles.
        For production: fine-tune on Indian ambulance dataset for best results.
        """
        try:
            self.model = YOLO(model_path)
        except Exception:
            self.model = YOLO('yolov8n.pt')

        self.conf_threshold = conf_threshold
        # COCO class IDs — ambulance is not in COCO by default,
        # we detect it via color heuristics + truck/car detections
        self.vehicle_classes = [2, 3, 5, 7]  # car, motorcycle, bus, truck
        logger.info("AmbulanceDetector ready.")

    def detect(self, frame):
        """
        Detect ambulance in frame.
        Returns: (detected: bool, confidence: float, annotated_frame)
        """
        if frame is None:
            return False, 0.0, frame

        # Method 1: YOLOv8 detection (catches trucks/cars near ambulance shapes)
        yolo_detected, yolo_conf, yolo_boxes = self._yolo_detect(frame)

        # Method 2: Color heuristics (white + red cross / blue strobe)
        color_detected, color_conf = self._color_heuristic(frame)

        # Method 3: Text detection heuristic (AMBULANCE text on vehicle)
        text_detected, text_conf = self._text_heuristic(frame)

        # Combine signals
        detected = color_detected or text_detected or yolo_detected
        confidence = max(yolo_conf, color_conf, text_conf)

        annotated = frame.copy()
        if detected:
            annotated = self._draw_alert(annotated, yolo_boxes, confidence)

        return detected, confidence, annotated

    def _yolo_detect(self, frame):
        """Basic YOLO vehicle detection as a starting point."""
        results = self.model(frame, conf=self.conf_threshold, classes=self.vehicle_classes, verbose=False)
        boxes = []
        max_conf = 0.0
        for result in results:
            if result.boxes:
                for box in result.boxes:
                    conf = float(box.conf[0])
                    max_conf = max(max_conf, conf)
                    boxes.append(map(int, box.xyxy[0]))
        # Pure YOLO alone doesn't know ambulance; return False here unless custom model
        return False, 0.0, boxes

    def _color_heuristic(self, frame):
        """
        Detect emergency vehicles by:
        - High white pixel ratio (ambulance body)
        - Presence of red cross OR blue/red strobe lights
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Detect white (ambulance body)
        lower_white = np.array([0, 0, 200])
        upper_white = np.array([180, 40, 255])
        white_mask = cv2.inRange(hsv, lower_white, upper_white)
        white_ratio = np.sum(white_mask > 0) / (frame.shape[0] * frame.shape[1])

        # Detect red (cross or siren)
        lower_red1 = np.array([0, 100, 100])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([160, 100, 100])
        upper_red2 = np.array([180, 255, 255])
        red_mask = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)
        red_ratio = np.sum(red_mask > 0) / (frame.shape[0] * frame.shape[1])

        # Detect blue strobe lights
        lower_blue = np.array([100, 150, 200])
        upper_blue = np.array([130, 255, 255])
        blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
        blue_ratio = np.sum(blue_mask > 0) / (frame.shape[0] * frame.shape[1])

        # Score
        score = 0.0
        if white_ratio > 0.15:
            score += 0.4
        if red_ratio > 0.03:
            score += 0.35
        if blue_ratio > 0.02:
            score += 0.35

        detected = score >= 0.5
        return detected, min(score, 0.95)

    def _text_heuristic(self, frame):
        """
        Detect 'AMBULANCE' text using simple template matching on brightness channels.
        For production, integrate pytesseract or easyocr.
        """
        # Placeholder: in production integrate:
        # import easyocr
        # reader = easyocr.Reader(['en'])
        # result = reader.readtext(frame)
        # for (bbox, text, prob) in result:
        #     if 'AMBULANCE' in text.upper() and prob > 0.5:
        #         return True, prob
        return False, 0.0

    def _draw_alert(self, frame, boxes, confidence):
        """Draw ambulance alert overlay."""
        h, w = frame.shape[:2]

        # Red border
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)

        # Alert text
        alert_text = f"AMBULANCE DETECTED ({confidence:.0%})"
        (tw, th), _ = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(frame, (0, 0), (tw + 20, th + 20), (0, 0, 200), -1)
        cv2.putText(frame, alert_text, (10, th + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        return frame
