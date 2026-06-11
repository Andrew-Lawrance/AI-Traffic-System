"""
Number Plate OCR Module
Reads Indian vehicle number plates using EasyOCR / pytesseract.
Supports BH-series, state codes, and emergency vehicle plates.

Install: pip install easyocr pytesseract

Indian plate format examples:
  TN 09 AB 1234   (Tamil Nadu)
  MH 12 CD 5678   (Maharashtra)
  BH 01 AA 1234   (Bharat Series)
  POLICE / AMBULANCE special plates
"""

import cv2
import numpy as np
import re
import logging
import time

logger = logging.getLogger(__name__)

# Regex for Indian number plate formats
PLATE_PATTERN = re.compile(
    r'(BH|[A-Z]{2})\s*\d{2}\s*[A-Z]{0,2}\s*\d{4}',
    re.IGNORECASE
)
EMERGENCY_KEYWORDS = ['AMBULANCE', 'POLICE', 'FIRE', 'EMERGENCY', 'ARMY']


class NumberPlateOCR:
    def __init__(self, use_easyocr=True):
        self.use_easyocr = use_easyocr
        self.reader = None
        self._init_reader()
        self.plate_cache = {}   # {plate_text: last_seen_ts}

    def _init_reader(self):
        if self.use_easyocr:
            try:
                import easyocr
                self.reader = easyocr.Reader(['en'], gpu=False, verbose=False)
                logger.info("EasyOCR initialized for plate reading.")
                return
            except ImportError:
                logger.warning("easyocr not installed. Falling back to pytesseract.")

        try:
            import pytesseract
            self.tesseract = pytesseract
            logger.info("pytesseract initialized.")
        except ImportError:
            logger.warning("Neither easyocr nor pytesseract available. OCR disabled.")

    def detect_plate_region(self, frame):
        """
        Find license plate region in frame using contour detection.
        Returns: list of (x, y, w, h) bounding boxes
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        plate_candidates = []
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:20]:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.018 * peri, True)
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(approx)
                aspect = w / max(h, 1)
                # Indian plates: aspect ratio ~2:1 to ~5:1
                if 1.5 <= aspect <= 6.0 and 30 <= h <= 150:
                    plate_candidates.append((x, y, w, h))

        return plate_candidates[:5]

    def read_plate(self, frame, bbox=None):
        """
        Read number plate from frame or a specific bbox region.
        Returns: (plate_text, is_emergency, confidence)
        """
        if bbox:
            x, y, w, h = bbox
            roi = frame[y:y+h, x:x+w]
        else:
            # Try to find plate automatically
            candidates = self.detect_plate_region(frame)
            if not candidates:
                return None, False, 0.0
            x, y, w, h = candidates[0]
            roi = frame[y:y+h, x:x+w]

        if roi.size == 0:
            return None, False, 0.0

        # Preprocess for OCR
        processed = self._preprocess_for_ocr(roi)

        text, confidence = self._run_ocr(processed)
        if text is None:
            return None, False, 0.0

        # Clean text
        text_clean = re.sub(r'[^A-Z0-9 ]', '', text.upper().strip())

        # Check for emergency vehicle
        is_emergency = any(kw in text_clean for kw in EMERGENCY_KEYWORDS)

        # Cache
        self.plate_cache[text_clean] = time.time()

        return text_clean, is_emergency, confidence

    def _preprocess_for_ocr(self, roi):
        """Prepare plate crop for OCR."""
        # Resize to standard height
        scale = 60 / max(roi.shape[0], 1)
        roi = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        # Grayscale
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # Threshold (Otsu)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Denoise
        denoised = cv2.fastNlMeansDenoising(thresh, h=10)

        return denoised

    def _run_ocr(self, image):
        """Run OCR on preprocessed image."""
        if self.reader:   # EasyOCR
            try:
                results = self.reader.readtext(image, detail=1)
                if results:
                    best = max(results, key=lambda r: r[2])
                    return best[1], best[2]
            except Exception as e:
                logger.warning(f"EasyOCR error: {e}")

        elif hasattr(self, 'tesseract'):
            try:
                config = '--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 '
                text = self.tesseract.image_to_string(image, config=config).strip()
                return text, 0.8 if text else 0.0
            except Exception as e:
                logger.warning(f"Tesseract error: {e}")

        return None, 0.0

    def validate_indian_plate(self, text):
        """Validate against Indian plate format."""
        if not text:
            return False
        return bool(PLATE_PATTERN.search(text))

    def get_state_from_plate(self, plate_text):
        """Extract state from plate prefix."""
        STATE_CODES = {
            'TN': 'Tamil Nadu', 'MH': 'Maharashtra', 'DL': 'Delhi',
            'KA': 'Karnataka', 'KL': 'Kerala', 'AP': 'Andhra Pradesh',
            'TS': 'Telangana', 'GJ': 'Gujarat', 'RJ': 'Rajasthan',
            'UP': 'Uttar Pradesh', 'MP': 'Madhya Pradesh', 'WB': 'West Bengal',
            'BR': 'Bihar', 'HR': 'Haryana', 'PB': 'Punjab', 'BH': 'Bharat Series',
        }
        if plate_text and len(plate_text) >= 2:
            code = plate_text[:2].upper()
            return STATE_CODES.get(code, 'Unknown')
        return 'Unknown'
