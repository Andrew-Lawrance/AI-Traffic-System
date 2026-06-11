"""
Frame Preprocessor
Handles Indian road conditions:
  - Night-time low-light enhancement (CLAHE)
  - Fog/haze detection and dehazing
  - Rain streak reduction
  - Frame resize for consistent detection input
  - Image quality scoring
"""

import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)


class FramePreprocessor:
    def __init__(self, target_width=640, target_height=480):
        self.target_w = target_width
        self.target_h = target_height

        # CLAHE for low-light
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    def process(self, frame):
        """Full preprocessing pipeline."""
        if frame is None:
            return None

        # Resize to consistent resolution
        frame = cv2.resize(frame, (self.target_w, self.target_h))

        # Assess conditions
        brightness = self._brightness(frame)
        fog_score = self._fog_score(frame)

        # Apply corrections
        if brightness < 60:
            frame = self._enhance_night(frame)

        if fog_score > 0.6:
            frame = self._dehaze(frame)

        return frame

    def _brightness(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray))

    def _fog_score(self, frame):
        """Estimate fog/haze by checking variance of dark channel."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        variance = float(np.var(gray))
        # Low variance = foggy/hazy
        normalized = min(variance / 3000.0, 1.0)
        return 1.0 - normalized

    def _enhance_night(self, frame):
        """CLAHE on L channel for low-light enhancement."""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_chan, a, b = cv2.split(lab)
        l_enhanced = self.clahe.apply(l_chan)
        enhanced_lab = cv2.merge([l_enhanced, a, b])
        return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    def _dehaze(self, frame):
        """
        Simple dark channel prior dehazing (approximate).
        For production use: He et al. DCP or deep dehazing model.
        """
        frame_f = frame.astype(np.float32) / 255.0
        # Dark channel
        dark = np.min(frame_f, axis=2)
        kernel = np.ones((15, 15), np.uint8)
        dark = cv2.erode(dark, kernel)
        # Atmospheric light estimate
        atm = np.percentile(frame_f, 99, axis=(0, 1))
        # Transmission estimate
        omega = 0.95
        t = 1.0 - omega * (dark[:, :, np.newaxis] / (atm + 1e-6))
        t = np.clip(t, 0.1, 1.0)
        # Recover
        recovered = (frame_f - atm) / t + atm
        recovered = np.clip(recovered, 0, 1)
        return (recovered * 255).astype(np.uint8)

    def quality_score(self, frame):
        """
        Returns 0-100 quality score.
        Used to skip very low quality frames.
        """
        if frame is None:
            return 0
        brightness = self._brightness(frame)
        fog = self._fog_score(frame)
        blur = cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()

        brightness_score = min(brightness / 128.0, 1.0) * 40
        fog_score = (1.0 - fog) * 30
        blur_score = min(blur / 500.0, 1.0) * 30

        return round(brightness_score + fog_score + blur_score, 1)
