"""
Centroid-based Vehicle Tracker
Assigns persistent IDs to vehicles across frames.
Used for:
  - Counting unique vehicles (not double-counting)
  - Speed estimation (future)
  - Wrong-way detection (future)
"""

import numpy as np
from collections import OrderedDict
import logging

logger = logging.getLogger(__name__)


class VehicleTracker:
    def __init__(self, max_disappeared=30, max_distance=80):
        """
        max_disappeared : frames before an object is deregistered
        max_distance    : max centroid distance to match across frames
        """
        self.next_id = 0
        self.objects = OrderedDict()       # {id: centroid (cx, cy)}
        self.disappeared = OrderedDict()   # {id: frame count}
        self.class_map = OrderedDict()     # {id: class_name}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid, class_name="vehicle"):
        self.objects[self.next_id] = centroid
        self.disappeared[self.next_id] = 0
        self.class_map[self.next_id] = class_name
        self.next_id += 1

    def deregister(self, obj_id):
        del self.objects[obj_id]
        del self.disappeared[obj_id]
        del self.class_map[obj_id]

    def update(self, detections):
        """
        detections: list of {'bbox': (x1,y1,x2,y2), 'class_name': str}
        Returns: dict {id: (cx, cy, class_name)}
        """
        # No detections — mark all as disappeared
        if len(detections) == 0:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)
            return self._build_result()

        # Compute input centroids
        input_centroids = []
        input_classes = []
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            input_centroids.append((cx, cy))
            input_classes.append(det.get('class_name', 'vehicle'))

        # No existing objects — register all
        if len(self.objects) == 0:
            for i, c in enumerate(input_centroids):
                self.register(c, input_classes[i])
            return self._build_result()

        # Match existing objects to new centroids
        obj_ids = list(self.objects.keys())
        obj_centroids = list(self.objects.values())

        D = self._distance_matrix(obj_centroids, input_centroids)

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if D[row, col] > self.max_distance:
                continue
            obj_id = obj_ids[row]
            self.objects[obj_id] = input_centroids[col]
            self.disappeared[obj_id] = 0
            used_rows.add(row)
            used_cols.add(col)

        # Unused existing → increment disappeared
        for row in range(len(obj_centroids)):
            if row not in used_rows:
                obj_id = obj_ids[row]
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)

        # Unused inputs → register new
        for col in range(len(input_centroids)):
            if col not in used_cols:
                self.register(input_centroids[col], input_classes[col])

        return self._build_result()

    def _distance_matrix(self, set_a, set_b):
        """Euclidean distance matrix between two sets of points."""
        a = np.array(set_a, dtype='float')
        b = np.array(set_b, dtype='float')
        D = np.linalg.norm(a[:, np.newaxis] - b[np.newaxis, :], axis=2)
        return D

    def _build_result(self):
        result = {}
        for obj_id, centroid in self.objects.items():
            result[obj_id] = (*centroid, self.class_map.get(obj_id, 'vehicle'))
        return result

    def count_unique(self):
        return self.next_id
