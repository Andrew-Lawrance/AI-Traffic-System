"""
Traffic Logger
Logs per-vehicle details. Tracks full signal cycles for analytics.
"""

import csv
import os
import logging
import cv2
import numpy as np
from datetime import datetime
from collections import defaultdict

logger = logging.getLogger(__name__)

LOG_DIR     = 'logs'
VEHICLE_LOG = os.path.join(LOG_DIR, 'vehicle_log.csv')
CYCLE_LOG   = os.path.join(LOG_DIR, 'traffic_cycles.csv')

COLOR_RANGES = {
    'White':  ([0,   0,   200], [180, 40,  255]),
    'Black':  ([0,   0,   0  ], [180, 255, 50 ]),
    'Silver': ([0,   0,   150], [180, 30,  200]),
    'Red':    ([0,   100, 100], [10,  255, 255]),
    'Red2':   ([160, 100, 100], [180, 255, 255]),
    'Blue':   ([100, 100, 50 ], [130, 255, 255]),
    'Yellow': ([20,  100, 100], [35,  255, 255]),
    'Green':  ([40,  50,  50 ], [80,  255, 255]),
    'Orange': ([10,  100, 100], [20,  255, 255]),
    'Grey':   ([0,   0,   80 ], [180, 30,  180]),
}


def detect_dominant_color(crop):
    if crop is None or crop.size == 0:
        return 'Unknown'
    try:
        small = cv2.resize(crop, (64, 64))
        hsv   = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        total = small.shape[0] * small.shape[1]
        best_color, best_pct = 'Unknown', 0.0
        for color_name, (lower, upper) in COLOR_RANGES.items():
            mask = cv2.inRange(hsv, np.array(lower, dtype=np.uint8),
                               np.array(upper, dtype=np.uint8))
            pct  = np.sum(mask > 0) / total
            if pct > best_pct:
                best_pct, best_color = pct, color_name
        return 'Red' if best_color == 'Red2' else best_color
    except Exception:
        return 'Unknown'


class TrafficLogger:
    def __init__(self):
        os.makedirs(LOG_DIR, exist_ok=True)

        self._init_csv(VEHICLE_LOG, [
            'timestamp', 'date', 'time', 'lane', 'signal',
            'vehicle_type', 'vehicle_color', 'confidence', 'is_ambulance', 'density'
        ])
        self._init_csv(CYCLE_LOG, [
            'timestamp', 'lane', 'signal', 'vehicle_count', 'density', 'green_time'
        ])

        self.recent_vehicle_logs = []
        self.vehicle_type_counts = defaultdict(int)
        self.color_counts        = defaultdict(int)
        self.hourly_counts       = defaultdict(lambda: defaultdict(int))
        self.ambulance_count     = 0
        self.total_vehicles_seen = 0

        # Full cycle tracking
        # 1 cycle = every non-empty lane got green once
        self.full_cycle_count        = 0
        self._lanes_green_this_cycle = set()
        self._num_lanes              = 0
        # Track previous signal per lane to detect GREEN transitions
        self._prev_signal            = {}

        self._logged_obj_ids = set()

    def set_num_lanes(self, n):
        self._num_lanes = n

    def log_vehicle(self, frame, bbox, class_name, confidence,
                    lane_id, signal, density,
                    obj_id=None, plate=None, speed=None,
                    is_ambulance=False):

        # Dedup normal vehicles by obj_id
        if obj_id is not None and not is_ambulance:
            if obj_id in self._logged_obj_ids:
                return
            self._logged_obj_ids.add(obj_id)
            if len(self._logged_obj_ids) > 5000:
                self._logged_obj_ids = set(list(self._logged_obj_ids)[-2500:])

        # Color detection
        color = 'Unknown'
        if frame is not None and bbox is not None:
            try:
                x1, y1, x2, y2 = bbox
                h, w = frame.shape[:2]
                crop = frame[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
                color = detect_dominant_color(crop)
            except Exception:
                pass

        ts           = datetime.now()
        date_str     = ts.strftime('%Y-%m-%d')
        time_str     = ts.strftime('%H:%M:%S')
        display_type = 'Ambulance' if is_ambulance else class_name.capitalize()

        row = [
            ts.isoformat(), date_str, time_str,
            f'Lane {lane_id}', signal,
            display_type, color, f'{confidence:.2f}',
            'YES' if is_ambulance else 'NO',
            density
        ]
        with open(VEHICLE_LOG, 'a', newline='') as f:
            csv.writer(f).writerow(row)

        entry = {
            'timestamp':    ts.isoformat(),
            'date':         date_str,
            'time':         time_str,
            'type':         'vehicle',
            'lane':         f'Lane {lane_id}',   # always "Lane N" string
            'signal':       signal,
            'vehicle_type': display_type,
            'color':        color,
            'confidence':   f'{confidence:.0%}',
            'is_ambulance': is_ambulance,
            'density':      density,
        }
        self.recent_vehicle_logs.append(entry)
        if len(self.recent_vehicle_logs) > 2000:
            self.recent_vehicle_logs.pop(0)

        self.vehicle_type_counts[display_type] += 1
        self.color_counts[color]               += 1
        self.total_vehicles_seen               += 1
        self.hourly_counts[ts.hour][lane_id]   += 1
        if is_ambulance:
            self.ambulance_count += 1

    def log_cycle(self, lane_id, stats):
        """
        Track full signal cycles.
        Only counts a GREEN transition ONCE per lane per cycle
        (i.e. when signal changes from non-GREEN to GREEN).
        1 full cycle = all non-empty lanes got green at least once.
        """
        signal = stats.get('signal', '')

        # Detect transition to GREEN (not every frame, just the moment it turns green)
        prev = self._prev_signal.get(lane_id, 'RED')
        if signal == 'GREEN' and prev != 'GREEN' and self._num_lanes > 0:
            self._lanes_green_this_cycle.add(lane_id)
            # Check if all lanes completed a full cycle
            if len(self._lanes_green_this_cycle) >= self._num_lanes:
                self.full_cycle_count += 1
                self._lanes_green_this_cycle.clear()
                logger.info(f"Full cycle #{self.full_cycle_count} completed.")

        self._prev_signal[lane_id] = signal

        # Write to CSV
        ts  = datetime.now()
        row = [
            ts.isoformat(), lane_id, signal,
            stats.get('count', 0),
            stats.get('density', ''),
            stats.get('time_left', 0),
        ]
        with open(CYCLE_LOG, 'a', newline='') as f:
            csv.writer(f).writerow(row)

    def log_override(self, lane_id, signal, duration, operator='dashboard'):
        """Log override as a vehicle-log entry with type Override."""
        ts = datetime.now()
        entry = {
            'timestamp':    ts.isoformat(),
            'date':         ts.strftime('%Y-%m-%d'),
            'time':         ts.strftime('%H:%M:%S'),
            'type':         'vehicle',
            'lane':         f'Lane {lane_id}',
            'signal':       signal,
            'vehicle_type': 'Override',
            'color':        '—',
            'confidence':   '—',
            'is_ambulance': False,
            'density':      '—',
        }
        self.recent_vehicle_logs.append(entry)
        if len(self.recent_vehicle_logs) > 2000:
            self.recent_vehicle_logs.pop(0)

    def get_vehicle_logs(self, n=500, lane=None, vehicle_type=None):
        logs = list(reversed(self.recent_vehicle_logs[-n:]))
        if lane:
            # lane param can be int or string — normalise both sides to "Lane N"
            lane_str = f'Lane {lane}' if str(lane).isdigit() else str(lane)
            logs = [l for l in logs if str(l.get('lane', '')) == lane_str]
        if vehicle_type:
            logs = [l for l in logs
                    if l.get('vehicle_type', '').lower() == vehicle_type.lower()]
        return logs

    def get_analytics(self):
        peak_hour = max(
            self.hourly_counts,
            key=lambda h: sum(self.hourly_counts[h].values()),
            default=0
        )
        return {
            'total_cycles':        self.full_cycle_count,
            'total_vehicles_seen': self.total_vehicles_seen,
            'ambulance_events':    self.ambulance_count,
            'peak_hour':           peak_hour,
            'vehicle_type_counts': dict(self.vehicle_type_counts),
            'color_counts':        dict(self.color_counts),
            'hourly_counts':       {str(h): dict(v) for h, v in self.hourly_counts.items()},
        }

    def _init_csv(self, path, headers):
        if not os.path.exists(path):
            with open(path, 'w', newline='') as f:
                csv.writer(f).writerow(headers)