"""
Signal Timer — computes adaptive green time per lane.
Uses user-configured min/max from setup form.
"""

import logging
from collections import deque
from datetime import datetime

logger = logging.getLogger(__name__)

YELLOW_DURATION  = 3
ALL_RED_DURATION = 2
SECONDS_PER_VEHICLE = 1.8

TIME_MULTIPLIERS = {
    (7,  10): 1.3,
    (12, 14): 1.1,
    (17, 21): 1.4,
    (22, 6):  0.7,
}


class SignalTimer:
    def __init__(self, num_lanes, min_green=10, max_green=90, history_size=10):
        # Use user-configured values — NOT hardcoded constants
        self.MIN_GREEN = min_green
        self.MAX_GREEN = max_green
        self.num_lanes = num_lanes
        self.density   = {i: 'LOW' for i in range(1, num_lanes + 1)}
        self.counts    = {i: 0     for i in range(1, num_lanes + 1)}
        self.history   = {i: deque(maxlen=history_size) for i in range(1, num_lanes + 1)}
        logger.info(f"SignalTimer: min={min_green}s  max={max_green}s")

    def update_density(self, lane_id, density, count):
        self.density[lane_id] = density
        self.counts[lane_id]  = count
        self.history[lane_id].append(count)

    def get_density_score(self, lane_id):
        scores = {'EMPTY': 0, 'LOW': 1, 'MEDIUM': 2, 'HIGH': 3, 'CRITICAL': 4}
        return scores.get(self.density.get(lane_id, 'LOW'), 1)

    def compute_green_time(self, lane_id):
        """
        Green time based on vehicle count + historical average.
        Clamped strictly to [MIN_GREEN, MAX_GREEN] from setup.
        """
        count = self.counts.get(lane_id, 0)

        # Count-based time
        count_time = count * SECONDS_PER_VEHICLE

        # Smooth with history
        hist = list(self.history[lane_id])
        if hist:
            avg   = sum(hist) / len(hist)
            count_time = 0.7 * count_time + 0.3 * (avg * SECONDS_PER_VEHICLE)

        # Time-of-day multiplier
        multiplier = self._get_time_multiplier()
        raw_time   = count_time * multiplier

        # Strictly clamp to user-configured min and max
        green_time = max(self.MIN_GREEN, min(self.MAX_GREEN, int(raw_time)))
        if green_time < self.MIN_GREEN:
            green_time = self.MIN_GREEN

        logger.debug(f"Lane {lane_id}: count={count} green={green_time}s (min={self.MIN_GREEN} max={self.MAX_GREEN})")
        return green_time

    def _get_time_multiplier(self):
        hour = datetime.now().hour
        for (start, end), mult in TIME_MULTIPLIERS.items():
            if start <= end:
                if start <= hour < end:
                    return mult
            else:
                if hour >= start or hour < end:
                    return mult
        return 1.0
