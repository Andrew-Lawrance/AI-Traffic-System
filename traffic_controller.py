"""
Traffic Signal Controller
Manages signal timing across N lanes with priority queue and ambulance preemption.
"""

import time
import threading
import logging

logger = logging.getLogger(__name__)

MIN_GREEN        = 10
MAX_GREEN        = 90
DEFAULT_GREEN    = 20
YELLOW_DURATION  = 3
ALL_RED_DURATION = 2
AMBULANCE_GREEN  = 60

LOOP_INTERVAL    = 0.1
TICKS_PER_SECOND = 10   # loop runs 10 times per second


class TrafficController:
    def __init__(self, num_lanes, signal_timer, socketio=None):
        self.num_lanes    = num_lanes
        self.signal_timer = signal_timer
        self.socketio     = socketio

        self.signals        = {i: 'RED'       for i in range(1, num_lanes + 1)}
        self.time_left      = {i: 0           for i in range(1, num_lanes + 1)}
        self.phase_start    = {i: time.time() for i in range(1, num_lanes + 1)}
        self.phase_duration = {i: 0           for i in range(1, num_lanes + 1)}

        # Waiting time in actual seconds — increments every second a lane is RED
        self.waiting_secs   = {i: 0 for i in range(1, num_lanes + 1)}

        # Vehicle counts — updated every frame by update()
        self.counts         = {i: 0 for i in range(1, num_lanes + 1)}

        # Fairness: which lanes got green in this full cycle
        self.served_this_cycle = set()

        # Active state
        self.active_lane    = None
        self.phase          = 'WAITING'   # stays WAITING until first real detection
        self.cycle_lock     = threading.Lock()
        self.ambulance_lanes = set()

        # Empty lane cut: if active green lane is empty for N consecutive frames
        self.empty_streak   = {i: 0 for i in range(1, num_lanes + 1)}
        self.EMPTY_CUT_AFTER = 5

        # Tick counter for 1-second waiting_secs increment
        self._tick = 0

        # Flag: have we received at least one real vehicle detection?
        self._detections_received = False

        self.running = True
        self._ctrl_thread = threading.Thread(target=self._signal_loop, daemon=True)
        self._ctrl_thread.start()
        logger.info(f"TrafficController started — {num_lanes} lanes.")

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def update(self, cycle_data):
        """Called every processing frame with latest detection data."""
        with self.cycle_lock:
            for lane_id, data in cycle_data.items():
                count = data.get('count', 0)
                self.counts[lane_id] = count
                self.signal_timer.update_density(lane_id, data.get('density', 'LOW'), count)

                if count > 0:
                    self._detections_received = True

                # Track empty streak on the active green lane
                if lane_id == self.active_lane and self.phase == 'GREEN':
                    if count == 0:
                        self.empty_streak[lane_id] += 1
                    else:
                        self.empty_streak[lane_id] = 0

                    if self.empty_streak[lane_id] >= self.EMPTY_CUT_AFTER:
                        logger.info(f"Lane {lane_id} empty — cutting green early.")
                        self.empty_streak[lane_id] = 0
                        self._transition_to_yellow()
                else:
                    self.empty_streak[lane_id] = 0

                # Ambulance detection
                if data.get('ambulance') and lane_id not in self.ambulance_lanes:
                    self.ambulance_lanes.add(lane_id)
                    self._handle_ambulance(lane_id)
                elif not data.get('ambulance'):
                    self.ambulance_lanes.discard(lane_id)

        return self._get_state()

    def trigger_ambulance_priority(self, lane_id):
        with self.cycle_lock:
            self.ambulance_lanes.add(lane_id)
            self._handle_ambulance(lane_id)

    def manual_override(self, lane_id, signal, duration):
        with self.cycle_lock:
            self.signals[lane_id]   = signal
            self.time_left[lane_id] = duration
            if signal == 'GREEN':
                if self.active_lane and self.active_lane != lane_id:
                    self.signals[self.active_lane]   = 'RED'
                    self.time_left[self.active_lane] = 0
                self.active_lane             = lane_id
                self.phase                   = 'GREEN'
                self.phase_start[lane_id]    = time.time()
                self.phase_duration[lane_id] = duration
                self.waiting_secs[lane_id]   = 0
                self.served_this_cycle.add(lane_id)
            logger.info(f"Manual override: Lane {lane_id} → {signal} for {duration}s")

    def stop(self):
        self.running = False

    # ─────────────────────────────────────────────────────────────────────────
    # Signal loop — runs at 10Hz in background thread
    # ─────────────────────────────────────────────────────────────────────────

    def _signal_loop(self):
        while self.running:
            with self.cycle_lock:
                self._tick += 1

                # WAITING: hold until first real detection arrives
                if self.phase == 'WAITING':
                    if self._detections_received:
                        logger.info("First detection received — starting signal cycle.")
                        self._advance_lane()

                elif self.phase == 'GREEN':
                    elapsed   = time.time() - self.phase_start[self.active_lane]
                    remaining = self.phase_duration[self.active_lane] - elapsed
                    self.time_left[self.active_lane] = max(0, int(remaining))
                    if remaining <= 0:
                        self._transition_to_yellow()

                elif self.phase == 'YELLOW':
                    elapsed   = time.time() - self.phase_start[self.active_lane]
                    remaining = YELLOW_DURATION - elapsed
                    self.time_left[self.active_lane] = max(0, int(remaining))
                    if remaining <= 0:
                        self._transition_to_all_red()

                elif self.phase == 'ALL_RED':
                    ref     = self.active_lane if self.active_lane else 1
                    elapsed = time.time() - self.phase_start[ref]
                    if elapsed >= ALL_RED_DURATION:
                        self._advance_lane()

                # Set all non-active lanes to RED
                for lid in range(1, self.num_lanes + 1):
                    if lid != self.active_lane:
                        self.signals[lid] = 'RED'

                # Increment waiting_secs for RED lanes — once per second
                # Only after system has actually started (not during WAITING phase)
                if self.phase != 'WAITING' and self._tick % TICKS_PER_SECOND == 0:
                    for lid in range(1, self.num_lanes + 1):
                        if self.signals[lid] == 'RED':
                            self.waiting_secs[lid] += 1

            time.sleep(LOOP_INTERVAL)

    # ─────────────────────────────────────────────────────────────────────────
    # Phase transitions
    # ─────────────────────────────────────────────────────────────────────────

    def _transition_to_yellow(self):
        self.signals[self.active_lane]     = 'YELLOW'
        self.phase                         = 'YELLOW'
        self.phase_start[self.active_lane] = time.time()
        self.time_left[self.active_lane]   = YELLOW_DURATION
        logger.debug(f"Lane {self.active_lane}: GREEN → YELLOW")
        if self.socketio:
            self.socketio.emit('signal_change', {
                'lane': self.active_lane, 'signal': 'YELLOW'
            })

    def _transition_to_all_red(self):
        self.signals[self.active_lane]     = 'RED'
        self.time_left[self.active_lane]   = 0
        self.phase                         = 'ALL_RED'
        self.phase_start[self.active_lane] = time.time()
        logger.debug(f"Lane {self.active_lane}: YELLOW → ALL_RED")

    def _advance_lane(self):
        """
        Pick next lane using priority formula:
        priority = 0.3 * (count / max_count) + 0.7 * (wait_secs / max_wait)
        All non-empty lanes must be served once before any lane gets a second turn.
        """
        # Fairness reset: if all non-empty lanes served, start new cycle
        non_empty = {lid for lid in range(1, self.num_lanes + 1)
                     if self.counts.get(lid, 0) > 0}

        if non_empty and non_empty.issubset(self.served_this_cycle):
            logger.info("Full cycle complete — starting new cycle.")
            self.served_this_cycle.clear()

        # Ambulance takes absolute priority
        if self.ambulance_lanes:
            next_lane  = min(self.ambulance_lanes)
            green_time = AMBULANCE_GREEN
            logger.warning(f"Ambulance priority: Lane {next_lane}")

        else:
            next_lane = self._pick_by_priority()

            # All lanes empty — stay in ALL_RED and wait
            if next_lane is None:
                ref = self.active_lane if self.active_lane else 1
                self.phase            = 'ALL_RED'
                self.phase_start[ref] = time.time()
                logger.debug("All lanes empty — holding.")
                return

            green_time = self.signal_timer.compute_green_time(next_lane)

        # Give green to chosen lane
        self.active_lane             = next_lane
        self.phase_duration[next_lane] = green_time
        self.phase_start[next_lane]    = time.time()
        self.signals[next_lane]        = 'GREEN'
        self.phase                     = 'GREEN'
        self.empty_streak[next_lane]   = 0
        self.waiting_secs[next_lane]   = 0
        self.served_this_cycle.add(next_lane)

        logger.info(f"Lane {next_lane} GREEN for {green_time}s | "
                    f"vehicles={self.counts.get(next_lane, 0)} | "
                    f"waited={self.waiting_secs.get(next_lane, 0)}s")

        if self.socketio:
            self.socketio.emit('signal_change', {
                'lane': next_lane, 'signal': 'GREEN', 'duration': green_time
            })

    def _pick_by_priority(self):
        """
        Returns lane with highest priority score.
        priority = 0.3 * (count_norm) + 0.7 * (wait_norm)
        Considers only non-empty lanes.
        Prefers unserved lanes this cycle for fairness.
        Returns None if all lanes are empty.
        """
        non_empty = [lid for lid in range(1, self.num_lanes + 1)
                     if self.counts.get(lid, 0) > 0 and lid != self.active_lane]

        if not non_empty:
            return None

        # Prefer lanes not yet served this cycle
        unserved = [lid for lid in non_empty if lid not in self.served_this_cycle]
        pool     = unserved if unserved else non_empty

        max_count = max((self.counts.get(lid, 0)      for lid in pool), default=1) or 1
        max_wait  = max((self.waiting_secs.get(lid, 0) for lid in pool), default=1) or 1

        best_lane, best_score = None, -1.0
        for lid in pool:
            c_norm = self.counts.get(lid, 0)       / max_count
            w_norm = self.waiting_secs.get(lid, 0) / max_wait
            score  = 0.3 * c_norm + 0.7 * w_norm
            logger.debug(f"  Lane {lid}: count={self.counts[lid]} "
                         f"wait={self.waiting_secs[lid]}s score={score:.3f}")
            if score > best_score:
                best_score = score
                best_lane  = lid

        return best_lane

    def _handle_ambulance(self, lane_id):
        """Immediate preemption — gives green to ambulance lane instantly."""
        logger.warning(f"AMBULANCE PREEMPT → Lane {lane_id}")
        if self.active_lane and self.active_lane != lane_id:
            self.signals[self.active_lane]   = 'RED'
            self.time_left[self.active_lane] = 0
        self.active_lane             = lane_id
        self.phase_duration[lane_id] = AMBULANCE_GREEN
        self.phase_start[lane_id]    = time.time()
        self.signals[lane_id]        = 'GREEN'
        self.phase                   = 'GREEN'
        self.waiting_secs[lane_id]   = 0
        self.served_this_cycle.add(lane_id)
        if self.socketio:
            self.socketio.emit('signal_change', {
                'lane': lane_id, 'signal': 'GREEN',
                'duration': AMBULANCE_GREEN, 'reason': 'ambulance'
            })

    def _get_state(self):
        """Return signal state for all lanes including waiting_secs."""
        state = {}
        for lid in range(1, self.num_lanes + 1):
            state[lid] = {
                'signal':       self.signals[lid],
                'time_left':    self.time_left[lid],
                'waiting_time': self.waiting_secs[lid],
            }
        return state
