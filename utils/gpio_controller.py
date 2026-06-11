"""
Hardware GPIO Signal Controller
Controls physical traffic signal hardware via Raspberry Pi GPIO.
Supports:
  - 3-colour LED signal per lane (Red / Yellow / Green)
  - Relay-based signal board control
  - Buzzer for pedestrian crossing alerts
  - Emergency strobe output for ambulance

Pin Layout (BCM mode) - customise for your wiring:
  Lane 1: Red=2,  Yellow=3,  Green=4
  Lane 2: Red=17, Yellow=27, Green=22
  Lane 3: Red=10, Yellow=9,  Green=11
  Lane 4: Red=0,  Yellow=5,  Green=6
  Buzzer: 13
  Emergency Strobe: 19

To use on Raspberry Pi:
    pip install RPi.GPIO
    controller = GPIOSignalController(num_lanes=4)
    controller.set_signal(lane_id=1, signal='GREEN')

If RPi.GPIO is not available (development/server), runs in SIMULATION mode.
"""

import logging
import time
import threading

logger = logging.getLogger(__name__)

# ─── Pin Map: {lane_id: {color: BCM_pin}} ─────────────────────────────────────
PIN_MAP = {
    1: {'RED': 2,  'YELLOW': 3,  'GREEN': 4},
    2: {'RED': 17, 'YELLOW': 27, 'GREEN': 22},
    3: {'RED': 10, 'YELLOW': 9,  'GREEN': 11},
    4: {'RED': 0,  'YELLOW': 5,  'GREEN': 6},
    5: {'RED': 13, 'YELLOW': 19, 'GREEN': 26},
    6: {'RED': 20, 'YELLOW': 21, 'GREEN': 16},
    7: {'RED': 12, 'YELLOW': 7,  'GREEN': 8},
    8: {'RED': 24, 'YELLOW': 25, 'GREEN': 23},
}

BUZZER_PIN = 13
STROBE_PIN = 19
SIMULATION = False  # Set True to force simulation mode


class GPIOSignalController:
    def __init__(self, num_lanes=4):
        self.num_lanes = num_lanes
        self.gpio_available = False
        self.GPIO = None
        self._setup_gpio()
        self.current_signals = {i: 'RED' for i in range(1, num_lanes + 1)}
        self._strobe_thread = None
        self._strobe_active = False

    def _setup_gpio(self):
        if SIMULATION:
            logger.info("GPIO: Simulation mode forced.")
            return
        try:
            import RPi.GPIO as GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)
            for lane_id, pins in PIN_MAP.items():
                for pin in pins.values():
                    GPIO.setup(pin, GPIO.OUT)
                    GPIO.output(pin, GPIO.LOW)
            GPIO.setup(BUZZER_PIN, GPIO.OUT)
            GPIO.output(BUZZER_PIN, GPIO.LOW)
            GPIO.setup(STROBE_PIN, GPIO.OUT)
            GPIO.output(STROBE_PIN, GPIO.LOW)
            self.GPIO = GPIO
            self.gpio_available = True
            logger.info(f"GPIO initialized for {len(PIN_MAP)} lanes.")
        except (ImportError, RuntimeError) as e:
            logger.warning(f"RPi.GPIO not available — running in simulation mode: {e}")

    def set_signal(self, lane_id, signal):
        """
        Set physical signal for a lane.
        signal: 'RED' | 'YELLOW' | 'GREEN'
        """
        self.current_signals[lane_id] = signal

        if not self.gpio_available:
            logger.debug(f"[SIM] Lane {lane_id} → {signal}")
            return

        if lane_id not in PIN_MAP:
            logger.warning(f"No pin mapping for lane {lane_id}")
            return

        GPIO = self.GPIO
        pins = PIN_MAP[lane_id]

        # Turn all off first
        for color, pin in pins.items():
            GPIO.output(pin, GPIO.LOW)

        # Turn on the correct one
        if signal in pins:
            GPIO.output(pins[signal], GPIO.HIGH)
            logger.debug(f"GPIO: Lane {lane_id} → {signal} (pin {pins[signal]})")

    def set_all_red(self):
        """Set all lanes to RED (emergency / startup state)."""
        for lane_id in range(1, self.num_lanes + 1):
            self.set_signal(lane_id, 'RED')
        logger.info("All lanes set to RED.")

    def ambulance_strobe(self, active=True):
        """Activate/deactivate emergency strobe light."""
        if active and not self._strobe_active:
            self._strobe_active = True
            self._strobe_thread = threading.Thread(target=self._run_strobe, daemon=True)
            self._strobe_thread.start()
        elif not active:
            self._strobe_active = False
            if self.gpio_available:
                self.GPIO.output(STROBE_PIN, self.GPIO.LOW)

    def _run_strobe(self):
        """Flash strobe at 2Hz while active."""
        while self._strobe_active:
            if self.gpio_available:
                self.GPIO.output(STROBE_PIN, self.GPIO.HIGH)
            time.sleep(0.25)
            if self.gpio_available:
                self.GPIO.output(STROBE_PIN, self.GPIO.LOW)
            time.sleep(0.25)

    def pedestrian_beep(self, lane_id, beeps=3):
        """Emit pedestrian crossing beep sequence."""
        def _beep():
            for _ in range(beeps):
                if self.gpio_available:
                    self.GPIO.output(BUZZER_PIN, self.GPIO.HIGH)
                time.sleep(0.2)
                if self.gpio_available:
                    self.GPIO.output(BUZZER_PIN, self.GPIO.LOW)
                time.sleep(0.2)
        threading.Thread(target=_beep, daemon=True).start()

    def cleanup(self):
        """Release GPIO on shutdown."""
        self._strobe_active = False
        if self.gpio_available:
            self.set_all_red()
            time.sleep(0.5)
            self.GPIO.cleanup()
            logger.info("GPIO cleaned up.")

    def get_status(self):
        return {
            'gpio_available': self.gpio_available,
            'mode': 'hardware' if self.gpio_available else 'simulation',
            'signals': self.current_signals
        }
