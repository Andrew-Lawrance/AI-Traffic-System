"""
Central Server Sync
Pushes real-time traffic data to:
  - State Traffic HQ REST API
  - Smart City Command Centre
  - Emergency Services API (ambulance events)
Supports batch sync every N seconds + immediate push for alerts.
"""

import requests
import json
import threading
import time
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class CentralServerSync:
    def __init__(self, hq_url=None, api_key=None, sync_interval=30, intersection_id='INT-001'):
        """
        hq_url          : Base URL of State Traffic HQ API
        api_key         : Auth token / API key
        sync_interval   : Seconds between batch sync (default 30)
        intersection_id : Unique ID for this intersection
        """
        self.hq_url = hq_url or 'http://localhost:8080'   # Replace with actual HQ URL
        self.api_key = api_key or 'YOUR_API_KEY'
        self.sync_interval = sync_interval
        self.intersection_id = intersection_id
        self.headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json',
            'X-Intersection-ID': self.intersection_id
        }
        self.pending_events = []
        self.lock = threading.Lock()
        self.running = True
        self._start_sync_thread()

    def _start_sync_thread(self):
        self._thread = threading.Thread(target=self._sync_loop, daemon=True)
        self._thread.start()

    def _sync_loop(self):
        while self.running:
            time.sleep(self.sync_interval)
            self._flush_batch()

    def _flush_batch(self):
        with self.lock:
            if not self.pending_events:
                return
            payload = {
                'intersection_id': self.intersection_id,
                'timestamp': datetime.now().isoformat(),
                'events': self.pending_events.copy()
            }
            self.pending_events.clear()

        try:
            resp = requests.post(
                f'{self.hq_url}/api/v1/traffic/batch',
                headers=self.headers,
                json=payload,
                timeout=10
            )
            if resp.status_code == 200:
                logger.info(f"Synced {len(payload['events'])} events to HQ.")
            else:
                logger.warning(f"HQ sync failed: {resp.status_code}")
        except requests.exceptions.RequestException as e:
            logger.warning(f"HQ sync error (network): {e}")

    def push_traffic_update(self, lane_stats):
        """Queue a traffic update event."""
        with self.lock:
            self.pending_events.append({
                'type': 'traffic_update',
                'timestamp': datetime.now().isoformat(),
                'lanes': {str(k): {
                    'count': v.get('count', 0),
                    'signal': v.get('signal', ''),
                    'density': v.get('density', ''),
                } for k, v in lane_stats.items()}
            })

    def push_ambulance_alert(self, lane_id, confidence):
        """Immediately push ambulance alert — no batching."""
        payload = {
            'intersection_id': self.intersection_id,
            'type': 'ambulance_alert',
            'lane': lane_id,
            'confidence': confidence,
            'timestamp': datetime.now().isoformat()
        }
        try:
            resp = requests.post(
                f'{self.hq_url}/api/v1/emergency/ambulance',
                headers=self.headers,
                json=payload,
                timeout=5
            )
            logger.info(f"Ambulance alert pushed to HQ: {resp.status_code}")
        except requests.exceptions.RequestException as e:
            logger.warning(f"Ambulance alert push failed: {e}")

    def push_incident(self, lane_id, incident_type, details=''):
        """Push a manual incident report."""
        payload = {
            'intersection_id': self.intersection_id,
            'type': 'incident',
            'lane': lane_id,
            'incident_type': incident_type,
            'details': details,
            'timestamp': datetime.now().isoformat()
        }
        try:
            requests.post(
                f'{self.hq_url}/api/v1/incidents',
                headers=self.headers,
                json=payload,
                timeout=5
            )
        except requests.exceptions.RequestException as e:
            logger.warning(f"Incident push failed: {e}")

    def stop(self):
        self.running = False
        self._flush_batch()
