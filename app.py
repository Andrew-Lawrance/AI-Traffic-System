"""
Traffic Signal Controller - Flask Backend
"""

from flask import Flask, render_template, Response, request, jsonify, redirect, url_for
from flask_socketio import SocketIO, emit
import threading
import cv2
import time
import os
import logging
from datetime import datetime
from traffic_controller import TrafficController
from vehicle_detector import VehicleDetector
from ambulance_detector import AmbulanceDetector
from signal_timer import SignalTimer
from logger import TrafficLogger
from utils.preprocessor import FramePreprocessor

app = Flask(__name__)
app.config['SECRET_KEY'] = 'traffic-signal-2024'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Global state
traffic_controller = None
vehicle_detector   = None
ambulance_detector = None
signal_timer       = None
traffic_logger     = None
preprocessor       = FramePreprocessor()

lane_sources      = {}
lane_caps         = {}
lane_frames       = {}
lane_stats        = {}
system_running    = False
num_lanes         = 0
ambulance_override = {}

# Settings from setup form (user-defined)
cfg_min_green = 10
cfg_max_green = 90
cfg_model     = 'yolov8s.pt'

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return redirect(url_for('setup'))

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html', num_lanes=num_lanes, lanes=lane_stats)

@app.route('/setup', methods=['GET', 'POST'])
def setup():
    global num_lanes, traffic_controller, vehicle_detector, ambulance_detector
    global signal_timer, traffic_logger, cfg_min_green, cfg_max_green, cfg_model
    if request.method == 'POST':
        n             = int(request.form.get('num_lanes', 4))
        cfg_min_green = int(request.form.get('min_green', 10))
        cfg_max_green = int(request.form.get('max_green', 90))
        cfg_model     = request.form.get('model_variant', 'yolov8s.pt')
        num_lanes     = n

        vehicle_detector   = VehicleDetector(model_path=cfg_model)
        ambulance_detector = AmbulanceDetector()
        signal_timer       = SignalTimer(num_lanes=n,
                                         min_green=cfg_min_green,
                                         max_green=cfg_max_green)
        traffic_logger     = TrafficLogger()
        traffic_logger.set_num_lanes(n)
        traffic_controller = TrafficController(
            num_lanes=n,
            signal_timer=signal_timer,
            socketio=socketio
        )

        for i in range(1, n + 1):
            lane_stats[i] = {
                'count': 0, 'signal': 'RED', 'time_left': 0,
                'vehicle_types': {}, 'density': 'LOW',
                'ambulance': False, 'waiting_time': 0, 'source': None
            }
        socketio.emit('system_initialized', {'num_lanes': n})
        return redirect(url_for('feed_config'))
    return render_template('setup.html')

@app.route('/feed_config', methods=['GET', 'POST'])
def feed_config():
    global lane_sources
    if request.method == 'POST':
        sources = {}
        for i in range(1, num_lanes + 1):
            rtsp = request.form.get(f'rtsp_lane_{i}', '').strip()
            file_key = f'video_lane_{i}'
            if rtsp:
                sources[i] = rtsp
            elif file_key in request.files and request.files[file_key].filename:
                f = request.files[file_key]
                path = os.path.join(app.config['UPLOAD_FOLDER'], f'lane_{i}_{f.filename}')
                f.save(path)
                sources[i] = path
        lane_sources.update(sources)
        for lid, src in sources.items():
            lane_stats[lid]['source'] = src
        return redirect(url_for('dashboard'))
    return render_template('feed_config.html', num_lanes=num_lanes)

@app.route('/start_system', methods=['POST'])
def start_system():
    global system_running
    if not system_running and lane_sources:
        system_running = True
        t = threading.Thread(target=run_traffic_system, daemon=True)
        t.start()
        return jsonify({'status': 'started', 'lanes': num_lanes})
    return jsonify({'status': 'error', 'message': 'Already running or no sources configured'})

@app.route('/stop_system', methods=['POST'])
def stop_system():
    global system_running
    system_running = False
    for cap in lane_caps.values():
        try:
            cap.release()
        except Exception:
            pass
    lane_caps.clear()
    return jsonify({'status': 'stopped'})

@app.route('/restart_system', methods=['POST'])
def restart_system():
    """Stop everything and redirect to setup from scratch."""
    global system_running, lane_sources, lane_caps, lane_frames, lane_stats
    global traffic_controller, vehicle_detector, ambulance_detector
    global signal_timer, traffic_logger, num_lanes, ambulance_override

    system_running = False
    time.sleep(0.3)

    for cap in lane_caps.values():
        try:
            cap.release()
        except Exception:
            pass

    lane_caps.clear()
    lane_frames.clear()
    lane_stats.clear()
    lane_sources.clear()
    ambulance_override.clear()

    traffic_controller = None
    vehicle_detector   = None
    ambulance_detector = None
    signal_timer       = None
    traffic_logger     = None
    num_lanes          = 0

    return jsonify({'status': 'restarted'})

@app.route('/video_feed/<int:lane_id>')
def video_feed(lane_id):
    return Response(
        generate_frames(lane_id),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route('/api/stats')
def api_stats():
    return jsonify({
        'lanes': lane_stats,
        'system_running': system_running,
        'num_lanes': num_lanes,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/lane/<int:lane_id>/override', methods=['POST'])
def manual_override(lane_id):
    data     = request.get_json()
    signal   = data.get('signal', 'GREEN')
    duration = int(data.get('duration', 30))
    if traffic_controller:
        traffic_controller.manual_override(lane_id, signal, duration)
    if traffic_logger:
        traffic_logger.log_override(lane_id, signal, duration)
    socketio.emit('signal_change', {
        'lane': lane_id, 'signal': signal,
        'duration': duration, 'reason': 'manual_override'
    })
    return jsonify({'status': 'override_applied', 'lane': lane_id, 'signal': signal})

@app.route('/api/ambulance_override/<int:lane_id>', methods=['POST'])
def ambulance_manual(lane_id):
    if traffic_controller:
        traffic_controller.trigger_ambulance_priority(lane_id)
    if traffic_logger:
        # Log ambulance as a vehicle entry with type 'Ambulance'
        traffic_logger.log_vehicle(
            frame=None, bbox=None,
            class_name='ambulance',
            confidence=1.0,
            lane_id=lane_id,
            signal='GREEN',
            density='—',
            obj_id=None,
            plate='—',
            speed=None,
            is_ambulance=True
        )
    # Always emit regardless of logger state
    socketio.emit('ambulance_alert', {
        'lane': lane_id, 'confidence': 1.0,
        'timestamp': datetime.now().isoformat()
    })
    return jsonify({'status': 'ambulance_priority', 'lane': lane_id})





@app.route('/api/vehicle_logs')
def api_vehicle_logs():
    lane   = request.args.get('lane', type=int)
    vtype  = request.args.get('type', '')
    n      = request.args.get('n', 500, type=int)
    if traffic_logger:
        logs = traffic_logger.get_vehicle_logs(n=n, lane=lane,
                   vehicle_type=vtype if vtype else None)
    else:
        logs = []
    return jsonify({'logs': logs, 'total': len(logs)})

@app.route('/logs')
def logs():
    return render_template('logs.html')

@app.route('/analytics')
def analytics():
    stats = traffic_logger.get_analytics() if traffic_logger else {}
    return render_template('analytics.html', stats=stats)

@app.route('/api/analytics')
def api_analytics():
    if traffic_logger:
        return jsonify(traffic_logger.get_analytics())
    return jsonify({})


# ─── Core Processing Loop ────────────────────────────────────────────────────

def run_traffic_system():
    global system_running, lane_caps

    for lane_id, source in lane_sources.items():
        cap = cv2.VideoCapture(source)
        if cap.isOpened():
            lane_caps[lane_id] = cap
            logger.info(f"Lane {lane_id}: opened {source}")
        else:
            logger.error(f"Lane {lane_id}: cannot open {source}")

    while system_running:
        cycle_data = {}

        for lane_id, cap in list(lane_caps.items()):
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
            if not ret:
                continue

            frame      = preprocessor.process(frame)

            detections, counts, vehicle_types = vehicle_detector.detect(frame)
            annotated  = vehicle_detector.draw_detections(frame.copy(), detections)

            # Ambulance detection
            amb_detected, amb_confidence, amb_frame = ambulance_detector.detect(frame.copy())
            if amb_detected:
                if not ambulance_override.get(lane_id):
                    ambulance_override[lane_id] = True
                    traffic_controller.trigger_ambulance_priority(lane_id)
                    # Log ambulance as vehicle type
                    if traffic_logger:
                        traffic_logger.log_vehicle(
                            frame=frame, bbox=None,
                            class_name='ambulance',
                            confidence=float(amb_confidence),
                            lane_id=lane_id,
                            signal=lane_stats.get(lane_id, {}).get('signal', 'RED'),
                            density=classify_density(counts),
                            obj_id=None, plate='—', speed=None,
                            is_ambulance=True
                        )
                    socketio.emit('ambulance_alert', {
                        'lane': lane_id,
                        'confidence': float(amb_confidence),
                        'timestamp': datetime.now().isoformat()
                    })
                annotated = amb_frame
            else:
                ambulance_override[lane_id] = False

            density        = classify_density(counts)
            current_signal = lane_stats.get(lane_id, {}).get('signal', 'RED')

            # Per-vehicle logging (skip ambulance here — logged separately above)
            if traffic_logger and detections:
                for det in detections:
                    obj_id = (lane_id * 10000) + hash(str(det['bbox'])) % 10000
                    traffic_logger.log_vehicle(
                        frame=frame, bbox=det['bbox'],
                        class_name=det['class_name'],
                        confidence=det['confidence'],
                        lane_id=lane_id, signal=current_signal,
                        density=density, obj_id=obj_id,
                        plate=None, speed=None, is_ambulance=False
                    )

            lane_frames[lane_id] = annotated
            cycle_data[lane_id]  = {
                'count': counts, 'vehicle_types': vehicle_types,
                'density': density, 'ambulance': amb_detected
            }

        if cycle_data and traffic_controller:
            signal_updates = traffic_controller.update(cycle_data)
            for lane_id, update in signal_updates.items():
                lane_stats[lane_id].update({
                    **cycle_data.get(lane_id, {}),
                    'signal':       update['signal'],
                    'time_left':    update['time_left'],
                    'waiting_time': update.get('waiting_time', 0),
                    'source':       lane_sources.get(lane_id, '')
                })
                if traffic_logger:
                    traffic_logger.log_cycle(lane_id, lane_stats[lane_id])

            socketio.emit('traffic_update', {
                'lanes': {str(k): v for k, v in lane_stats.items()},
                'timestamp': datetime.now().isoformat()
            })

        time.sleep(0.05)

    logger.info("System stopped.")


def generate_frames(lane_id):
    while True:
        frame = lane_frames.get(lane_id)
        if frame is not None:
            stats      = lane_stats.get(lane_id, {})
            frame_copy = frame.copy()
            overlay_signal_hud(frame_copy, lane_id, stats)
            _, buffer = cv2.imencode('.jpg', frame_copy, [cv2.IMWRITE_JPEG_QUALITY, 80])
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' +
                   buffer.tobytes() + b'\r\n')
        else:
            placeholder = create_placeholder(lane_id)
            _, buffer   = cv2.imencode('.jpg', placeholder)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' +
                   buffer.tobytes() + b'\r\n')
        time.sleep(0.05)


def overlay_signal_hud(frame, lane_id, stats):
    import numpy as np
    h, w      = frame.shape[:2]
    signal    = stats.get('signal', 'RED')
    time_left = stats.get('time_left', 0)
    count     = stats.get('count', 0)
    wait      = stats.get('waiting_time', 0)
    amb       = stats.get('ambulance', False)
    colors    = {'GREEN': (0, 200, 0), 'RED': (0, 0, 220), 'YELLOW': (0, 200, 220)}
    clr       = colors.get(signal, (128, 128, 128))
    overlay   = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 65), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    cv2.circle(frame, (38, 32), 20, clr, -1)
    cv2.circle(frame, (38, 32), 20, (255, 255, 255), 2)
    cv2.putText(frame, f"Lane {lane_id}  {signal}  {time_left}s",
                (70, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Vehicles: {count}   Wait: {wait}s",
                (70, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    if amb:
        cv2.rectangle(frame, (0, h - 45), (w, h), (0, 0, 180), -1)
        cv2.putText(frame, "AMBULANCE PRIORITY ACTIVE",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def create_placeholder(lane_id):
    import numpy as np
    frame = np.zeros((480, 640, 3), dtype='uint8')
    cv2.putText(frame, f"Lane {lane_id} — No feed",
                (80, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 80, 80), 2)
    return frame


def classify_density(count):
    if count == 0:   return 'EMPTY'
    elif count <= 5:  return 'LOW'
    elif count <= 15: return 'MEDIUM'
    elif count <= 30: return 'HIGH'
    else:             return 'CRITICAL'


@socketio.on('connect')
def handle_connect():
    emit('system_state', {
        'running': system_running,
        'num_lanes': num_lanes,
        'lanes': {str(k): v for k, v in lane_stats.items()}
    })

@socketio.on('request_stats')
def handle_stats_request():
    emit('traffic_update', {
        'lanes': {str(k): v for k, v in lane_stats.items()},
        'timestamp': datetime.now().isoformat()
    })


if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    socketio.run(app, host='0.0.0.0', port=5000, debug=False, use_reloader=False)
