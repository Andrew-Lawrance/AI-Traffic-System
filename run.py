#!/usr/bin/env python3
"""
AI Traffic Management System — Startup Script
Government of India Smart City Initiative

Usage:
    python run.py                    # Default: port 5000
    python run.py --port 8080        # Custom port
    python run.py --host 0.0.0.0     # All interfaces (LAN accessible)
    python run.py --debug            # Debug mode
"""

import sys
import os
import argparse
import subprocess
import importlib

def check_dependencies():
    """Check all required packages are installed."""
    required = {
        'flask':         'flask',
        'flask_socketio':'flask-socketio',
        'cv2':           'opencv-python-headless',
        'ultralytics':   'ultralytics',
        'numpy':         'numpy',
    }
    missing = []
    for module, package in required.items():
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(package)

    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print(f"   Run: pip install {' '.join(missing)}\n")
        return False
    return True


def create_dirs():
    """Ensure all required directories exist."""
    for d in ['static/uploads', 'static/css', 'static/js', 'logs', 'data', 'models', 'utils']:
        os.makedirs(d, exist_ok=True)


def print_banner():
    print("""
╔══════════════════════════════════════════════════════════════╗
║        AI TRAFFIC MANAGEMENT SYSTEM                          ║
║        Government of India — Smart City Initiative           ║
╠══════════════════════════════════════════════════════════════╣
║  Features:                                                   ║
║  ✅ N-Lane YOLOv8 Real-Time Vehicle Detection                ║
║  ✅ Adaptive Signal Timing (Density + Time-of-Day)           ║
║  🚨 Ambulance Priority Preemption                            ║
║  📡 Live RTSP + File Feed Support                            ║
║  📊 Analytics Dashboard + CSV Export                         ║
║  🖥️  Flask Web Dashboard (SocketIO real-time)                ║
║  🔌 Raspberry Pi GPIO Signal Control (optional)              ║
╚══════════════════════════════════════════════════════════════╝
""")


def main():
    parser = argparse.ArgumentParser(description='AI Traffic Management System')
    parser.add_argument('--host', default='0.0.0.0', help='Host (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=5000, help='Port (default: 5000)')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    args = parser.parse_args()

    print_banner()

    print("🔍 Checking dependencies...")
    if not check_dependencies():
        sys.exit(1)
    print("✅ All dependencies found.\n")

    create_dirs()

    print(f"🚀 Starting ATMS on http://{args.host}:{args.port}")
    print(f"   Dashboard: http://localhost:{args.port}/dashboard")
    print(f"   API:       http://localhost:{args.port}/api/stats")
    print(f"   Press Ctrl+C to stop\n")

    # Import and run app
    from app import app, socketio
    socketio.run(
        app,
        host=args.host,
        port=args.port,
        debug=args.debug,
        use_reloader=False,
        allow_unsafe_werkzeug=True
    )


if __name__ == '__main__':
    main()
