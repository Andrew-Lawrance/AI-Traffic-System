# 🚦 AI Traffic Management System
### Government of India — Smart City Initiative
---

## Features
- **N-Lane Support** (1–16 lanes) — fully configurable
- **YOLOv8 Real-Time Detection** — car, truck, bus, motorcycle, bicycle
- **Ambulance Priority Preemption** — multi-modal detection (visual + color heuristics)
- **Adaptive Signal Timing** — density-proportional, time-of-day adjusted
- **Live RTSP/Video Feed** — per lane CCTV streaming
- **Flask Dashboard** — real-time MJPEG video, signal state, charts
- **Manual Override** — per-lane signal control from dashboard
- **Analytics** — hourly trends, peak hours, CSV export
- **Event Logging** — all signal cycles, ambulance events, overrides

---

## System Architecture

```
Camera Feeds (N lanes)
       │
       ▼
VehicleDetector (YOLOv8)
AmbulanceDetector (YOLOv8 + color heuristics)
       │
       ▼
TrafficController ──► SignalTimer (adaptive timing)
       │
       ▼
Flask + SocketIO (Dashboard)
       │
       ▼
MJPEG Video Streams + Real-time JSON API
```

---

## Installation

### 1. Clone / create project folder
```bash
mkdir ai_traffic_system && cd ai_traffic_system
```

### 2. Create virtual environment
```bash
python3 -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```
> For GPU (recommended): install PyTorch with CUDA from https://pytorch.org/get-started

### 4. YOLOv8 model
YOLOv8 models download automatically on first run.
For best accuracy on Indian roads, fine-tune on a local dataset:
```bash
yolo train data=india_traffic.yaml model=yolov8s.pt epochs=100
```

---

## Running the System

```bash
python app.py
```
Open browser: **http://localhost:5000**

---

## Step-by-Step Usage

1. **Go to `/setup`** → Choose number of lanes
2. **Go to `/feed_config`** → Assign RTSP URL or video file per lane
3. **Go to `/dashboard`** → Click **Start AI System**
4. The system processes all lanes simultaneously, adapting signals in real time

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET    | `/api/stats` | Current signal state for all lanes |
| POST   | `/api/lane/<id>/override` | Manual signal override |
| POST   | `/api/ambulance_override/<id>` | Trigger ambulance priority |
| GET    | `/api/analytics` | Traffic analytics JSON |
| POST   | `/start_system` | Start AI processing |
| POST   | `/stop_system` | Stop AI processing |

---

## RTSP Camera Format (Indian CCTV)
```
rtsp://admin:password@192.168.1.100:554/stream1
rtsp://192.168.1.101:8554/live.sdp
http://192.168.1.102/video.mjpeg
```

---

## Advanced Add-ons (Future Scope)

| Feature | Implementation |
|---------|---------------|
| Speed Detection | YOLOv8 tracking + frame distance |
| Number Plate OCR | EasyOCR + tesseract |
| Wrong-way Detection | Direction vector tracking |
| Pedestrian Priority | YOLO person class + crosswalk ROI |
| Fog/Rain Adaptation | Image quality scoring |
| Central Server Sync | REST API to state traffic HQ |
| Hardware GPIO | Raspberry Pi signal control |
| Mobile Alert | SMS via Twilio for ambulance events |

---

## Deployment on Raspberry Pi / Edge Device
```bash
# Use YOLOv8 Nano + ONNX export for edge
yolo export model=yolov8n.pt format=onnx
# Or TensorRT for Jetson Nano
yolo export model=yolov8n.pt format=engine device=0
```

---

## License
Government of India — Smart City Mission
For official deployment only.
