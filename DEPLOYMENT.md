# 🚦 ATMS Deployment Guide
## Government of India — Smart City Traffic Management

---

## Hardware Requirements

### Minimum (Software/Testing)
| Component | Spec |
|-----------|------|
| CPU | Intel i5 / AMD Ryzen 5 or better |
| RAM | 8 GB minimum, 16 GB recommended |
| GPU | NVIDIA GTX 1060 or better (for YOLOv8) |
| OS | Ubuntu 20.04 LTS / Windows 10 |
| Python | 3.9 or newer |

### Recommended (Production, Edge Deployment)
| Component | Spec |
|-----------|------|
| Edge Device | NVIDIA Jetson Orin Nano / Jetson AGX |
| OR | Raspberry Pi 5 + Coral USB Accelerator |
| OR | Intel NUC with iGPU |
| Cameras | IP CCTV cameras with RTSP support (1080p) |
| Network | LAN or 4G/5G router for remote access |
| Signal Board | Relay module (4/8/16 channel) |
| Power | UPS with minimum 2-hour backup |

---

## Quick Installation

```bash
# 1. Clone/copy project
cd /opt
sudo mkdir ai_traffic_system && sudo chown $USER: ai_traffic_system
cp -r /path/to/ai_traffic_system/* /opt/ai_traffic_system/

# 2. Create virtualenv
cd /opt/ai_traffic_system
python3 -m venv venv
source venv/bin/activate

# 3. Install packages
pip install --upgrade pip
pip install -r requirements.txt

# 4. For GPU acceleration (CUDA)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 5. For Jetson Nano/Orin
# Follow: https://docs.ultralytics.com/guides/nvidia-jetson/

# 6. Run
python run.py
```

---

## Raspberry Pi Signal Hardware Wiring

```
Raspberry Pi GPIO (BCM numbering)
                    ┌─────────────────────┐
                    │  Raspberry Pi 4/5   │
                    │                     │
Lane 1 RED    ←──── │ GPIO 2  (Pin 3)     │
Lane 1 YELLOW ←──── │ GPIO 3  (Pin 5)     │
Lane 1 GREEN  ←──── │ GPIO 4  (Pin 7)     │
                    │                     │
Lane 2 RED    ←──── │ GPIO 17 (Pin 11)    │
Lane 2 YELLOW ←──── │ GPIO 27 (Pin 13)    │
Lane 2 GREEN  ←──── │ GPIO 22 (Pin 15)    │
                    │                     │
Lane 3 RED    ←──── │ GPIO 10 (Pin 19)    │
Lane 3 YELLOW ←──── │ GPIO 9  (Pin 21)    │
Lane 3 GREEN  ←──── │ GPIO 11 (Pin 23)    │
                    │                     │
Lane 4 RED    ←──── │ GPIO 0  (Pin 27)    │
Lane 4 YELLOW ←──── │ GPIO 5  (Pin 29)    │
Lane 4 GREEN  ←──── │ GPIO 6  (Pin 31)    │
                    │                     │
Buzzer        ←──── │ GPIO 13 (Pin 33)    │
Amb Strobe    ←──── │ GPIO 19 (Pin 35)    │
GND           ←──── │ GND     (Pin 6)     │
3.3V / 5V     ←──── │ 3V3     (Pin 1)     │
                    └─────────────────────┘

Connect each GPIO → Relay IN pin → Signal Light
Use optocoupler relay module for safety isolation.
```

---

## RTSP Camera Setup (Indian CCTV brands)

```bash
# Hikvision
rtsp://admin:PASSWORD@CAMERA_IP:554/Streaming/Channels/101

# Dahua
rtsp://admin:PASSWORD@CAMERA_IP:554/cam/realmonitor?channel=1&subtype=0

# CP Plus (common in India)
rtsp://admin:PASSWORD@CAMERA_IP:554/stream1

# Generic ONVIF
rtsp://CAMERA_IP:8554/live.sdp

# Test with VLC first:
vlc rtsp://admin:password@192.168.1.100:554/stream1
```

---

## Production Deployment (systemd)

```bash
# Copy service file
sudo cp atms.service /etc/systemd/system/

# Edit WorkingDirectory and User in the service file
sudo nano /etc/systemd/system/atms.service

# Enable and start
sudo systemctl daemon-reload
sudo systemctl enable atms
sudo systemctl start atms

# Check logs
sudo journalctl -u atms -f
```

---

## Firewall Configuration

```bash
# Allow dashboard port
sudo ufw allow 5000/tcp

# Allow from LAN only (recommended for government deployment)
sudo ufw allow from 192.168.1.0/24 to any port 5000
```

---

## YOLOv8 Custom Training (for Indian Road Conditions)

```bash
# Prepare dataset in YOLO format
# data/
#   images/train/  images/val/
#   labels/train/  labels/val/
# india_traffic.yaml

# Train
yolo train \
  data=india_traffic.yaml \
  model=yolov8s.pt \
  epochs=100 \
  imgsz=640 \
  batch=16 \
  device=0 \
  name=india_traffic_v1

# Export for edge (ONNX / TensorRT)
yolo export model=runs/detect/india_traffic_v1/weights/best.pt format=onnx
yolo export model=best.pt format=engine device=0  # TensorRT (Jetson)
```

Recommended free datasets for Indian roads:
- **IDD (India Driving Dataset)**: https://idd.insaan.iiit.ac.in
- **BITS Pilani Road Dataset**
- Custom labelling with **LabelImg** or **Roboflow**

---

## Security Checklist for Government Deployment

- [ ] Change Flask SECRET_KEY in app.py
- [ ] Enable HTTPS (use nginx reverse proxy + Let's Encrypt)
- [ ] Set up basic auth or OAuth2 for dashboard access
- [ ] Configure firewall (ufw) — allow only known IPs
- [ ] Enable audit logging for all manual overrides
- [ ] Disable debug mode in production
- [ ] Set up automated backups of `/logs` and `/data`
- [ ] Configure fail2ban for SSH protection
- [ ] Enable disk encryption on edge device

---

## API Reference

### REST Endpoints

| Method | URL | Description |
|--------|-----|-------------|
| GET | `/` | Home page |
| GET | `/dashboard` | Live dashboard |
| GET | `/api/stats` | All lane signal states (JSON) |
| POST | `/start_system` | Start AI processing |
| POST | `/stop_system` | Stop AI processing |
| POST | `/api/lane/<id>/override` | Manual signal override |
| POST | `/api/ambulance_override/<id>` | Trigger ambulance priority |
| GET | `/api/analytics` | Analytics data |
| POST | `/api/roi/save` | Save lane ROI polygon |
| GET | `/api/roi/list` | List all ROIs |
| GET | `/video_feed/<id>` | MJPEG stream for lane |

### SocketIO Events (real-time)

| Event | Direction | Payload |
|-------|-----------|---------|
| `traffic_update` | Server→Client | `{lanes: {...}, timestamp}` |
| `signal_change`  | Server→Client | `{lane, signal, duration}` |
| `ambulance_alert`| Server→Client | `{lane, confidence, timestamp}` |
| `system_state`   | Server→Client | `{running, num_lanes, lanes}` |

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Camera feed not showing | Check RTSP URL in VLC first |
| YOLO model slow | Use yolov8n (nano), enable CUDA |
| Ambulance not detected | Tune color thresholds in ambulance_detector.py |
| GPIO not working | Run `sudo python run.py`, check BCM pin numbers |
| High CPU usage | Lower frame processing rate in app.py (increase sleep time) |
| Port already in use | `sudo lsof -i :5000` then kill the process |

---

*AI Traffic Management System v1.0 — Government of India Smart City Mission*
