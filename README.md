# CrowdSense AI

Real-Time Crowd Monitoring and Stampede Prevention System

**Stack:** Python • YOLOv8 • DeepSORT • OpenCV • Flask

## Features
- Real-time person detection using YOLOv8n
- Multi-object tracking with unique IDs using DeepSORT
- 6 AI suspicious activity detectors
- Context-aware modes (Normal / Festival / Night)
- Free mobile alerts via Telegram and ntfy.sh
- Live web dashboard with heatmap and graphs

## Setup
```bash
cd backend
pip install -r requirements.txt
cp .env.example .env
# Fill in your Telegram and ntfy credentials in .env
python server.py
```

Open `frontend/dashboard.html` in browser.

## Project Structure
crowdsense/
├── backend/
│   ├── server.py
│   ├── detector.py
│   ├── tracker.py
│   ├── suspicious_activity.py
│   ├── alert.py
│   ├── data_logger.py
│   └── requirements.txt
└── frontend/
└── dashboard.html
