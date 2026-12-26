# AI Monitoring System

### An AI-Powered Human Activity Monitoring Platform

**Developed by Infinity Morgan**

> Transforming visual information into meaningful, real-time activity insights.

---

## 1. Project Overview

AI Monitoring System is an AI-powered computer vision platform designed to monitor observable human activities through camera feeds.

The platform aims to support educational institutions, online classes, meetings, interviews, examinations and training environments.

It combines computer vision, pose estimation, face landmark detection and person tracking to identify observable movements and provide real-time visual indicators for human review.

## 2. Key Features

### Computer Vision
- Real-time webcam monitoring.
- Human pose detection.
- Face landmark detection.
- Head direction estimation.
- Person bounding boxes.
- Person tracking and identification.

### Hand Detection
- Left-hand position detection.
- Right-hand position detection.
- Raised-hand identification.
- Lowered-hand identification.
- Future hand gesture recognition.

### Activity Monitoring
- Body movement analysis.
- Observable activity event detection.
- Possible interaction monitoring.
- Visual event indicators.
- Red-circle event highlighting.
- Event history and reporting (planned).

### Dashboard
- Live camera feed.
- Number of detected people.
- Number of detected faces.
- Pose detection status.
- Person tracking information.
- Hand position status.
- Event monitoring information.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Camera and image processing |
| MediaPipe | Pose and face landmark detection |
| NumPy | Numerical operations |
| YOLO | Future advanced person detection |
| FastAPI | Backend API |
| React | Frontend dashboard |
| PostgreSQL | Future database |

## 4. Project Architecture

```text
AI-MONITORING-SYSTEM/
│
├── backend/
│   ├── app/
│   │   └── main.py
│   │
│   ├── full_system.py
│   ├── camera.py
│   ├── human_detection.py
│   ├── pose_detection.py
│   ├── head_movement.py
│   ├── person_tracking.py
│   │
│   ├── yolo26n.pt
│   ├── pose_landmarker_lite.task
│   └── face_landmarker.task
│
├── frontend/
│
├── docs/
│
├── .venv/
│
└── README.md
```

*The architecture shows the intended project organization. Some modules and integrations may still be under development.*

## 5. Installation

### Requirements

- Windows 10 or Windows 11
- Python installation
- VS Code
- Webcam
- Internet connection for initial package and model downloads

### Step 1: Clone the repository

```bash
git clone https://github.com/bimal-codes95/AI-MONITORING-SYSTEM
```

### Step 2: Open project folder

```bash
cd AI-MONITORING-SYSTEM
```

### Step 3: Create virtual environment

```bash
python -m venv .venv
```

### Step 4: Activate environment

PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```bash
python -m pip install opencv-python numpy mediapipe fastapi "uvicorn[standard]" ultralytics
```

## 6. Running the Application

Open the backend directory:

```bash
cd backend
```

Start the integrated camera monitoring program:

```bash
python full_system.py
```

Press `Q` to close the camera window.

### Expected Camera Information

```text
AI MONITORING SYSTEM

POSE DETECTED: 1
PEOPLE BOXES: 1
FACES DETECTED: 1
TRACKED PEOPLE: 1

POSE: ACTIVE
FACE: ACTIVE
```

*The numbers above are illustrative. Actual results depend on camera conditions and detection performance.*

## 7. Development Roadmap

| Phase | Development |
|---|---|
| Phase 1 | Webcam integration |
| Phase 2 | Human detection |
| Phase 3 | Pose estimation |
| Phase 4 | Face detection |
| Phase 5 | Head direction estimation |
| Phase 6 | Left and right hand detection |
| Phase 7 | Person tracking |
| Phase 8 | Activity event monitoring |
| Phase 9 | Live dashboard |
| Phase 10 | Database and event history |
| Phase 11 | Notifications and reports |
| Phase 12 | Online and offline monitoring |

## 8. Privacy and Responsible AI

AI Monitoring System is designed to support responsible and privacy-conscious monitoring.

Principles:

- Use cameras only with appropriate authorization and notice.
- Protect personal and classroom information.
- Minimize video and image storage.
- Restrict access to authorized users.
- Use human review before taking action based on alerts.
- Do not treat head direction or body movement as proof of distraction, dishonesty or misconduct.
- Apply additional safeguards when monitoring children.

## 9. Current Development Status

**Development stage:** Prototype

Current development focuses on:
- Webcam integration.
- Pose detection.
- Face landmark detection.
- Head direction estimation.
- Basic person tracking.
- Left and right hand position analysis.

Advanced event classification, reliable multi-person tracking, dashboard integration and notification services remain development goals.

## 10. Future Vision

Our vision is to develop a scalable AI monitoring platform that helps organizations understand observable activities through computer vision.

Potential applications include:

- Smart classrooms.
- Online education.
- Corporate meetings.
- Training environments.
- Interview monitoring.
- Authorized examination environments.

## 11. Developer

**Company:** Infinity Morgan

**Founder:** Bimal Kumbhakar

**Project:** AI Monitoring System

**Category:** Artificial Intelligence / Machine Learning / Computer Vision

---

### Building the future with Artificial Intelligence.

**Infinity Morgan — We don't just build products; we build the future.**
