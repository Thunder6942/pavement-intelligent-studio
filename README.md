# Pavement Intelligence Studio

Offline-first local road inspection and maintenance planning demonstrator built with FastAPI, SQLite, OpenCV, and Ultralytics YOLOv8n. Supports single-image upload detection, sampled prerecorded video review, a phase-congruency comparison view, CSV export, and an illustrative corridor planning curve.

## What It Actually Does
- **Image Detection (`/api/inspect`):** Runs a locally stored YOLOv8n checkpoint (`data/road_damage_yolo.pt`) fine-tuned on the Mendeley road-damage dataset (`crack`, `pothole`, `surface erosion`), draws bounding boxes, logs observations to SQLite, and generates a log-Gabor phase-congruency comparison view (detection runs on original pixels).
- **Video Review (`/api/video-demo`, `/api/video-upload`):** Samples frames at ~2 FPS (up to 22s for bundled demo, up to 60s for uploads under 100 MB; temp uploads deleted after processing) and records the highest-confidence finding per class.
- **Corridor Dashboard & Forecast:** Seeds 8 illustrative Ahmedabad corridors in SQLite (`data/studio.sqlite3`) with a transparent scenario decay curve and CSV export (`/api/export.csv`).

## Honest Scope & Limitations
- Seeded corridor scores, synthetic initial logs, and forecast curves are **illustrative**—not ASTM D6433-18 PCI calculations or a trained STGAN model.
- Video detections are frame-level candidates, not multi-object tracking or live telemetry.
- Validation metrics reflect the dataset split and do not guarantee field performance across cameras, weather, or lighting.

## Quick Start (Windows PowerShell)
Requires Python 3.10+.

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup.ps1
.\run.ps1
# Stop when finished:
.\stop.ps1
