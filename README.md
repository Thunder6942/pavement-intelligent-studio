# Pavement Intelligence Studio

A local road inspection and maintenance planning demonstration. The project includes a FastAPI service, a web dashboard, SQLite records, image upload detection, example road images, and a transparent planning forecast.

## Start the project

Python 3.10 or newer is required. From this folder, run `setup.ps1` once and then `run.ps1`. When finished, run `stop.ps1`.

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup.ps1
.\run.ps1
```

The included trained detector and dataset make the project usable without a first-run download. Setup installs the required Python packages. Training again is optional; see **Training** below.

## Image detection

The upload workflow uses YOLOv8n fine-tuned on the labeled Mendeley road damage dataset. It detects **crack**, **pothole**, and **surface erosion** bounding boxes. The dashboard shows predicted regions and confidence values. The dataset's held-out validation metrics are shown as mAP@0.5, precision, and recall. These are benchmark metrics on the dataset split, not a guarantee for every road, camera, or lighting condition. Test with local images before relying on a result.

The Phase Congruency view is provided as a visual comparison. Detection uses the original uploaded image. Image uploads stay local to this app.

## Prerecorded video demo

The Video demo page includes a bundled Indian road clip and accepts local MP4, MOV, AVI, MKV, WEBM, and M4V uploads up to 100 MB. The app samples video frames at about two frames per second (22 seconds for the bundled sample, up to 60 seconds for an upload), overlays candidate detections during playback, and records the strongest finding per class in the selected corridor log. Uploaded videos are held in a temporary local file and removed after analysis. This is prerecorded footage, not a live camera or object tracker; the model is not specifically trained on this video dataset, so detections should be treated as candidates. See `static/VIDEO_CREDIT.txt` for the bundled video's source and license.

## Interactive map

The map uses OpenStreetMap road tiles with zoom, pan, selectable markers, condition popups, and corridor profiles. The marker coordinates are illustrative corridors around Ahmedabad, not verified survey locations. Map tiles need an internet connection and are shown with OpenStreetMap attribution. See the [OpenStreetMap tile usage policy](https://operations.osmfoundation.org/policies/tiles/).

The bundled video sample comes from the Indian road-surface dataset below. The dataset also contains 8,484 images, but those are not used to train the included detector. Only one short video is bundled.

## Training

The included dataset is at `data/road_damage_dataset/Data Y12 Final`. To retrain on the full training split and evaluate the supplied validation split:

```powershell
.\.venv\Scripts\python.exe train_real_model.py --epochs 10 --imgsz 416 --batch 8
```

CPU training can take tens of minutes depending on the computer. The first run starts from official pretrained YOLOv8n weights; later runs continue from the bundled checkpoint. The script saves the fine-tuned checkpoint to `data/road_damage_yolo.pt`, and writes validation metrics to `data/model_metrics.json`. The setup script uses the bundled checkpoint and does not retrain unless it is missing.

## Dataset attribution and license

Siam, Masrafe Bin Hannan; Khan, Md Rayhan. (2026). *A Curated RGB Dataset for Real-Time Road Damage Detection using YOLO* (Version 1). Mendeley Data. https://doi.org/10.17632/s3k75x9zf4.1. Licensed CC BY 4.0. The dataset contains 1,075 annotated images, provided in YOLO format, across crack, pothole, and surface erosion classes. The extracted labeled images, YOLO labels, and dataset notes are included in `data/road_damage_dataset`. Preserve this attribution and license when redistributing the dataset or derived materials.

Indian video sample: Bhutad, S., & Patil, K. (2022). *Dataset of Unpaved and Paved Road Surface with Seasons* (Version 2). Mendeley Data. https://doi.org/10.17632/tj2m7zz4rg.2. Licensed CC BY 4.0. The dataset authors report that the road material was captured in Nashik and Mumbai, India. The bundled video is `static/india-pothole-demo.mp4`, extracted from the dataset's `ROAD SURFACE/Road Surface Video/Video (5).mp4` without modification. See `static/VIDEO_CREDIT.txt` for attribution and license details.

This academic demonstration uses Ultralytics YOLOv8 under AGPL-3.0. If you share or deploy the project, review and follow the [Ultralytics license terms](https://www.ultralytics.com/license); the dataset's CC BY 4.0 terms are separate.

## What the demonstration does not claim

The seeded corridor inventory and starting log are illustrative. The three-camera flow uses recorded dataset images, not live cameras. The forecast is a scenario curve, not a trained STGAN forecast. The corridor condition score is illustrative and is not a standards-compliant ASTM D6433-18 PCI calculation. A real municipal deployment would need representative local survey data, calibrated PCI computation, and independent field validation.

## Main files

```text
app.py                         FastAPI service, SQLite persistence, YOLO image inference
train_real_model.py            Reproducible labeled-data training and validation
static/index.html              Interactive dashboard
data/road_damage_yolo.pt       Fine-tuned detector checkpoint
data/model_metrics.json         Validation metrics and dataset attribution
data/road_damage_dataset/      Labeled training and validation imagery
```

