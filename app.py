"""Pavement Intelligence Studio: local API, reproducible demo records and image inference."""
from __future__ import annotations

import base64
import csv
import io
import json
import math
import os
import sqlite3
import threading
import tempfile
from uuid import uuid4
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import cv2
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageOps

from train_model import METRICS_PATH
from ultralytics import YOLO

torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

ROOT = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("PAVEMENT_DB", ROOT / "data" / "studio.sqlite3"))
STATIC_DIR = ROOT / "static"
MODEL_LOCK = threading.RLock()
MODEL: YOLO | None = None
MODEL_NOTE = "YOLOv8n fine-tuned on labeled road-damage images"
COLORS = {"pothole": (220, 81, 69), "crack": (224, 165, 59), "surface erosion": (116, 143, 220)}

app = FastAPI(title="Pavement Intelligence Studio", version="1.0.0", description="Offline-first pavement inspection demonstrator using a locally trained road-damage detector.")
MODEL_PATH = ROOT / "data" / "road_damage_yolo.pt"
DEMO_VIDEO = STATIC_DIR / "demo-road-inspection.mp4"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def db_connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def initialize() -> None:
    with db_connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS roads(
          id INTEGER PRIMARY KEY, name TEXT NOT NULL, latitude REAL NOT NULL, longitude REAL NOT NULL,
          length_km REAL NOT NULL, base_score REAL NOT NULL, monthly_decay REAL NOT NULL, traffic TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS observations(
          id INTEGER PRIMARY KEY AUTOINCREMENT, road_id INTEGER NOT NULL REFERENCES roads(id),
          observed_at TEXT NOT NULL, distress TEXT NOT NULL, confidence REAL NOT NULL,
          severity TEXT NOT NULL, source TEXT NOT NULL, patch_x REAL, patch_y REAL, run_id TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_observation_date ON observations(observed_at DESC);
        """)
        if db.execute("SELECT COUNT(*) FROM roads").fetchone()[0] == 0:
            roads = [
                (1,"SG Highway · Thaltej Junction",23.0509,72.5174,18.4,48,.68,"Heavy"),
                (2,"SG Highway · Science City",23.0615,72.4935,21.8,72,.39,"Heavy"),
                (3,"Ashram Road · Riverfront",23.0301,72.5802,14.2,84,.24,"Medium"),
                (4,"CG Road · Navrangpura",23.0314,72.5596,12.7,61,.47,"Medium"),
                (5,"SG Highway · Gota Connector",23.1075,72.5401,27.5,91,.19,"Low"),
                (6,"Ellis Bridge Approach",23.0201,72.5716,10.3,38,.79,"Heavy"),
                (7,"Drive-In Road",23.0462,72.5318,19.4,78,.32,"Medium"),
                (8,"University Road",23.0362,72.5464,18.5,82,.26,"Low"),
            ]
            db.executemany("INSERT INTO roads VALUES(?,?,?,?,?,?,?,?)", roads)
            rng = np.random.default_rng(9421)
            now = datetime.now(timezone.utc)
            records = []
            kinds = ["pothole", "crack", "pothole", "alligator crack", "longitudinal crack"]
            for road_id, name, lat, lon, length, score, decay, traffic in roads:
                for i in range(12):
                    day = int(rng.integers(0, 180))
                    kind = kinds[int(rng.integers(0, len(kinds)))]
                    confidence = float(rng.uniform(.74, .98))
                    records.append((road_id, (now-timedelta(days=day)).isoformat(), kind, confidence,
                                    "High" if confidence > .9 else "Moderate", "synthetic seed", None, None, "seed"))
            db.executemany("INSERT INTO observations(road_id,observed_at,distress,confidence,severity,source,patch_x,patch_y,run_id) VALUES(?,?,?,?,?,?,?,?,?)", records)


@app.on_event("startup")
def startup() -> None:
    initialize()


def model() -> YOLO:
    global MODEL
    with MODEL_LOCK:
        if MODEL is None:
            if not MODEL_PATH.exists():
                raise HTTPException(503, "The labeled-data model is missing. Run setup.ps1 or python train_real_model.py.")
            MODEL = YOLO(str(MODEL_PATH))
    return MODEL


def get_roads() -> list[dict]:
    with db_connect() as db:
        return [dict(r) for r in db.execute("SELECT * FROM roads ORDER BY id")]


def months_score(road: dict, month: int, load: float = 1.0) -> float:
    # Smooth illustrative degradation curve with a small weather-like seasonal term.
    loss = (float(road["monthly_decay"]) * load * month) + (0.008 * month * month)
    return round(max(0.0, float(road["base_score"]) - loss), 1)


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ready", "database": "local SQLite", "model": MODEL_PATH.exists(), "model_metrics": METRICS_PATH.exists()}


@app.get("/api/samples/{name}")
def sample_image(name: str):
    if name not in {"pothole", "crack", "erosion"}:
        raise HTTPException(404, "Sample image not found.")
    path = ROOT / "data" / "gallery" / f"sample-{name}.jpg"
    if not path.exists():
        raise HTTPException(503, "Labeled example images are not ready. Run train_real_model.py.")
    return FileResponse(path, media_type="image/jpeg", filename=path.name)


@app.get("/api/state")
def state():
    roads = get_roads()
    with db_connect() as db:
        events = [dict(r) for r in db.execute("""
            SELECT o.id,o.road_id,r.name AS road_name,o.observed_at,o.distress,o.confidence,o.severity,o.source
            FROM observations o JOIN roads r ON r.id=o.road_id ORDER BY o.observed_at DESC,o.id DESC LIMIT 9
        """)]
        total = db.execute("SELECT COUNT(*) FROM observations WHERE source!='synthetic seed'").fetchone()[0]
        counts = {r["distress"]: r["n"] for r in db.execute("SELECT distress,COUNT(*) n FROM observations GROUP BY distress")}
    trend = []
    for i, month in enumerate([5,4,3,2,1,0]):
        trend.append({"label": (datetime.now()-timedelta(days=30*month)).strftime("%b"),
                      "score": round(sum(months_score(r, -month) for r in roads)/len(roads),1)})
    metrics = json.loads(METRICS_PATH.read_text("utf-8")) if METRICS_PATH.exists() else None
    return {"roads":roads,"events":events,"counts":counts,"trend":trend,"saved_inspections":total,
            "model_metrics":metrics,"model_available":MODEL_PATH.exists(),
            "data_note":"The demo road inventory and seeded log are illustrative. Uploaded-image detections use the labeled Mendeley road-damage dataset."}


@app.get("/api/roads/{road_id}/forecast")
def forecast(road_id: int, months: int = 12, load: str = "Medium"):
    if months not in (3,6,9,12,18,24):
        raise HTTPException(422, "Choose a supported horizon: 3, 6, 9, 12, 18 or 24 months.")
    if load not in ("Low", "Medium", "Heavy"):
        raise HTTPException(422, "Traffic load must be Low, Medium or Heavy.")
    roads = [r for r in get_roads() if r["id"] == road_id]
    if not roads:
        raise HTTPException(404, "Road corridor not found.")
    road = roads[0]
    multiplier = {"Low":.72,"Medium":1.0,"Heavy":1.42}[load]
    points = [{"month":m,"score":months_score(road,m,multiplier)} for m in range(months+1)]
    threshold = next((p["month"] for p in points if p["score"] < 40), None)
    repair_area = road["length_km"] * 1000 * 7.5
    cost = round(repair_area * 450 * max(0,(100-road["base_score"])/100))
    return {"road":road,"horizon":months,"load":load,"points":points,"critical_month":threshold,
            "budget_inr":cost,"model":"transparent scenario curve","is_trained_forecast":False,
            "notice":"Planning estimate only; not a trained STGAN forecast or an ASTM PCI determination."}


@app.post("/api/edge-sweep")
def edge_sweep():
    """Run representative real dataset images through a three-camera flow demo."""
    nodes = [("CAM-01 · Front left", "sample-pothole.jpg", 1), ("CAM-02 · Front right", "sample-crack.jpg", 4), ("CAM-03 · Rear view", "sample-erosion.jpg", 6)]
    run_id = uuid4().hex[:12]
    timestamp = datetime.now(timezone.utc).isoformat()
    results = []
    net = model()
    with db_connect() as db:
        for camera, sample, road_id in nodes:
            path = ROOT / "data" / "gallery" / sample
            if not path.exists():
                raise HTTPException(503, "Real example images are not ready. Run train_model.py.")
            image = Image.open(path).convert("RGB")
            with MODEL_LOCK:
                prediction = net.predict(image, imgsz=640, conf=.35, verbose=False)[0]
            boxes = prediction.boxes
            if len(boxes):
                idx = int(boxes.conf.argmax().item())
                class_id = int(boxes.cls[idx].item())
                finding = str(prediction.names[class_id]).lower()
                confidence = float(boxes.conf[idx].item())
            else:
                finding, confidence = "clear surface", 0.0
            saved = finding != "clear surface" and confidence >= .35
            if saved:
                db.execute("INSERT INTO observations(road_id,observed_at,distress,confidence,severity,source,patch_x,patch_y,run_id) VALUES(?,?,?,?,?,?,?,?,?)",
                           (road_id,timestamp,finding,confidence,"High" if confidence >= .75 else "Moderate",camera,None,None,run_id))
            results.append({"camera":camera,"finding":finding,"confidence":round(confidence,3),"saved":saved})
    return {"run_id":run_id,"nodes":results,"note":"Three labeled real road images demonstrate the edge-to-log flow; they are recorded sample frames, not live cameras."}


@app.post("/api/video-demo")
def video_demo(road_id: int = Form(1), confidence: float = Form(.35)):
    """Infer sparsely sampled frames from the bundled, licensed road video."""
    if not DEMO_VIDEO.exists():
        raise HTTPException(503, "The bundled road demo video is missing.")
    if not 0.15 <= confidence <= .85:
        raise HTTPException(422, "Confidence must be between 0.15 and 0.85.")
    road = next((r for r in get_roads() if r["id"] == road_id), None)
    if road is None:
        raise HTTPException(404, "Road corridor not found.")
    return analyze_video_path(DEMO_VIDEO, road_id, confidence, source="video demo", max_seconds=22)


def analyze_video_path(path: Path, road_id: int, confidence: float, source: str, max_seconds: int = 60):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise HTTPException(415, "This video could not be decoded. Try an MP4, MOV or WEBM encoded with H.264.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    interval = max(1, round(fps / 2))  # sample at about two frames per second
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames = min(frame_count, round(fps * max_seconds))
    run_id = uuid4().hex[:12]
    frames, best = [], {}
    net = model()
    frame_index = 0
    try:
        while frame_index < total_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_index % interval == 0:
                height, width = bgr.shape[:2]
                scale = min(640 / width, 640 / height, 1.0)
                if scale < 1:
                    bgr = cv2.resize(bgr, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
                proc_height, proc_width = bgr.shape[:2]
                with MODEL_LOCK:
                    result = net.predict(bgr, imgsz=640, conf=confidence, verbose=False)[0]
                found = []
                if result.boxes is not None:
                    for box in result.boxes:
                        x1,y1,x2,y2 = [float(v) for v in box.xyxy[0].tolist()]
                        class_id = int(box.cls[0].item())
                        name = str(result.names[class_id]).lower()
                        score = float(box.conf[0].item())
                        item = {"class":name,"confidence":round(score,3),"x":x1/proc_width,"y":y1/proc_height,"w":(x2-x1)/proc_width,"h":(y2-y1)/proc_height}
                        found.append(item)
                        if name not in best or score > best[name]["confidence"]:
                            best[name] = item
                frames.append({"time":round(frame_index / fps,2),"detections":found})
            frame_index += 1
    finally:
        cap.release()
    now = datetime.now(timezone.utc).isoformat()
    with db_connect() as db:
        for name, item in best.items():
            db.execute("INSERT INTO observations(road_id,observed_at,distress,confidence,severity,source,patch_x,patch_y,run_id) VALUES(?,?,?,?,?,?,?,?,?)",
                       (road_id,now,name,item["confidence"],"High" if item["confidence"]>=.75 else "Moderate",source,item["x"],item["y"],run_id))
    totals = {}
    for frame in frames:
        for item in frame["detections"]:
            totals[item["class"]] = totals.get(item["class"],0)+1
    return {"run_id":run_id,"duration_seconds":round(frame_index/fps,1),"sampled_frames":len(frames),"summary":totals,"frames":frames,
            "note":f"Video processed locally at about two frames per second (maximum {max_seconds} seconds). Boxes are frame-by-frame model candidates, not tracked objects or a live camera feed."}


@app.post("/api/video-upload")
def video_upload(file: UploadFile = File(...), road_id: int = Form(1), confidence: float = Form(.35)):
    """Analyze a user-supplied video locally; temporary upload data is deleted afterward."""
    if not 0.15 <= confidence <= .85:
        raise HTTPException(422, "Confidence must be between 0.15 and 0.85.")
    if road_id not in {r["id"] for r in get_roads()}:
        raise HTTPException(404, "Road corridor not found.")
    allowed = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(415, "Upload an MP4, MOV, AVI, MKV, WEBM or M4V video.")
    raw = file.file.read(100 * 1024 * 1024 + 1)
    if len(raw) > 100 * 1024 * 1024:
        raise HTTPException(413, "Video is too large. Keep uploads under 100 MB.")
    if not raw:
        raise HTTPException(400, "The selected video is empty.")
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix="pavement-video-", suffix=suffix, delete=False) as temp:
            temp.write(raw)
            temp_path = Path(temp.name)
        data = analyze_video_path(temp_path, road_id, confidence, source="video upload", max_seconds=60)
        data["filename"] = file.filename or "uploaded video"
        data["note"] = "Uploaded video analyzed locally. " + data["note"]
        return data
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def phase_congruency_preview(im: Image.Image) -> Image.Image:
    """Compute a compact multi-scale, multi-orientation log-Gabor phase-congruency view."""
    gray = np.asarray(ImageOps.grayscale(im), dtype=np.float32) / 255.0
    height, width = gray.shape
    spectrum = np.fft.fft2(gray)
    fy = np.fft.fftfreq(height)[:, None]
    fx = np.fft.fftfreq(width)[None, :]
    radius = np.sqrt(fx * fx + fy * fy)
    angle = np.arctan2(-fy, fx)
    radius[0, 0] = 1e-6
    total_energy = np.zeros_like(gray)
    total_amplitude = np.zeros_like(gray)
    for orientation in np.linspace(0, np.pi, 4, endpoint=False):
        responses = []
        for scale in range(3):
            center = 0.24 / (1.75 ** scale)
            log_ratio = np.log(radius / center)
            radial = np.exp(-(log_ratio * log_ratio) / (2 * np.log(0.65) ** 2))
            radial[radius < 1 / max(height, width)] = 0
            delta = np.abs(np.angle(np.exp(2j * (angle - orientation)))) / 2
            spread = np.exp(-(delta * delta) / (2 * (np.pi / 8) ** 2))
            responses.append(np.fft.ifft2(spectrum * radial * spread))
        total_energy += np.abs(sum(responses))
        total_amplitude += sum(np.abs(r) for r in responses)
    pc = total_energy / (total_amplitude + 1e-6)
    low, high = np.percentile(pc, [2, 99.5])
    view = np.clip((pc - low) / max(1e-6, high - low), 0, 1)
    return Image.fromarray((view * 255).astype(np.uint8), mode="L").convert("RGB")


def merge_boxes(boxes: list[dict]) -> list[dict]:
    """Merge touching same-class tiles into compact regions."""
    output: list[dict] = []
    for b in sorted(boxes, key=lambda x: (x["class"], x["y"], x["x"])):
        hit = None
        for o in output:
            if o["class"] != b["class"]:
                continue
            gap_x = max(0, max(o["x"], b["x"]) - min(o["x"]+o["w"], b["x"]+b["w"]))
            gap_y = max(0, max(o["y"], b["y"]) - min(o["y"]+o["h"], b["y"]+b["h"]))
            if gap_x <= 8 and gap_y <= 8:
                hit = o
                break
        if hit is None:
            output.append(dict(b))
        else:
            x0,y0=min(hit["x"],b["x"]),min(hit["y"],b["y"])
            x1,y1=max(hit["x"]+hit["w"],b["x"]+b["w"]),max(hit["y"]+hit["h"],b["y"]+b["h"])
            hit.update(x=x0,y=y0,w=x1-x0,h=y1-y0,confidence=max(hit["confidence"],b["confidence"]))
    return output


@app.post("/api/inspect")
def inspect(file: UploadFile = File(...), road_id: int = Form(1), confidence: float = Form(.65), normalize: bool = Form(True)):
    if not 0.35 <= confidence <= .95:
        raise HTTPException(422, "Confidence must be between 0.35 and 0.95.")
    if road_id not in {r["id"] for r in get_roads()}:
        raise HTTPException(404, "Road corridor not found.")
    if file.content_type not in {"image/jpeg", "image/png", "image/webp", "image/bmp"}:
        raise HTTPException(415, "Upload a JPG, PNG, WEBP or BMP image.")
    raw = file.file.read()
    if len(raw) > 12 * 1024 * 1024:
        raise HTTPException(413, "Image is too large. Keep uploads under 12 MB.")
    try:
        original = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(400, "That file could not be opened as an image.") from exc
    original_size = original.size
    # Cap tile count and memory for laptop demonstrations.
    working = original.copy()
    working.thumbnail((640, 640))
    pc_view = phase_congruency_preview(working) if normalize else working.copy()
    w,h = working.size
    scale_x = original_size[0]/w
    scale_y = original_size[1]/h
    found = []
    with MODEL_LOCK:
        net = model()
        prediction = net.predict(working, imgsz=640, conf=confidence, verbose=False)[0]
    if prediction.boxes is not None:
        for box in prediction.boxes:
            x1,y1,x2,y2 = [float(v) for v in box.xyxy[0].tolist()]
            class_id = int(box.cls[0].item())
            name = str(prediction.names[class_id]).lower()
            found.append({"class":name,"confidence":round(float(box.conf[0].item()),3),"x":round(x1*scale_x),"y":round(y1*scale_y),"w":round((x2-x1)*scale_x),"h":round((y2-y1)*scale_y)})
    detections = found
    annotated = original.copy()
    draw = ImageDraw.Draw(annotated)
    for box in detections:
        label = box["class"].upper()
        color = COLORS.get(box["class"], (224, 165, 59))
        coords_box = (box["x"],box["y"],box["x"]+box["w"],box["y"]+box["h"])
        draw.rectangle(coords_box, outline=color, width=max(3,original.width//300))
        caption = f"{label}  {box['confidence']:.0%}"
        draw.rectangle((box["x"],max(0,box["y"]-22),box["x"]+len(caption)*8+12,box["y"]),fill=color)
        draw.text((box["x"]+5,max(0,box["y"]-19)),caption,fill="white")
    out=io.BytesIO(); annotated.save(out,format="JPEG",quality=88)
    preview=io.BytesIO(); pc_view.save(preview,format="JPEG",quality=86)
    from uuid import uuid4
    run_id=uuid4().hex[:12]
    now=datetime.now(timezone.utc).isoformat()
    with db_connect() as db:
        for box in detections:
            distress=box["class"]
            db.execute("INSERT INTO observations(road_id,observed_at,distress,confidence,severity,source,patch_x,patch_y,run_id) VALUES(?,?,?,?,?,?,?,?,?)",
                       (road_id,now,distress,box["confidence"],"High" if box["confidence"]>=.85 else "Moderate","image model",box["x"]/original.width,box["y"]/original.height,run_id))
    return {"run_id":run_id,"filename":file.filename or "uploaded image","image_size":list(original_size),
            "processed_size":[w,h],"detection_count":len(detections),"detections":detections,
            "annotated_jpeg":"data:image/jpeg;base64,"+base64.b64encode(out.getvalue()).decode(),
            "normalized_jpeg":"data:image/jpeg;base64,"+base64.b64encode(preview.getvalue()).decode(),
            "phase_congruency_preview":bool(normalize),"model":MODEL_NOTE,
            "patches_checked":None,"note":"YOLOv8n was fine-tuned on the CC BY 4.0 Mendeley road-damage dataset. Validation scores describe that dataset split and are not a guarantee of performance on every camera, region, or lighting condition. The phase-congruency image is a comparison view; detection runs on the original pixels."}


@app.get("/api/observations")
def observations(limit: int = 60):
    limit=max(1,min(limit,250))
    with db_connect() as db:
        return [dict(r) for r in db.execute("""SELECT o.id,o.road_id,r.name AS road_name,o.observed_at,o.distress,o.confidence,o.severity,o.source,o.run_id
            FROM observations o JOIN roads r ON r.id=o.road_id ORDER BY o.observed_at DESC,o.id DESC LIMIT ?""",(limit,))]


@app.get("/api/export.csv")
def export_csv():
    with db_connect() as db:
        rows=db.execute("""SELECT o.id AS inspection_id,r.name AS road_segment,r.latitude,r.longitude,r.base_score AS demo_condition_index,
            o.distress AS detected_class,o.confidence,o.severity,o.observed_at AS timestamp,o.source,o.run_id
            FROM observations o JOIN roads r ON r.id=o.road_id ORDER BY o.observed_at DESC,o.id DESC""").fetchall()
    stream=io.StringIO(); writer=csv.writer(stream)
    writer.writerow(["Inspection ID","Road Segment","Latitude","Longitude","Demo Condition Index","Detected Class","Confidence","Priority","Timestamp","Source","Run ID"])
    for row in rows: writer.writerow(list(row))
    return StreamingResponse(iter([stream.getvalue()]),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=pavement-inspection-log.csv"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8765, reload=False)
