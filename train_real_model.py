"""Fine-tune and evaluate a lightweight YOLO model on labeled pavement imagery."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATASET = DATA / "road_damage_dataset" / "Data Y12 Final"
MODEL_PATH = DATA / "road_damage_yolo.pt"
METRICS_PATH = DATA / "model_metrics.json"
CLASS_NAMES = {0: "crack", 1: "pothole", 2: "surface erosion"}


def save_reference_examples() -> None:
    gallery = DATA / "gallery"
    gallery.mkdir(parents=True, exist_ok=True)
    selected: set[int] = set()
    for label_file in sorted((DATASET / "train" / "labels").glob("*.txt")):
        try:
            rows = label_file.read_text(encoding="utf-8").splitlines()
            found = {int(row.split()[0]) for row in rows if row.strip()}
        except (OSError, ValueError, IndexError):
            continue
        for class_id, slug in ((0, "crack"), (1, "pothole"), (2, "erosion")):
            if class_id in found and class_id not in selected:
                image = DATASET / "train" / "images" / f"{label_file.stem}.jpg"
                if image.exists():
                    with Image.open(image) as im:
                        im.convert("RGB").save(gallery / f"sample-{slug}.jpg", quality=92)
                    selected.add(class_id)
        if len(selected) == 3:
            break


def train(epochs: int = 10, imgsz: int = 416, batch: int = 8) -> dict:
    yaml_path = DATASET / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(
            f"Labeled dataset not found at {yaml_path}. Extract the official Mendeley archive to data/road_damage_dataset/ first."
        )
    DATA.mkdir(parents=True, exist_ok=True)
    previous = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}
    previous_epochs = int(previous.get("total_fine_tune_epochs", previous.get("epochs_requested", 0)))
    # Repeated runs continue from the best local checkpoint; first runs start from official YOLOv8n weights.
    resumed = MODEL_PATH.exists()
    base = YOLO(str(MODEL_PATH) if resumed else "yolov8n.pt")
    result = base.train(
        data=str(yaml_path), epochs=epochs, imgsz=imgsz, batch=batch, device="cpu",
        workers=0, project=str(DATA / "training_runs"), name="rdd_yolov8n", exist_ok=True,
        patience=max(3, min(8, epochs // 2)), plots=False, verbose=True, seed=4817,
        cache=False, amp=False, close_mosaic=2, optimizer="AdamW", lr0=0.00025,
        lrf=0.1, warmup_epochs=1.0,
    )
    best_path = Path(result.save_dir) / "weights" / "best.pt"
    if not best_path.exists():
        raise FileNotFoundError(f"Training finished without a best checkpoint at {best_path}")
    evaluator = YOLO(str(best_path))
    validation = evaluator.val(data=str(yaml_path), split="val", imgsz=imgsz, batch=batch, device="cpu", workers=0, plots=False, verbose=False)
    metrics = validation.results_dict
    candidate_map50 = float(metrics.get("metrics/mAP50(B)", 0))
    previous_map50 = float(previous.get("validation_map50", 0))
    if not MODEL_PATH.exists() or candidate_map50 >= previous_map50:
        shutil.copy2(best_path, MODEL_PATH)
        retained_existing = False
        used_metrics = metrics
    else:
        retained_existing = True
        used_metrics = {
            "metrics/precision(B)": previous.get("validation_precision", 0),
            "metrics/recall(B)": previous.get("validation_recall", 0),
            "metrics/mAP50(B)": previous.get("validation_map50", 0),
            "metrics/mAP50-95(B)": previous.get("validation_map50_95", 0),
        }
    out = {
        "model": "YOLOv8n fine-tuned detector",
        "dataset": "A Curated RGB Dataset for Real-Time Road Damage Detection using YOLO, Mendeley Data V1",
        "dataset_doi": "10.17632/s3k75x9zf4.1",
        "dataset_license": "CC BY 4.0",
        "dataset_source": "https://data.mendeley.com/datasets/s3k75x9zf4/1",
        "training_images": sum(1 for _ in (DATASET / "train" / "images").glob("*")),
        "validation_images": sum(1 for _ in (DATASET / "valid" / "images").glob("*")),
        "classes": ["crack", "pothole", "surface erosion"],
        "epochs_requested": epochs,
        "fine_tune_epochs_this_run": epochs,
        "total_fine_tune_epochs": previous_epochs + epochs,
        "initialization": "previous best local checkpoint" if resumed else "official YOLOv8n pretrained weights",
        "image_size": imgsz,
        "validation_precision": round(float(used_metrics.get("metrics/precision(B)", 0)), 4),
        "validation_recall": round(float(used_metrics.get("metrics/recall(B)", 0)), 4),
        "validation_map50": round(float(used_metrics.get("metrics/mAP50(B)", 0)), 4),
        "validation_map50_95": round(float(used_metrics.get("metrics/mAP50-95(B)", 0)), 4),
        # Kept for existing dashboard consumers; explicitly mirrors mAP@0.5, not accuracy.
        "validation_accuracy": round(float(used_metrics.get("metrics/mAP50(B)", 0)), 4),
        "retained_existing_checkpoint": retained_existing,
        "evaluation_split": "held-out validation split supplied with dataset",
        "limitations": "Dataset metrics are not a guarantee of field performance on other cameras, regions, or conditions.",
        "checkpoint": str(MODEL_PATH.relative_to(ROOT)),
    }
    METRICS_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    save_reference_examples()
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(train(args.epochs, args.imgsz, args.batch), indent=2))
