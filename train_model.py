"""Compatibility entry point for training the labeled-data detector."""
from __future__ import annotations

import argparse
import json

from train_real_model import METRICS_PATH, MODEL_PATH, train

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    result = train(args.epochs, args.imgsz, args.batch)
    print(json.dumps(result, indent=2))
