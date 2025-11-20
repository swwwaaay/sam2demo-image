import faulthandler
import sys
faulthandler.enable()
sys.stderr = sys.stdout
import logging
import traceback

logging.basicConfig(level=logging.DEBUG, stream=sys.stdout)

import os
import os.path as osp

# Basic Qt platform setup (tuned further in src/*)
os.environ.setdefault("QT_QPA_PLATFORM", "windows")

import torch
import argparse
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication

from src.helpers import list_image_paths
from src.sam_helper import Sam2Helper
from src.main_ui import MainWindow


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="images", help="Folder with images to annotate")
    ap.add_argument("--model_type", default="large", help="SAM2 model type: tiny/small/large")
    # 默认不预生成多组类别，交给用户在前端自行添加
    ap.add_argument("--classes", nargs="*", default=[], help="Initial class names")
    return ap.parse_args()


def get_model_config(kind: str):
    if kind == "large":
        print("Loading Large Model")
        return "models/sam2.1_hiera_large.pt", "configs/sam2.1/sam2.1_hiera_l.yaml"
    elif kind == "small":
        print("Loading Small Model")
        return "models/sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml"
    else:
        print("Loading Tiny Model")
        return "models/sam2.1_hiera_tiny.pt", "configs/sam2.1/sam2.1_hiera_t.yaml"


def main():
    args = parse_args()

    # Resolve image list from folder (if provided)
    image_paths = list_image_paths(args.images)
    images_dir = args.images if image_paths else None

    # Build segmenter (device is chosen inside Sam2Helper: GPU if available, else CPU)
    try:
        checkpoint, config = get_model_config(args.model_type)
        seg = Sam2Helper(checkpoint, config)
    except Exception as e:
        print(f"[Sam2Helper Init Error] {e}", file=sys.stderr)
        sys.exit(3)

    app = QApplication(sys.argv)

    # If we have frames, load the first; otherwise a blank canvas and let
    # the user pick a folder via File -> Open Folder.
    if image_paths:
        first_path = image_paths[0]
        img_bgr = cv2.imread(first_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            print(f"ERROR: Failed to read image: {first_path}", file=sys.stderr)
            sys.exit(2)
    else:
        img_bgr = np.zeros((720, 1280, 3), dtype=np.uint8)

    w = MainWindow(
        seg,
        img_bgr,
        classes=args.classes,
        images_dir=images_dir,
        image_paths=image_paths,
    )
    w.show()
    sys.exit(app.exec_())


def excepthook(exc_type, value, tb):
    # Print full traceback to stdout for easier debugging.
    print("".join(traceback.format_exception(exc_type, value, tb)))
    sys.__excepthook__(exc_type, value, tb)


sys.excepthook = excepthook


if __name__ == "__main__":
    main()
