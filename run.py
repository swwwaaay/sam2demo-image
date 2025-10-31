import faulthandler, sys
faulthandler.enable()  # 捕捉所有底层错误
sys.stderr = sys.stdout  # 把错误重定向到标准输出
import logging
logging.basicConfig(level=logging.DEBUG, stream=sys.stdout)


# ======== 强制 SAM2 全程运行在 CPU 模式 ========
# ============================================
# 强制 SAM2 运行在 CPU (彻底屏蔽所有 CUDA 调用)
# ============================================
import os, torch

# 禁用 GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
torch.cuda.is_available = lambda : False

# 拦截 .to("cuda")
_old_to = torch.Tensor.to
def _safe_to(self, device=None, *args, **kwargs):
    if isinstance(device, str) and device.lower().startswith("cuda"):
        device = "cpu"
    return _old_to(self, device, *args, **kwargs)
torch.Tensor.to = _safe_to

# 拦截所有 .cuda() 调用
def _safe_cuda(self, *args, **kwargs):
    return self.cpu()
torch.nn.Module.cuda = _safe_cuda

print("✅ SAM2 now forced to run on CPU (CUDA calls disabled)")
# ============================================


import os
os.environ["QT_QPA_PLATFORM"] = "windows"
import torch
torch.cuda.is_available = lambda : False
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


import os, os.path as osp
os.environ.pop("QT_PLUGIN_PATH", None)                 # avoid cv2's plugin dir
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")        # prefer X11 on Linux
try:
    import PyQt5  # import first to locate its plugins
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = osp.join(
        osp.dirname(PyQt5.__file__), "Qt", "plugins", "platforms"
    )
except Exception:
    pass

import sys
import argparse
import cv2
from PyQt5.QtWidgets import (QApplication)
from src.helpers import list_image_paths
from src.sam_helper import Sam2Helper
from src.main_ui import MainWindow
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="images", help="Folder with images to annotate")
    ap.add_argument("--model_type", default="large", help="SAM2 model type: tiny/small/large")
    ap.add_argument("--classes", nargs="*", default=["A1","A2","A3","A4","A5","A6","B1","B2","B3","B4","B5",
                                                     "B6","C1","C2","C3","C4","C5","C6"], help="Initial class names")
    return ap.parse_args()


def get_model_config(type):
    if type == "large":
        print("Loading Large Model")
        return "models/sam2.1_hiera_large.pt", "configs/sam2.1/sam2.1_hiera_l.yaml"
    elif type == "small":
        print("Loading Small Model")
        return "models/sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml"
    else:
        print("Loading Tiny Model")
        return "models/sam2.1_hiera_tiny.pt","configs/sam2.1/sam2.1_hiera_t.yaml"

def main():
    args = parse_args()

    # Resolve image list from folder
    image_paths = list_image_paths(args.images)
    if not image_paths:
        print(f"ERROR: No images found in folder: {args.images}", file=sys.stderr)
        sys.exit(2)

    # Build segmenter
    try:
        checkpoint , config = get_model_config(args.model_type)
        seg = Sam2Helper(checkpoint, config)
    except Exception as e:
        print(f"[Sam2Helper Init Error] {e}", file=sys.stderr)
        sys.exit(3)

    app = QApplication(sys.argv)

    # Load only the FIRST image initially (on demand for others)
    first_path = image_paths[0]
    img_bgr = cv2.imread(first_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        print(f"ERROR: Failed to read image: {first_path}", file=sys.stderr)
        sys.exit(2)

    w = MainWindow(seg, img_bgr, classes=args.classes,
                   images_dir=args.images, image_paths=image_paths)
    w.show()
    sys.exit(app.exec_())

import sys, traceback

def excepthook(type, value, tb):
    print("".join(traceback.format_exception(type, value, tb)))
    sys.__excepthook__(type, value, tb)

sys.excepthook = excepthook


if __name__ == "__main__":
    main()
