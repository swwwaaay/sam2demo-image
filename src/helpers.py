# ---------- Saved-object schema ----------
from dataclasses import dataclass
import json
import numpy as np
import cv2
import os, os.path as osp
from typing import Tuple, Optional
@dataclass
class Click:
    x: int
    y: int
    label: int  # 1 = add, 0 = subtract

@dataclass
class ObjRecord:
    class_name: str
    clicks: list[Click]
    score: float
    mask: np.ndarray


def contours_to_yolo_line(class_id: int, cnt: np.ndarray, w: int, h: int) -> Optional[str]:
    # cnt: Nx1x2 int points. Return None if too small.
    if cnt is None or len(cnt) < 3:
        return None
    xs = cnt[:, 0, 0].astype(np.float32) / max(1, w)
    ys = cnt[:, 0, 1].astype(np.float32) / max(1, h)
    pts = []
    for x, y in zip(xs, ys):
        pts.append(f"{x:.6f}")
        pts.append(f"{y:.6f}")
    return f"{class_id} " + " ".join(pts)

def mask_to_yolo_lines(mask: np.ndarray, class_id: int) -> list[str]:
    """
    mask: HxW (bool or uint8)
    Returns YOLO-seg lines for all external contours in this mask.
    """
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    H, W = mask.shape[:2]
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for cnt in cnts:
        if len(cnt) < 3:
            continue
        # optional simplify
        eps = 0.0025 * (cv2.arcLength(cnt, True) + 1e-6)
        cnt_s = cv2.approxPolyDP(cnt, eps, True)
        line = contours_to_yolo_line(class_id, cnt_s, W, H)
        if line:
            lines.append(line)
    return lines

def load_yolo_seg(txt_path: str) -> list[tuple[int, np.ndarray]]:
    """
    Returns list of (class_id, polygon_pixels Nx2 int).
    """
    out = []
    if not os.path.isfile(txt_path):
        return out
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            try:
                cls = int(parts[0])
                nums = list(map(float, parts[1:]))
                if len(nums) % 2 != 0 or len(nums) < 6:
                    continue
                coords = np.array(nums, dtype=np.float32).reshape(-1, 2)  # normalized
                out.append((cls, coords))
            except Exception:
                continue
    return out

def list_image_paths(folder: str) -> list[str]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    if not osp.isdir(folder):
        return []
    files = []
    for name in sorted(os.listdir(folder)):
        _, ext = osp.splitext(name)
        if ext.lower() in exts:
            files.append(osp.join(folder, name))
    return files

def merge_yolo_seg(txt_path: str, new_lines: list[str], dedup: bool = True):
    """
    Read existing YOLO-seg labels (if any), append new_lines, and write back.
    If dedup=True, exact duplicate lines are removed (string match).
    """
    existing: list[str] = []
    if os.path.isfile(txt_path):
        with open(txt_path, "r", encoding="utf-8") as f:
            existing = [ln.rstrip("\n") for ln in f if ln.strip()]

    if not new_lines:
        # Nothing to add; keep existing as-is
        if not os.path.isfile(txt_path):
            # no file → nothing to write
            return
        with open(txt_path, "w", encoding="utf-8") as f:
            for ln in existing:
                f.write(ln + "\n")
        return

    merged = existing + [ln.rstrip("\n") for ln in new_lines if ln.strip()]

    if dedup:
        # exact string-level dedup while preserving order
        seen = set()
        uniq = []
        for ln in merged:
            if ln not in seen:
                seen.add(ln)
                uniq.append(ln)
        merged = uniq

    with open(txt_path, "w", encoding="utf-8") as f:
        for ln in merged:
            f.write(ln + "\n")


def mask_to_coco_polygons(mask: np.ndarray) -> list[list[float]]:
    """
    Convert a binary mask (H x W) into COCO-style polygons:
    a list of flattened [x1, y1, x2, y2, ...] lists in pixel coordinates.
    """
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    H, W = mask.shape[:2]
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys: list[list[float]] = []
    for cnt in cnts:
        if len(cnt) < 3:
            continue
        eps = 0.0025 * (cv2.arcLength(cnt, True) + 1e-6)
        cnt_s = cv2.approxPolyDP(cnt, eps, True)
        pts = cnt_s.reshape(-1, 2).astype("float32")
        if pts.shape[0] < 3:
            continue
        flat: list[float] = []
        for x, y in pts:
            # clamp just in case
            flat.append(float(max(0.0, min(W - 1, x))))
            flat.append(float(max(0.0, min(H - 1, y))))
        if len(flat) >= 6:
            polys.append(flat)
    return polys


def merge_coco_json(
    json_path: str,
    new_shapes: list[dict],
    image_path: str,
    image_h: int,
    image_w: int,
    dedup: bool = True,
) -> None:
    """
    Merge new polygon shapes into a per-image JSON file in a
    labelme-like structure, with COCO-style polygon points.

    Each shape is expected to look like:
        {
          "label": <class_name>,
          "points": [[x1, y1], [x2, y2], ...],
          "group_id": null,
          "shape_type": "polygon",
          "flags": {...}
        }
    """
    # If nothing to add and no file, keep behavior similar to merge_yolo_seg
    if not new_shapes and not os.path.isfile(json_path):
        return

    data: dict = {}
    if os.path.isfile(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                obj = json.load(f)
                if isinstance(obj, dict):
                    data = obj
        except Exception:
            # best-effort: fall back to empty structure
            data = {}

    shapes = data.get("shapes", [])
    if not isinstance(shapes, list):
        shapes = []

    if new_shapes:
        if dedup:
            def _shape_key(s: dict) -> str:
                label = str(s.get("label", ""))
                pts = s.get("points", []) or []
                coords = ";".join(
                    f"{float(x):.3f},{float(y):.3f}"
                    for x, y in pts
                )
                return f"{label}|{coords}"

            seen = set()
            for s in shapes:
                try:
                    seen.add(_shape_key(s))
                except Exception:
                    continue

            for s in new_shapes:
                try:
                    k = _shape_key(s)
                except Exception:
                    continue
                if k not in seen:
                    seen.add(k)
                    shapes.append(s)
        else:
            shapes.extend(new_shapes)

    data["shapes"] = shapes
    data.setdefault("version", "sam2-pyqt5-0.1")
    data.setdefault("flags", {})
    data["imagePath"] = osp.basename(image_path)
    data["imageHeight"] = int(image_h)
    data["imageWidth"] = int(image_w)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
