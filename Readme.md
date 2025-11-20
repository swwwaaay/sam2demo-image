Semi-Supervised Annotation with SAM2 (PyQt5)
============================================

An interactive annotation tool built on **Segment Anything 2 (SAM2)** with a clean **PyQt5** interface.  
You can:

- Hover to preview masks and refine them with clicks;
- Manage your own label list (add / rename / delete);
- Save per-image **YOLO segmentation** labels (`.txt`) and **JSON (labelme-style with COCO polygons)**;
- Propagate labels through an entire image folder;
- Extract frames from a video and annotate them in one go.

This app uses the SAM2 backend from: https://github.com/Gy920/segment-anything-2-real-time

* * *

Features
--------

- 🖱 Hover segmentation preview + click refine (add / subtract points).
- 🏷 Right sidebar class list, managed entirely in the GUI.
- 💾 Save annotations as YOLO-seg polygons (`.txt` per image).
- 💾 Save per-image JSON annotations (labelme-style, COCO polygons).
- 📂 Folder browser (loads images on demand to avoid RAM spikes).
- 🎞 Extract frames from video via `File -> Extract Frames from Video`.
- 🔁 Propagation using SAM2’s camera/video propagator (seeded by your clicks).
- ⏱ Blocking progress dialog with per-image status during propagation.

* * *

📁 Repository Layout
--------------------

    <repo_root>/
    ├─ run.py                         # Main PyQt5 app
    ├─ src/                           # Helpers (ObjRecord, Click, UI, SAM2 wrapper)
    ├─ models/                        # SAM2 checkpoints (.pt)
    ├─ segment-anything-2-real-time/  # Gy920's real-time SAM2 backend
    ├─ requirements.txt
    ├─ download.ps1                   # (Windows) download checkpoints + backend
    ├─ download_models.sh             # (Linux/macOS) download checkpoints + backend
    └─ Readme.md

* * *

⚙️ Setup
--------

### 1) Clone this project

```bash
git clone <this-repo-url>
cd <this-repo-folder>
```

### 2) Download checkpoints and real-time SAM2 backend

**Windows (PowerShell)**

```powershell
.\download.ps1
```

**Linux / macOS (bash)**

```bash
bash download_models.sh
```

This will:

- Create a `models/` directory and download `sam2.1_hiera_{tiny,small,large}.pt`;
- Clone `segment-anything-2-real-time/` from Gy920 (real-time SAM2).

### 3) Create & activate a virtual environment

**Linux / macOS (bash/zsh)**

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 4) Install the real-time SAM2 backend (editable)

```bash
cd segment-anything-2-real-time/
pip install -e .
cd ..
```

### 5) Install project requirements

```bash
pip install -r requirements.txt
```

> The code auto-selects **GPU if available** (`torch.cuda.is_available()`),
> and falls back to CPU otherwise. No extra flags are required.

* * *

🚀 Running the App
------------------

### Simplest (GUI-driven)

From your virtual environment:

```bash
python run.py
```

The app opens with an empty canvas. Use the `File` menu to open data:

- `File -> Open Folder` : choose an image folder (PNG/JPG/BMP/TIFF/WEBP)  
  Right sidebar `Images` will list all images in that folder.
- `File -> Open Image` : open a single image (any location).
- `File -> Extract Frames from Video` : pick a video and an output folder;  
  the app extracts frames into that folder and offers to load it for annotation.

### Optional CLI arguments

You can still preload a folder and model type from the command line:

```bash
python run.py --images path/to/your/images_folder --model_type large
```

- `--images` : Folder containing images.
- `--model_type` : `tiny` | `small` | `large` (which checkpoint to use).
- `--classes` : Initial class names. Usually you can leave this empty and
  manage classes entirely from the GUI.

* * *

🖱 How to Annotate
------------------

- Hover over the canvas → live SAM2 mask preview.
- **Right-click** = Add point (positive); **Left-click** = Subtract point (negative).
- In the `Classes` panel:
  - Use `+ 添加类别` to add new class names (e.g. `Person`, `Car`).
  - Click a class to save the current mask as an object of that class.
- Click a saved (frozen) object on the canvas to edit it; press **Delete** to remove it.

### Keyboard Shortcuts

- **Z** : Undo last click
- **C** : Clear clicks for current (pending) object
- **Delete** : Delete the object being edited
- **Esc** : Cancel editing / clear pending

### Images Panel

The right panel lists images from the current folder. Click a filename to load that image on demand (keeps memory usage low). If a matching `.txt` already exists, polygons are loaded and rendered immediately.

* * *

🔁 Propagation & Saving
----------------------

### Per-image save

- `保存当前标注`：只保存当前图片的标注，不做传播。  
  在图片旁边生成 / 更新：
  - `xxx.txt` : YOLO-seg 标签；
  - `xxx.json` : labelme 风格 JSON（每个对象一个 polygon，COCO 坐标）。

### Propagation (Semi-Supervised)

1. 打开一个文件夹，选中一张图片。
2. 标注并保存一张或多张对象（点击类别名）。
3. 点击 **Propagate**。
4. 应用会使用这一帧上的点击作为种子，对整个文件夹运行 SAM2 的 camera propagator，并在右下角显示进度对话框。

### Merging Behavior

- 对每张图片：
  - YOLO 标签写入 `<image_basename>.txt`；
  - JSON 标签写入 `<image_basename>.json`。
- 多次传播会追加 / 合并新结果；已有对象会被保留（完全重复的 polygons 有简单去重）。

### Clearing Labels

- `清除当前标注`：只清除当前图片的所有掩码（内存）并删除其 `xxx.txt` / `xxx.json` 文件。
- `清空文件夹标签`：清空当前文件夹中所有图片的标签文件（`*.txt`、`*.json`），方便从头重做一个数据集。

* * *

📦 Label Formats
----------------

### YOLO Segmentation (`img001.txt`)

```text
0 0.123456 0.234567 0.223456 0.234567 0.300000 0.400000 ...
2 0.543210 0.678910 0.600000 0.700000 ...
```

- Each line = one polygon/object.
- `class_id` followed by normalized `x1 y1 x2 y2 ... xN yN`.
- Multiple polygons per file are supported.

### JSON (labelme-style with COCO polygons)

For the same image `img001.jpg`, a `img001.json` is created:

- Top-level fields:
  - `imagePath`, `imageHeight`, `imageWidth`
  - `shapes`: list of objects, each like:

    ```json
    {
      "label": "Person",
      "points": [[x1, y1], [x2, y2], ...],
      "shape_type": "polygon",
      "flags": {}
    }
    ```

You can parse this directly with labelme-style tooling or convert to COCO instances format.

* * *

🚀 Performance Tips
-------------------

- Use **CUDA** if available (`torch.cuda.is_available()`) for faster propagation.
- On GPU, you can enable `torch.autocast` in your own scripts if needed for speed.
- Very large images will slow down propagation; consider downscaling if needed.

* * *

🗺 Roadmap
----------

- Polygon vertex editing (drag to adjust).
- Export to COCO instances / Pascal VOC.
- Selective propagation (by class / checkbox list).
- Session autosave & undo/redo across sessions.

* * *

🙏 Acknowledgements
-------------------

- Meta AI – Segment Anything / SAM2
- Gy920 – segment-anything-2-real-time backend
- PyQt5, OpenCV, NumPy, PyTorch

* * *


