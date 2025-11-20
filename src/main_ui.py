import os
import os.path as osp
from typing import Optional, List, Tuple, Dict

import cv2
import numpy as np
import traceback

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QApplication,
    QLabel,
    QMainWindow,
    QFileDialog,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QMessageBox,
    QAction,
    QListWidget,
    QAbstractItemView,
    QFrame,
    QListWidgetItem,
    QPushButton,
    QInputDialog,
    QProgressDialog,
)

from src.helpers import (
    mask_to_yolo_lines,
    merge_yolo_seg,
    mask_to_coco_polygons,
    merge_coco_json,
    list_image_paths,
)
from src.sam_helper import Sam2Helper
from src.hover_mask_ui import HoverMaskViewer


class MainWindow(QMainWindow):
    """
    PyQt5 main window that wraps HoverMaskViewer and provides:
    - class list (add / rename / delete, persisted to classes.txt)
    - image list (lazy loading from a folder)
    - propagation button using SAM2 camera predictor
    """

    def __init__(
        self,
        seg: Sam2Helper,
        img_bgr: np.ndarray,
        classes: list,
        parent=None,
        images_dir: Optional[str] = None,
        image_paths: Optional[list] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("SAM2 Hover + Click-Refine (PyQt5)")

        self._images_dir = images_dir
        self._image_paths: List[str] = list(image_paths or [])
        self._current_image_path: Optional[str] = None

        # ---- central hover viewer ----
        self.viewer = HoverMaskViewer(self)
        self.viewer.set_segmenter(seg)
        self.viewer.set_image(img_bgr)

        # ---- class list + buttons ----
        self.class_list = QListWidget()
        self.class_list.addItems(classes)
        self.class_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.class_list.clearSelection()
        self.class_list.itemClicked.connect(self.on_class_clicked)
        self.class_list.setMinimumHeight(220)

        self.add_class_btn = QPushButton("+ 添加类别")
        self.add_class_btn.clicked.connect(self.on_add_class_clicked)

        self.rename_class_btn = QPushButton("重命名类别")
        self.rename_class_btn.clicked.connect(self.on_rename_class_clicked)

        self.delete_class_btn = QPushButton("删除类别")
        self.delete_class_btn.clicked.connect(self.on_delete_class_clicked)

        # ---- image list + propagate ----
        self.image_list = QListWidget()
        self.image_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.image_list.itemClicked.connect(self.on_image_clicked)

        for p in self._image_paths:
            item = QListWidgetItem(osp.basename(p))
            item.setData(Qt.UserRole, p)
            self.image_list.addItem(item)

        self.propagate_btn = QPushButton("Propagate")
        self.propagate_btn.clicked.connect(self.on_propagate_clicked)

        # ---- side panel layout ----
        side = QFrame()
        side_layout = QVBoxLayout(side)
        side_layout.addWidget(QLabel("Classes"))
        side_layout.addWidget(self.class_list)
        side_layout.addWidget(self.add_class_btn)
        side_layout.addWidget(self.rename_class_btn)
        side_layout.addWidget(self.delete_class_btn)

        self.saved_label = QLabel("Saved: 0")
        side_layout.addWidget(self.saved_label)

        self.save_current_btn = QPushButton("保存当前标注")
        self.save_current_btn.clicked.connect(self.on_save_current_clicked)
        side_layout.addWidget(self.save_current_btn)

        self.clear_ann_btn = QPushButton("清除当前标注")
        self.clear_ann_btn.clicked.connect(self.on_clear_annotations_clicked)
        side_layout.addWidget(self.clear_ann_btn)

        self.clear_folder_btn = QPushButton("清空文件夹标签")
        self.clear_folder_btn.clicked.connect(self.on_clear_folder_annotations_clicked)
        side_layout.addWidget(self.clear_folder_btn)

        side_layout.addWidget(QLabel("Images"))
        side_layout.addWidget(self.image_list)
        side_layout.addWidget(self.propagate_btn)

        side.setFixedWidth(260)

        # ---- central layout ----
        central = QWidget(self)
        h = QHBoxLayout(central)
        h.addWidget(self.viewer, stretch=1)
        h.addWidget(side)
        self.setCentralWidget(central)

        # ---- status bar ----
        self.status = self.statusBar()
        self.status.showMessage(
            "Hover previews. Right-click=Add, Left-click=Subtract, Z=Undo, C=Clear. "
            "Click a class to SAVE. Click a frozen object to EDIT."
        )

        # ---- menu ----
        file_menu = self.menuBar().addMenu("&File")
        act_open = QAction("Open Image", self)
        act_open.triggered.connect(self.open_image)
        file_menu.addAction(act_open)
        act_open_folder = QAction("Open Folder", self)
        act_open_folder.triggered.connect(self.open_folder)
        file_menu.addAction(act_open_folder)
        act_extract = QAction("Extract Frames from Video", self)
        act_extract.triggered.connect(self.on_extract_frames_from_video)
        file_menu.addAction(act_extract)

        self.resize(1280, 800)

        # If image list was provided, select first
        if self._image_paths:
            self.select_image_index(0)

        # Persist / reload classes.txt near images_dir
        try:
            if not self._load_classes_from_file():
                self._save_classes_to_file()
        except Exception:
            # best-effort; don't crash UI
            pass

    # ---------- image loading ----------

    def select_image_index(self, idx: int):
        if idx < 0 or idx >= self.image_list.count():
            return
        item = self.image_list.item(idx)
        if item is None:
            return
        self.image_list.setCurrentRow(idx)
        self._load_image_path(item.data(Qt.UserRole))

    def on_image_clicked(self, item: QListWidgetItem):
        self._load_image_path(item.data(Qt.UserRole))

    def _load_image_path(self, path: str):
        if not path or not osp.isfile(path):
            QMessageBox.critical(self, "Error", f"Image not found:\n{path}")
            return

        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            QMessageBox.critical(self, "Error", f"Failed to read image:\n{path}")
            return

        self.viewer.set_image(img)
        self._current_image_path = path

        # Try loading YOLO polygons for this image, if present
        txt_path = osp.splitext(path)[0] + ".txt"
        try:
            class_names = [self.class_list.item(i).text() for i in range(self.class_list.count())]
            self.viewer.load_yolo_annotations(txt_path, class_names)
        except Exception as ex:
            self.show_message(f"Note: failed to load labels for {path}: {ex}")

        self.update_saved_count()
        self.show_message(f"Loaded: {path}")

    # ---------- propagation ----------

    def on_propagate_clicked(self):
        if not self._image_paths:
            QMessageBox.warning(self, "Propagate", "No images in the folder.")
            return
        if self._current_image_path is None:
            QMessageBox.warning(self, "Propagate", "Please select an image first.")
            return
        if self.viewer.get_object_count() == 0:
            QMessageBox.information(self, "Propagate", "No saved objects on the current image.")
            return

        helper: Sam2Helper = getattr(self.viewer, "_seg", None)
        if helper is None or helper.propagator is None:
            QMessageBox.critical(self, "Propagate", "SAM2 propagator is not initialized.")
            return

        # Seed prompts from current saved objects
        prompts, obj_id_to_class_id = self._collect_prompts_from_saved_objects()
        if not prompts:
            QMessageBox.information(
                self, "Propagate", "No prompts with clicks to seed propagation."
            )
            return

        if not self._init_propagation(helper, self._current_image_path):
            return

        try:
            helper.add_prompts(prompts)
        except Exception as ex:
            traceback.print_exc()
            QMessageBox.critical(self, "Propagate", f"Failed to add prompts:\n{ex}")
            return

        frames = self._all_frame_paths()
        class_names = self._get_class_names()
        wrote = self._propagate_blocking(helper, frames, obj_id_to_class_id, class_names)

        self.show_message(f"Propagation complete. Wrote labels for {wrote} images.")
        QMessageBox.information(
            self, "Propagate", f"Propagation complete.\nWrote labels for {wrote} images."
        )

    def show_score(self, s: Optional[float]):
        if s is None:
            self.status.clearMessage()
        else:
            self.status.showMessage(f"Mask score: {s:.3f}")

    # ---------- class list ----------

    def on_class_clicked(self, item: QListWidgetItem):
        name = item.text()
        if self.viewer.has_pending():
            rec = self.viewer.commit_current_object(name)
            if rec is not None:
                self.update_saved_count()
                self.class_list.clearSelection()
                self.show_message(
                    f"Saved object #{self.viewer.get_object_count()} as '{name}'."
                )
        else:
            self.viewer.set_selected_class(name)
            self.show_message(f"Selected class: {name}")

    def on_add_class_clicked(self):
        text, ok = QInputDialog.getText(self, "添加类别", "新类别名称：")
        if not ok:
            return
        name = (text or "").strip()
        if not name:
            QMessageBox.information(self, "添加类别", "类别名称不能为空")
            return
        existing = set(self._get_class_names())
        if name in existing:
            QMessageBox.information(self, "添加类别", f"类别 '{name}' 已存在")
            return
        self.class_list.addItem(name)
        self._save_classes_to_file()
        self.show_message(f"添加类别：{name}")

    def on_rename_class_clicked(self):
        item = self.class_list.currentItem()
        if item is None:
            QMessageBox.information(self, "重命名类别", "请先在列表中选择一个类别")
            return
        old = item.text()
        text, ok = QInputDialog.getText(self, "重命名类别", "新名称：", text=old)
        if not ok:
            return
        new = (text or "").strip()
        if not new:
            QMessageBox.information(self, "重命名类别", "类别名称不能为空")
            return
        if new == old:
            return
        names = self._get_class_names()
        if new in names:
            QMessageBox.information(self, "重命名类别", f"类别 '{new}' 已存在")
            return

        item.setText(new)
        try:
            if hasattr(self.viewer, "reassign_class"):
                self.viewer.reassign_class(old, new)
        except Exception:
            pass
        self._save_classes_to_file()
        self.show_message(f"已重命名类别：{old} -> {new}")

    def on_delete_class_clicked(self):
        item = self.class_list.currentItem()
        if item is None:
            QMessageBox.information(self, "删除类别", "请先在列表中选择一个类别")
            return
        if self.class_list.count() <= 1:
            QMessageBox.information(self, "删除类别", "至少保留一个类别，无法删除最后一个")
            return

        name = item.text()

        # Check whether any objects use this class
        try:
            need_reassign = (
                hasattr(self.viewer, "has_objects_with_class")
                and self.viewer.has_objects_with_class(name)
            )
        except Exception:
            need_reassign = False

        replacement = None
        if need_reassign:
            all_names = [
                self.class_list.item(i).text()
                for i in range(self.class_list.count())
                if self.class_list.item(i).text() != name
            ]
            if not all_names:
                QMessageBox.information(
                    self, "删除类别", "没有可用的替代类别，请先添加其它类别"
                )
                return
            choice, ok = QInputDialog.getItem(
                self,
                "删除类别",
                f"类别 '{name}' 正被使用，选择一个替代类别以重新分配：",
                all_names,
                0,
                False,
            )
            if not ok:
                return
            replacement = choice
            try:
                if hasattr(self.viewer, "reassign_class"):
                    self.viewer.reassign_class(name, replacement)
            except Exception:
                pass

        row = self.class_list.currentRow()
        self.class_list.takeItem(row)
        self._save_classes_to_file()
        if replacement:
            self.show_message(
                f"已删除类别：{name}，并将其对象重分配到：{replacement}"
            )
        else:
            self.show_message(f"已删除类别：{name}")

    def update_saved_count(self):
        self.saved_label.setText(f"Saved: {self.viewer.get_object_count()}")

    def set_selected_class_name(self, name: str, announce: bool = True):
        for row in range(self.class_list.count()):
            if self.class_list.item(row).text() == name:
                self.class_list.setCurrentRow(row)
                break
        self.viewer.set_selected_class(name)
        if announce:
            self.show_message(f"Editing object (class '{name}')")

    # ---------- helpers: UI / dialog ----------

    def show_message(self, msg: str):
        self.status.showMessage(msg)

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)",
        )
        if not path:
            return
        self._load_image_path(path)

    def on_save_current_clicked(self):
        """
        Save annotations for the current image only (no propagation):
        writes/updates YOLO .txt and COCO/labelme-style .json next to the image.
        """
        if self._current_image_path is None:
            QMessageBox.information(self, "保存标注", "请先加载一张图片。")
            return

        if not hasattr(self.viewer, "get_history"):
            QMessageBox.warning(self, "保存标注", "内部错误：无法获取当前标注。")
            return

        objs = self.viewer.get_history()
        if not objs:
            QMessageBox.information(self, "保存标注", "当前图片没有已保存的对象。")
            return

        # Use in-memory image size when available
        H = W = None
        try:
            if hasattr(self.viewer, "_img_bgr") and self.viewer._img_bgr is not None:
                H, W = self.viewer._img_bgr.shape[:2]
        except Exception:
            H = W = None
        if H is None or W is None:
            img = cv2.imread(self._current_image_path, cv2.IMREAD_COLOR)
            if img is None:
                QMessageBox.critical(
                    self, "保存标注", f"无法读取图片：\n{self._current_image_path}"
                )
                return
            H, W = img.shape[:2]

        class_names = self._get_class_names()

        # --- YOLO TXT ---
        yolo_lines: List[str] = []
        coco_shapes: List[dict] = []
        for rec in objs:
            # class id
            cls_id = self._class_id_of(class_names, rec.class_name)
            # mask may be None for very old records; skip if so
            mask = getattr(rec, "mask", None)
            if mask is None:
                continue
            yolo_lines.extend(mask_to_yolo_lines(mask, cls_id))

            # COCO polygons
            polys = mask_to_coco_polygons(mask)
            for poly in polys:
                pts = []
                for j in range(0, len(poly), 2):
                    x = float(poly[j])
                    y = float(poly[j + 1])
                    pts.append([x, y])
                if len(pts) >= 3:
                    coco_shapes.append(
                        {
                            "label": rec.class_name,
                            "points": pts,
                            "group_id": None,
                            "shape_type": "polygon",
                            "flags": {},
                        }
                    )

        base, _ = osp.splitext(self._current_image_path)
        txt_path = base + ".txt"
        json_path = base + ".json"
        try:
            merge_yolo_seg(txt_path, yolo_lines, dedup=True)
            merge_coco_json(json_path, coco_shapes, self._current_image_path, H, W, dedup=True)
        except Exception as ex:
            QMessageBox.critical(self, "保存标注", f"保存失败：\n{ex}")
            return

        self.show_message(f"已保存当前图片标注：{os.path.basename(self._current_image_path)}")

    def on_clear_annotations_clicked(self):
        """
        Clear all annotations (frozen objects + pending mask) for the current image,
        and remove its label files (.txt/.json) on disk.
        """
        if self._current_image_path is None:
            QMessageBox.information(self, "清除标注", "请先加载一张图片。")
            return

        base_name = os.path.basename(self._current_image_path)
        reply = QMessageBox.question(
            self,
            "清除标注",
            f"确定清除当前图片的所有掩码标注，并删除对应标签文件？\n\n{base_name}",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        # Clear in-memory objects
        if hasattr(self.viewer, "clear_all_objects"):
            self.viewer.clear_all_objects()

        # Remove on-disk label files (YOLO txt + COCO/labelme json)
        base, _ = osp.splitext(self._current_image_path)
        txt_path = base + ".txt"
        json_path = base + ".json"
        for p in (txt_path, json_path):
            try:
                if osp.isfile(p):
                    os.remove(p)
            except Exception:
                # best-effort; ignore filesystem errors here
                pass

        self.show_message(f"已清除标注：{base_name}")

    def on_clear_folder_annotations_clicked(self):
        """
        Clear all annotation files (.txt and .json) for the current images folder,
        and clear in-memory annotations for the current image.
        """
        if not self._images_dir or not self._image_paths:
            QMessageBox.information(self, "清空文件夹标签", "当前没有已打开的图片文件夹。")
            return

        folder = self._images_dir
        count = len(self._image_paths)
        reply = QMessageBox.question(
            self,
            "清空文件夹标签",
            f"确定清空当前文件夹的所有标签文件（.txt / .json）？\n\n{folder}\n\n共 {count} 张图片。",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        # Delete per-image label files
        for path in self._image_paths:
            base, _ = osp.splitext(path)
            txt_path = base + ".txt"
            json_path = base + ".json"
            for p in (txt_path, json_path):
                try:
                    if osp.isfile(p):
                        os.remove(p)
                except Exception:
                    continue

        # Clear in-memory objects for current image (if any)
        if hasattr(self.viewer, "clear_all_objects"):
            self.viewer.clear_all_objects()

        self.show_message(f"已清空文件夹标签：{folder}")

    def open_folder(self):
        """
        Let the user pick an image folder from the UI, and
        populate the right-hand Images list from that folder.
        """
        start_dir = self._images_dir or os.getcwd()
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select image folder",
            start_dir,
        )
        if not folder:
            return
        paths = list_image_paths(folder)
        if not paths:
            QMessageBox.information(
                self, "Open Folder", f"No images found in:\n{folder}"
            )
            return

        # Update internal state
        self._images_dir = folder
        self._image_paths = paths

        # Rebuild image list
        self.image_list.clear()
        for p in self._image_paths:
            item = QListWidgetItem(osp.basename(p))
            item.setData(Qt.UserRole, p)
            self.image_list.addItem(item)

        # Reload classes.txt from this folder (or persist current classes)
        try:
            if not self._load_classes_from_file():
                self._save_classes_to_file()
        except Exception:
            pass

        # Load first image in folder
        self.select_image_index(0)

    def on_extract_frames_from_video(self):
        """
        Extract frames from a selected video into an output folder,
        then optionally load that folder as the current images_dir.
        """
        start_dir = self._images_dir or os.getcwd()

        video_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select video file",
            start_dir,
            "Video Files (*.mp4 *.avi *.mov *.mkv *.wmv *.m4v);;All Files (*)",
        )
        if not video_path:
            return

        output_dir = QFileDialog.getExistingDirectory(
            self,
            "Select output folder for frames",
            start_dir,
        )
        if not output_dir:
            return

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            QMessageBox.critical(self, "Extract Frames", f"无法打开视频文件：\n{video_path}")
            return

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        dlg = QProgressDialog("Extracting frames...", None, 0, total if total > 0 else 0, self)
        dlg.setWindowTitle("Extract Frames")
        dlg.setWindowModality(Qt.ApplicationModal)
        dlg.setCancelButton(None)
        dlg.setAutoClose(True)
        dlg.setAutoReset(True)
        dlg.setMinimumDuration(0)
        dlg.setValue(0)

        QApplication.setOverrideCursor(Qt.WaitCursor)
        count = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                filename = os.path.join(output_dir, f"frame_{count:05d}.jpg")
                cv2.imwrite(filename, frame)
                count += 1
                if total > 0:
                    dlg.setValue(min(count, total))
                else:
                    dlg.setLabelText(f"Extracting frame {count}...")
                QApplication.processEvents()

            if total > 0:
                dlg.setValue(total)
        finally:
            cap.release()
            dlg.close()
            QApplication.restoreOverrideCursor()

        if count == 0:
            QMessageBox.information(self, "Extract Frames", "没有导出任何帧。")
            return

        reply = QMessageBox.question(
            self,
            "Extract Frames",
            f"已从视频导出 {count} 帧到：\n{output_dir}\n\n是否加载该文件夹进行标注？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if reply != QMessageBox.Yes:
            return

        # Reuse the same logic as open_folder but with a known folder.
        paths = list_image_paths(output_dir)
        if not paths:
            QMessageBox.information(
                self, "Open Folder", f"No images found in:\n{output_dir}"
            )
            return

        self._images_dir = output_dir
        self._image_paths = paths

        self.image_list.clear()
        for p in self._image_paths:
            item = QListWidgetItem(osp.basename(p))
            item.setData(Qt.UserRole, p)
            self.image_list.addItem(item)

        try:
            if not self._load_classes_from_file():
                self._save_classes_to_file()
        except Exception:
            pass

        self.select_image_index(0)

    # ---------- helpers: class list persistence ----------

    def _get_class_names(self) -> List[str]:
        return [self.class_list.item(i).text() for i in range(self.class_list.count())]

    def _class_id_of(self, class_names: List[str], name: str) -> int:
        try:
            return class_names.index(name)
        except ValueError:
            return 0

    def _classes_file_path(self) -> str:
        base = self._images_dir if self._images_dir else os.getcwd()
        return osp.join(base, "classes.txt")

    def _set_class_list(self, names: List[str]):
        self.class_list.clear()
        for n in names:
            if n and isinstance(n, str):
                self.class_list.addItem(n)
        self.class_list.clearSelection()

    def _load_classes_from_file(self) -> bool:
        path = self._classes_file_path()
        if not osp.isfile(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                names = [ln.strip() for ln in f if ln.strip()]
            if names:
                self._set_class_list(names)
                return True
            return False
        except Exception:
            return False

    def _save_classes_to_file(self):
        path = self._classes_file_path()
        names = self._get_class_names()
        try:
            with open(path, "w", encoding="utf-8") as f:
                for n in names:
                    f.write(n + "\n")
        except Exception:
            pass

    # ---------- helpers: frames & prompts ----------

    def _all_frame_paths(self) -> List[str]:
        return sorted([p for p in (self._image_paths or []) if osp.isfile(p)])

    def _collect_prompts_from_saved_objects(
        self,
    ) -> Tuple[List[Tuple[int, np.ndarray, np.ndarray]], Dict[int, int]]:
        """
        Returns:
            prompts: list of (obj_id, points Nx2 float32, labels N int32)
            obj_id_to_class_id: {obj_id -> class_id}
        Only objects with clicks are used.
        """
        saved_objs = self.viewer.get_history()
        class_names = self._get_class_names()

        prompts: List[Tuple[int, np.ndarray, np.ndarray]] = []
        obj_id_to_class_id: Dict[int, int] = {}
        next_id = 1

        for rec in saved_objs:
            if not rec.clicks:
                continue
            pts = np.array([(c.x, c.y) for c in rec.clicks], dtype=np.float32)
            lbs = np.array([c.label for c in rec.clicks], dtype=np.int32)
            prompts.append((next_id, pts, lbs))
            obj_id_to_class_id[next_id] = self._class_id_of(class_names, rec.class_name)
            next_id += 1

        return prompts, obj_id_to_class_id

    def _init_propagation(self, helper: Sam2Helper, first_image_path: str) -> bool:
        img = cv2.imread(first_image_path, cv2.IMREAD_COLOR)
        if img is None:
            QMessageBox.critical(self, "Propagate", f"Failed to read: {first_image_path}")
            return False
        try:
            helper.load_first(img)
            return True
        except Exception as ex:
            QMessageBox.critical(self, "Propagate", f"Failed to load first frame:\n{ex}")
            return False

    def _propagate_blocking(
        self,
        helper: Sam2Helper,
        frames: List[str],
        obj_id_to_class_id: Dict[int, int],
        class_names: List[str],
    ) -> int:
        """
        Run propagation with a modal progress dialog; returns number of frames written.
        """
        total = len(frames)
        dlg = QProgressDialog("Starting...", None, 0, total, self)
        dlg.setWindowTitle("Propagating")
        dlg.setWindowModality(Qt.ApplicationModal)
        dlg.setCancelButton(None)
        dlg.setAutoClose(True)
        dlg.setAutoReset(True)
        dlg.setMinimumDuration(0)
        dlg.setValue(0)

        QApplication.setOverrideCursor(Qt.WaitCursor)

        use_cuda = False
        try:
            import torch

            use_cuda = torch.cuda.is_available()
        except Exception:
            pass

        if use_cuda:
            import torch

            ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        else:
            from contextlib import nullcontext

            ctx = nullcontext()

        wrote = 0
        try:
            with ctx:
                for idx, path in enumerate(frames, 1):
                    dlg.setLabelText(
                        f"Processing {os.path.basename(path)} ({idx}/{total})..."
                    )
                    dlg.setValue(idx - 1)
                    QApplication.processEvents()

                    frame = cv2.imread(path, cv2.IMREAD_COLOR)
                    if frame is None:
                        continue

                    try:
                        out_obj_ids, out_mask_logits = helper.track(frame)
                    except Exception as ex:
                        self.show_message(
                            f"Tracking failed on {os.path.basename(path)}: {ex}"
                        )
                        continue

                    # --- YOLO TXT ---
                    yolo_lines: List[str] = []
                    for i, obj_id in enumerate(out_obj_ids):
                        logits = out_mask_logits[i]
                        if hasattr(logits, "shape") and getattr(logits, "ndim", 0) == 3:
                            m = (logits[0] > 0).detach().cpu().numpy().astype(np.uint8)
                        else:
                            m = (logits > 0).detach().cpu().numpy().astype(np.uint8)
                        class_id = obj_id_to_class_id.get(int(obj_id), 0)
                        yolo_lines.extend(mask_to_yolo_lines(m, class_id))

                    txt_path = osp.splitext(path)[0] + ".txt"
                    merge_yolo_seg(txt_path, yolo_lines, dedup=True)

                    # --- COCO/labelme-style JSON ---
                    H, W = frame.shape[:2]
                    coco_shapes: List[dict] = []
                    for i, obj_id in enumerate(out_obj_ids):
                        logits = out_mask_logits[i]
                        if hasattr(logits, "shape") and getattr(logits, "ndim", 0) == 3:
                            m = (logits[0] > 0).detach().cpu().numpy().astype(np.uint8)
                        else:
                            m = (logits > 0).detach().cpu().numpy().astype(np.uint8)
                        class_idx = obj_id_to_class_id.get(int(obj_id), 0)
                        label = (
                            class_names[class_idx]
                            if 0 <= class_idx < len(class_names)
                            else str(class_idx)
                        )
                        polys = mask_to_coco_polygons(m)
                        for poly in polys:
                            pts = []
                            for j in range(0, len(poly), 2):
                                x = float(poly[j])
                                y = float(poly[j + 1])
                                pts.append([x, y])
                            if len(pts) >= 3:
                                coco_shapes.append(
                                    {
                                        "label": label,
                                        "points": pts,
                                        "group_id": None,
                                        "shape_type": "polygon",
                                        "flags": {},
                                    }
                                )

                    json_path = osp.splitext(path)[0] + ".json"
                    merge_coco_json(json_path, coco_shapes, path, H, W, dedup=True)
                    wrote += 1

                    dlg.setValue(idx)
                    QApplication.processEvents()

            dlg.setValue(total)
        finally:
            dlg.close()
            QApplication.restoreOverrideCursor()

        return wrote
