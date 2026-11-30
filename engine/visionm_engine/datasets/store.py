"""Local datasets for training: captured/imported images, box labels and classes.

Layout (plain files, standard YOLO, portable):

    <data_dir>/datasets/<id>/
        dataset.json          name, classes, timestamps
        images/<img>.jpg      full-resolution photos
        thumbs/<img>.jpg      320 px thumbnails for fast grids
        labels/<img>.txt      YOLO "cls cx cy w h" (normalised); an EMPTY file = "no objects";
                              no file = not labelled yet
        builds/<build>/       augmented train/val sets + data.yaml (see augment.py)
        trainings/<train>/    Ultralytics output (see training.py)

All writes go to a temp file and are renamed into place, so a crash never leaves half a file.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

THUMB_WIDTH = 320
JPEG_QUALITY = 95
IMPORT_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MAX_CLASSES = 100
MAX_NAME = 60


class DatasetError(RuntimeError):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


@dataclass(slots=True)
class Box:
    cls: int
    cx: float
    cy: float
    w: float
    h: float

    def to_json(self) -> dict:
        return {"cls": self.cls, "cx": self.cx, "cy": self.cy, "w": self.w, "h": self.h}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _safe_id(value: str) -> str:
    if not value or not all(c.isalnum() or c in "-_" for c in value):
        raise DatasetError("Invalid id", 400)
    return value


def _clean_name(name: str, what: str) -> str:
    n = " ".join((name or "").split())
    if not n:
        raise DatasetError(f"Enter a {what} name.")
    if len(n) > MAX_NAME:
        raise DatasetError(f"Keep the {what} name under {MAX_NAME} characters.")
    return n


def read_labels(path: Path) -> list[Box] | None:
    """None = not labelled yet; [] = labelled, no objects."""
    if not path.is_file():
        return None
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            c = int(parts[0])
            cx, cy, w, h = (float(v) for v in parts[1:])
        except ValueError:
            continue
        boxes.append(Box(c, cx, cy, w, h))
    return boxes


def format_labels(boxes: list[Box]) -> str:
    return "".join(f"{b.cls} {b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}\n" for b in boxes)


class DatasetStore:
    def __init__(self, data_dir: Path) -> None:
        self.root = data_dir / "datasets"
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()  # guards dataset.json and label rewrites

    # ---------- paths ----------

    def dir(self, ds_id: str) -> Path:
        d = self.root / _safe_id(ds_id)
        if not (d / "dataset.json").is_file():
            raise DatasetError("Dataset not found", 404)
        return d

    def _meta_path(self, ds_id: str) -> Path:
        return self.dir(ds_id) / "dataset.json"

    def read_meta(self, ds_id: str) -> dict:
        return json.loads(self._meta_path(ds_id).read_text(encoding="utf-8"))

    def _write_meta(self, ds_id: str, meta: dict) -> None:
        meta["updatedAt"] = now_iso()
        _atomic_write_text(self._meta_path(ds_id), json.dumps(meta, indent=2))

    # ---------- datasets ----------

    def create(self, name: str, classes: list[str] | None = None) -> dict:
        name = _clean_name(name, "dataset")
        cls = [_clean_name(c, "class") for c in (classes or [])]
        if len({c.lower() for c in cls}) != len(cls):
            raise DatasetError("Class names must be different.")
        ds_id = f"ds_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
        d = self.root / ds_id
        for sub in ("images", "thumbs", "labels", "builds", "trainings"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        meta = {"id": ds_id, "name": name, "classes": cls, "createdAt": now_iso(), "updatedAt": now_iso()}
        _atomic_write_text(d / "dataset.json", json.dumps(meta, indent=2))
        return self.summary(ds_id)

    def list(self) -> list[dict]:
        out = []
        for d in self.root.iterdir():
            if (d / "dataset.json").is_file():
                try:
                    out.append(self.summary(d.name))
                except Exception:
                    continue
        return sorted(out, key=lambda s: s["updatedAt"], reverse=True)

    def summary(self, ds_id: str) -> dict:
        d = self.dir(ds_id)
        meta = self.read_meta(ds_id)
        images = [p.stem for p in (d / "images").glob("*.jpg")]
        labelled = sum(1 for i in images if (d / "labels" / f"{i}.txt").is_file())
        return {**meta, "imageCount": len(images), "labelledCount": labelled}

    def rename(self, ds_id: str, name: str) -> dict:
        with self._lock:
            meta = self.read_meta(ds_id)
            meta["name"] = _clean_name(name, "dataset")
            self._write_meta(ds_id, meta)
        return self.summary(ds_id)

    def delete(self, ds_id: str) -> None:
        d = self.dir(ds_id)
        shutil.rmtree(d, ignore_errors=True)

    # ---------- classes ----------

    def add_class(self, ds_id: str, name: str) -> dict:
        name = _clean_name(name, "class")
        with self._lock:
            meta = self.read_meta(ds_id)
            if any(c.lower() == name.lower() for c in meta["classes"]):
                raise DatasetError(f'A class called "{name}" already exists.')
            if len(meta["classes"]) >= MAX_CLASSES:
                raise DatasetError(f"At most {MAX_CLASSES} classes.")
            meta["classes"].append(name)
            self._write_meta(ds_id, meta)
        return self.summary(ds_id)

    def rename_class(self, ds_id: str, index: int, name: str) -> dict:
        name = _clean_name(name, "class")
        with self._lock:
            meta = self.read_meta(ds_id)
            if not 0 <= index < len(meta["classes"]):
                raise DatasetError("Class not found", 404)
            if any(i != index and c.lower() == name.lower() for i, c in enumerate(meta["classes"])):
                raise DatasetError(f'A class called "{name}" already exists.')
            meta["classes"][index] = name
            self._write_meta(ds_id, meta)
        return self.summary(ds_id)

    def delete_class(self, ds_id: str, index: int) -> dict:
        """Removes the class and its boxes; higher class numbers shift down by one in every label file."""
        with self._lock:
            meta = self.read_meta(ds_id)
            if not 0 <= index < len(meta["classes"]):
                raise DatasetError("Class not found", 404)
            d = self.dir(ds_id)
            for f in (d / "labels").glob("*.txt"):
                boxes = read_labels(f) or []
                kept = [Box(b.cls - (1 if b.cls > index else 0), b.cx, b.cy, b.w, b.h) for b in boxes if b.cls != index]
                if len(kept) != len(boxes) or any(b.cls > index for b in boxes):
                    _atomic_write_text(f, format_labels(kept))
            meta["classes"].pop(index)
            self._write_meta(ds_id, meta)
        return self.summary(ds_id)

    # ---------- images ----------

    def _new_image_id(self) -> str:
        return f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"

    def add_image(self, ds_id: str, image: np.ndarray) -> dict:
        d = self.dir(ds_id)
        if image is None or image.size == 0:
            raise DatasetError("Empty image")
        img_id = self._new_image_id()
        ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise DatasetError("Could not encode image")
        _atomic_write_bytes(d / "images" / f"{img_id}.jpg", jpg.tobytes())
        self._write_thumb(d, img_id, image)
        with self._lock:
            meta = self.read_meta(ds_id)
            self._write_meta(ds_id, meta)  # bump updatedAt
        h, w = image.shape[:2]
        return {"id": img_id, "width": w, "height": h, "labelled": False, "boxCount": 0}

    def import_files(self, ds_id: str, paths: list[str]) -> dict:
        added, skipped = [], []
        for p in paths:
            src = Path(p)
            if src.suffix.lower() not in IMPORT_EXTENSIONS or not src.is_file():
                skipped.append(src.name)
                continue
            data = np.fromfile(str(src), dtype=np.uint8)  # handles non-ASCII Windows paths
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None:
                skipped.append(src.name)
                continue
            added.append(self.add_image(ds_id, img))
        return {"added": added, "skipped": skipped}

    def _write_thumb(self, d: Path, img_id: str, image: np.ndarray) -> None:
        h, w = image.shape[:2]
        th = max(1, int(round(h * THUMB_WIDTH / w)))
        small = cv2.resize(image, (THUMB_WIDTH, th), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            _atomic_write_bytes(d / "thumbs" / f"{img_id}.jpg", jpg.tobytes())

    def list_images(self, ds_id: str) -> list[dict]:
        d = self.dir(ds_id)
        out = []
        for p in sorted((d / "images").glob("*.jpg")):
            boxes = read_labels(d / "labels" / f"{p.stem}.txt")
            out.append({"id": p.stem, "labelled": boxes is not None, "boxCount": len(boxes or [])})
        return out

    def image_path(self, ds_id: str, img_id: str, thumb: bool = False) -> Path:
        d = self.dir(ds_id)
        p = d / ("thumbs" if thumb else "images") / f"{_safe_id(img_id)}.jpg"
        if not p.is_file():
            if thumb:  # regenerate a missing thumbnail on demand
                full = d / "images" / f"{img_id}.jpg"
                img = cv2.imread(str(full)) if full.is_file() else None
                if img is not None:
                    self._write_thumb(d, img_id, img)
                    return p
            raise DatasetError("Image not found", 404)
        return p

    def delete_image(self, ds_id: str, img_id: str) -> None:
        d = self.dir(ds_id)
        img_id = _safe_id(img_id)
        for sub, ext in (("images", ".jpg"), ("thumbs", ".jpg"), ("labels", ".txt")):
            (d / sub / f"{img_id}{ext}").unlink(missing_ok=True)

    # ---------- labels ----------

    def get_labels(self, ds_id: str, img_id: str) -> dict:
        d = self.dir(ds_id)
        boxes = read_labels(d / "labels" / f"{_safe_id(img_id)}.txt")
        return {"labelled": boxes is not None, "boxes": [b.to_json() for b in (boxes or [])]}

    def put_labels(self, ds_id: str, img_id: str, boxes: list[dict] | None) -> dict:
        """boxes=None clears the label (back to "not labelled"); [] = labelled with no objects."""
        d = self.dir(ds_id)
        img_id = _safe_id(img_id)
        if not (d / "images" / f"{img_id}.jpg").is_file():
            raise DatasetError("Image not found", 404)
        path = d / "labels" / f"{img_id}.txt"
        if boxes is None:
            path.unlink(missing_ok=True)
            return {"labelled": False, "boxes": []}
        n_cls = len(self.read_meta(ds_id)["classes"])
        clean: list[Box] = []
        for b in boxes:
            c = int(b["cls"])
            if not 0 <= c < n_cls:
                raise DatasetError(f"Unknown class {c}")
            cx, cy, w, h = (float(b[k]) for k in ("cx", "cy", "w", "h"))
            # Clip to the image and drop slivers.
            x1, y1 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
            x2, y2 = min(1.0, cx + w / 2), min(1.0, cy + h / 2)
            if x2 - x1 < 1e-3 or y2 - y1 < 1e-3:
                continue
            clean.append(Box(c, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
        _atomic_write_text(path, format_labels(clean))
        return {"labelled": True, "boxes": [b.to_json() for b in clean]}

    def class_counts(self, ds_id: str) -> dict:
        d = self.dir(ds_id)
        meta = self.read_meta(ds_id)
        counts = [0] * len(meta["classes"])
        for f in (d / "labels").glob("*.txt"):
            for b in read_labels(f) or []:
                if 0 <= b.cls < len(counts):
                    counts[b.cls] += 1
        return {"classes": meta["classes"], "boxes": counts}

    def export_zip(self, ds_id: str, dest: Path, labelled_only: bool = False) -> dict:
        """Write the dataset as a standard YOLO ZIP (images/, labels/, data.yaml, classes.txt).

        Unlabelled photos get no label file (same convention as inside the dataset);
        "no objects" photos get an empty one.
        """
        d = self.dir(ds_id)
        meta = self.read_meta(ds_id)
        classes = list(meta["classes"])
        images = sorted((d / "images").glob("*.jpg"))
        if labelled_only:
            images = [p for p in images if (d / "labels" / f"{p.stem}.txt").is_file()]
        if not images:
            raise DatasetError("Nothing to download yet: " + ("label some photos first." if labelled_only else "capture or import some photos first."))
        names = "\n".join(f"  {i}: {json.dumps(c)}" for i, c in enumerate(classes))
        data_yaml = (
            f"# {meta['name']} - exported from Vision-M Station {now_iso()}\n"
            "path: .\ntrain: images\nval: images\n"
            f"nc: {len(classes)}\nnames:\n{names}\n"
        )
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        labelled = 0
        try:
            with zipfile.ZipFile(tmp, "w") as z:
                for p in images:
                    z.write(p, f"images/{p.name}", compress_type=zipfile.ZIP_STORED)  # JPEGs don't compress further
                    lbl = d / "labels" / f"{p.stem}.txt"
                    if lbl.is_file():
                        z.write(lbl, f"labels/{p.stem}.txt", compress_type=zipfile.ZIP_DEFLATED)
                        labelled += 1
                z.writestr("data.yaml", data_yaml, compress_type=zipfile.ZIP_DEFLATED)
                z.writestr("classes.txt", "\n".join(classes) + ("\n" if classes else ""), compress_type=zipfile.ZIP_DEFLATED)
            tmp.replace(dest)
        except OSError as exc:
            tmp.unlink(missing_ok=True)
            raise DatasetError(f"Could not save the file: {exc}", 500) from exc
        return {"path": str(dest), "images": len(images), "labelled": labelled, "sizeBytes": dest.stat().st_size}
