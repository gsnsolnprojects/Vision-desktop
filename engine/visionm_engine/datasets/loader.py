"""Load an existing YOLO dataset (folder or .zip) from disk as a new station dataset.

Understands the common YOLO layouts:
    images/ + labels/                         (Vision-M Station download, plain YOLO)
    train|valid|val|test/images + .../labels  (Roboflow, Ultralytics)
    images/train + labels/train               (Ultralytics "split by folder")
    photo.jpg next to photo.txt               (flat folder)
Class names come from data.yaml (list or {id: name}) or classes.txt; otherwise class_0, class_1, ...
Segmentation polygons ("cls x1 y1 x2 y2 ...") become their bounding box.
Photos without a label file are added as "not labelled".
"""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .store import IMPORT_EXTENSIONS, MAX_NAME, DatasetError, DatasetStore

MAX_IMAGES = 20000
MAX_ZIP_BYTES = 20 * 1024**3


def _extract_zip(src: Path, dest: Path) -> None:
    try:
        with zipfile.ZipFile(src) as z:
            total = 0
            root = dest.resolve()
            for info in z.infolist():
                total += info.file_size
                if total > MAX_ZIP_BYTES:
                    raise DatasetError("This ZIP is too large to load (over 20 GB unpacked).")
                target = (dest / info.filename).resolve()
                if root not in target.parents and target != root:
                    raise DatasetError("This ZIP contains unsafe file paths and was not loaded.")
            z.extractall(dest)
    except zipfile.BadZipFile as exc:
        raise DatasetError("This file is not a valid ZIP.") from exc


def _read_class_names(root: Path) -> list[str] | None:
    """data.yaml / data.yml / dataset.yaml (shallowest first), else classes.txt / obj.names."""
    import yaml

    def shallow(pattern: str) -> list[Path]:
        return sorted(root.rglob(pattern), key=lambda p: (len(p.relative_to(root).parts), str(p)))

    for y in shallow("*.yaml") + shallow("*.yml"):
        try:
            data = yaml.safe_load(y.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        names = data.get("names") if isinstance(data, dict) else None
        if isinstance(names, list) and names:
            return [str(n) for n in names]
        if isinstance(names, dict) and names:
            try:
                keyed = {int(k): str(v) for k, v in names.items()}
            except (TypeError, ValueError):
                continue
            return [keyed.get(i, f"class_{i}") for i in range(max(keyed) + 1)]
    for name in ("classes.txt", "obj.names"):
        for f in shallow(name):
            lines = [ln.strip() for ln in f.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            if lines:
                return lines
    return None


def _label_for(img: Path, root: Path) -> Path | None:
    """YOLO convention: replace the last 'images' folder in the path with 'labels'; else a .txt next to it."""
    rel = list(img.relative_to(root).parts)
    for i in range(len(rel) - 2, -1, -1):
        if rel[i].lower() == "images":
            cand = root.joinpath(*rel[:i], "labels", *rel[i + 1 :]).with_suffix(".txt")
            if cand.is_file():
                return cand
            break
    side = img.with_suffix(".txt")
    return side if side.is_file() else None


def _parse_label_file(path: Path) -> list[dict]:
    boxes = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            c = int(float(parts[0]))
            vals = [float(v) for v in parts[1:]]
        except ValueError:
            continue
        if len(vals) == 4:
            cx, cy, w, h = vals
        elif len(vals) >= 6 and len(vals) % 2 == 0:  # polygon -> bounding box
            xs, ys = vals[0::2], vals[1::2]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        else:
            continue
        if c >= 0:
            boxes.append({"cls": c, "cx": cx, "cy": cy, "w": w, "h": h})
    return boxes


def _clean_classes(names: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for i, n in enumerate(names):
        n = " ".join(str(n).split())[:MAX_NAME] or f"class_{i}"
        base, k = n, 2
        while n.lower() in seen:
            n = f"{base[: MAX_NAME - 4]}_{k}"
            k += 1
        seen.add(n.lower())
        out.append(n)
    return out


def load_yolo_dataset(store: DatasetStore, src: str | Path, name: str | None = None) -> dict:
    src = Path(src)
    if not src.exists():
        raise DatasetError("That folder or file no longer exists.", 404)
    tmp: Path | None = None
    try:
        if src.is_file():
            if src.suffix.lower() != ".zip":
                raise DatasetError("Choose a folder or a .zip file.")
            tmp = Path(tempfile.mkdtemp(prefix="load_", dir=store.root))
            _extract_zip(src, tmp)
            root = tmp
        else:
            root = src

        images = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMPORT_EXTENSIONS
                        and "thumbs" not in (q.lower() for q in p.relative_to(root).parts))
        if not images:
            raise DatasetError("No photos found there. A YOLO dataset has an images folder (and a labels folder).")
        if len(images) > MAX_IMAGES:
            raise DatasetError(f"Too many photos ({len(images)}); the limit is {MAX_IMAGES}.")

        pairs = [(img, _label_for(img, root)) for img in images]
        parsed = {img: _parse_label_file(lbl) if lbl else None for img, lbl in pairs}
        max_cls = max((b["cls"] for boxes in parsed.values() if boxes for b in boxes), default=-1)
        classes = _read_class_names(root) or []
        classes += [f"class_{i}" for i in range(len(classes), max_cls + 1)]
        classes = _clean_classes(classes)

        ds_name = name or (src.stem if src.is_file() else src.name) or "Loaded dataset"
        ds = store.create(ds_name[:MAX_NAME], classes)
        ds_id = ds["id"]
        added = labelled = boxes_total = 0
        skipped: list[str] = []
        for img_path, boxes in parsed.items():
            data = np.fromfile(str(img_path), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None:
                skipped.append(img_path.name)
                continue
            new_id = store.add_image(ds_id, img)["id"]
            added += 1
            if boxes is not None:
                saved = store.put_labels(ds_id, new_id, boxes)
                labelled += 1
                boxes_total += len(saved["boxes"])
        if added == 0:
            store.delete(ds_id)
            raise DatasetError("None of the photos could be read.")
        return {
            "dataset": store.summary(ds_id),
            "images": added,
            "labelled": labelled,
            "boxes": boxes_total,
            "classes": classes,
            "skipped": skipped,
        }
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
