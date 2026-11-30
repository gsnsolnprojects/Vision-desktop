"""Train/val split + bounding-box-aware augmentation up to a target image count.

Pure OpenCV/NumPy (no extra packages): every effect can be switched on/off by the operator,
geometric effects move the boxes with the pixels, and boxes pushed mostly out of frame are dropped.

The split happens BEFORE augmentation and only the training part is augmented, so the
validation score is measured on untouched photos (no near-duplicates leaking into it).
"""

from __future__ import annotations

import json
import os
import random
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .store import Box, DatasetError, DatasetStore, _atomic_write_text, format_labels, now_iso, read_labels

# key -> (label, description, default on?)
AUGMENTATIONS: dict[str, tuple[str, str, bool]] = {
    "flip_h": ("Horizontal flip", "Mirror left-right. Turn off if left/right orientation matters.", True),
    "flip_v": ("Vertical flip", "Mirror top-bottom. Turn off if parts always face the same way up.", False),
    "rotate90": ("90° rotations", "Rotate by 90/180/270°. Only if parts can arrive in any orientation.", False),
    "rotate": ("Small rotation (±15°)", "Slight tilts, as on a real conveyor.", True),
    "scale_shift": ("Zoom & shift", "Parts slightly bigger/smaller and off-centre.", True),
    "brightness_contrast": ("Brightness & contrast", "Lighting changes during the day.", True),
    "hue_saturation": ("Colour shift", "Small colour changes. Turn off if colour itself defines a defect.", False),
    "blur": ("Light blur", "Small focus or motion blur.", True),
    "noise": ("Sensor noise", "Grain from low light or high gain.", True),
}

TRAIN_MAX_SIDE = 1280  # builds are stored at most this big: faster training, plenty for imgsz <= 1280
MIN_BOX_VISIBLE = 0.35  # drop a box when less than this share of it remains in the frame
FILL = (114, 114, 114)  # YOLO's padding grey for areas revealed by rotation/shift


@dataclass(slots=True)
class BuildRequest:
    val_percent: int = 20
    target_train: int = 1000
    augmentations: dict[str, bool] | None = None
    seed: int = 0


def normalize_augmentations(selected: dict[str, bool] | None) -> dict[str, bool]:
    base = {k: v[2] for k, v in AUGMENTATIONS.items()}
    if selected:
        base.update({k: bool(v) for k, v in selected.items() if k in AUGMENTATIONS})
    return base


def _resize_max(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)


def _boxes_to_corners(boxes: list[Box], w: int, h: int) -> np.ndarray:
    """(N, 4, 2) pixel corners of each box."""
    out = np.zeros((len(boxes), 4, 2), dtype=np.float32)
    for i, b in enumerate(boxes):
        x1, y1 = (b.cx - b.w / 2) * w, (b.cy - b.h / 2) * h
        x2, y2 = (b.cx + b.w / 2) * w, (b.cy + b.h / 2) * h
        out[i] = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    return out


def _corners_to_boxes(corners: np.ndarray, classes: list[int], w: int, h: int, orig_areas: np.ndarray) -> list[Box]:
    out = []
    for i, c in enumerate(corners):
        x1, y1 = c[:, 0].min(), c[:, 1].min()
        x2, y2 = c[:, 0].max(), c[:, 1].max()
        cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if cx2 - cx1 < 2 or cy2 - cy1 < 2:
            continue
        full = max((x2 - x1) * (y2 - y1), 1e-6)
        if (cx2 - cx1) * (cy2 - cy1) / full < MIN_BOX_VISIBLE or orig_areas[i] <= 0:
            continue
        out.append(Box(classes[i], (cx1 + cx2) / 2 / w, (cy1 + cy2) / 2 / h, (cx2 - cx1) / w, (cy2 - cy1) / h))
    return out


def augment_one(img: np.ndarray, boxes: list[Box], enabled: dict[str, bool], rng: random.Random) -> tuple[np.ndarray, list[Box]]:
    """One random augmentation of an image + its boxes, using only the enabled effects."""
    h, w = img.shape[:2]
    corners = _boxes_to_corners(boxes, w, h)
    classes = [b.cls for b in boxes]
    areas = np.array([b.w * b.h for b in boxes], dtype=np.float32)

    # --- exact geometric ops (no interpolation) ---
    if enabled.get("flip_h") and rng.random() < 0.5:
        img = img[:, ::-1]
        corners[..., 0] = w - corners[..., 0]
    if enabled.get("flip_v") and rng.random() < 0.5:
        img = img[::-1, :]
        corners[..., 1] = h - corners[..., 1]
    if enabled.get("rotate90"):
        k = rng.randint(0, 3)
        for _ in range(k):  # 90° clockwise: (x, y) -> (h - y, x)
            img = np.rot90(img, -1)
            corners = np.stack([h - corners[..., 1], corners[..., 0]], axis=-1)
            w, h = h, w
    img = np.ascontiguousarray(img)

    # --- one affine warp for rotation + zoom + shift ---
    angle = rng.uniform(-15, 15) if enabled.get("rotate") and rng.random() < 0.7 else 0.0
    scale, tx, ty = 1.0, 0.0, 0.0
    if enabled.get("scale_shift") and rng.random() < 0.7:
        scale = rng.uniform(0.8, 1.2)
        tx, ty = rng.uniform(-0.1, 0.1) * w, rng.uniform(-0.1, 0.1) * h
    if angle or scale != 1.0 or tx or ty:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        m[:, 2] += (tx, ty)
        img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=FILL)
        if len(corners):
            pts = corners.reshape(-1, 2)
            pts = np.hstack([pts, np.ones((len(pts), 1), np.float32)]) @ m.T
            corners = pts.reshape(-1, 4, 2).astype(np.float32)

    # --- photometric ---
    if enabled.get("brightness_contrast") and rng.random() < 0.7:
        alpha = rng.uniform(0.75, 1.25)  # contrast
        beta = rng.uniform(-30, 30)  # brightness
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    if enabled.get("hue_saturation") and rng.random() < 0.5:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + rng.randint(-8, 8)) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.7, 1.3), 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if enabled.get("blur") and rng.random() < 0.25:
        k = rng.choice((3, 5))
        img = cv2.GaussianBlur(img, (k, k), 0) if rng.random() < 0.5 else _motion_blur(img, k)
    if enabled.get("noise") and rng.random() < 0.3:
        sigma = rng.uniform(3, 10)
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, sigma, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return img, _corners_to_boxes(corners, classes, w, h, areas)


def _motion_blur(img: np.ndarray, k: int) -> np.ndarray:
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, kernel)


def draw_boxes(img: np.ndarray, boxes: list[Box], classes: list[str]) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    for b in boxes:
        x1, y1 = int((b.cx - b.w / 2) * w), int((b.cy - b.h / 2) * h)
        x2, y2 = int((b.cx + b.w / 2) * w), int((b.cy + b.h / 2) * h)
        cv2.rectangle(out, (x1, y1), (x2, y2), (94, 197, 34), max(2, w // 400))
        label = classes[b.cls] if 0 <= b.cls < len(classes) else str(b.cls)
        cv2.putText(out, label, (x1 + 3, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, max(0.5, w / 1600), (94, 197, 34), 2, cv2.LINE_AA)
    return out


class BuildJob:
    def __init__(self, ds_id: str, build_id: str) -> None:
        self.id = build_id
        self.ds_id = ds_id
        self.kind = "build"
        self.status = "running"  # running | done | failed | cancelled
        self.done = 0
        self.total = 0
        self.message = "Preparing…"
        self.error: str | None = None
        self.result: dict | None = None
        self.started_at = now_iso()
        self.cancel = threading.Event()

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "datasetId": self.ds_id,
            "status": self.status,
            "progress": (self.done / self.total) if self.total else 0.0,
            "done": self.done,
            "total": self.total,
            "message": self.message,
            "error": self.error,
            "result": self.result,
            "startedAt": self.started_at,
        }


Item = tuple[Path, list[Box]]


def _val_target(n_with: int, val_percent: float) -> int:
    """How many photos containing a class go to validation: its share, at least 2 when possible,
    and always leaving most of them (at least 1, normally the bigger part) for training."""
    if val_percent <= 0 or n_with < 2:
        return 0
    want = max(int(round(n_with * val_percent / 100)), 2 if n_with >= 5 else 1)
    return min(want, max(1, n_with // 2))


def split_items(items: list[Item], val_percent: float, n_classes: int, rnd: random.Random) -> tuple[list[Item], list[Item]]:
    """Train/val split that gives every class its fair share of validation photos.

    Classes are handled rarest first. For each, photos containing it are moved to validation until
    the class reaches its share, preferring photos whose other classes already have enough (so a
    common class like "product" is topped up with plain good-part photos, not more defect photos).
    Any remaining room up to the overall share is filled the same way.
    """
    items = list(items)
    rnd.shuffle(items)
    n_val = max(1, int(round(len(items) * val_percent / 100))) if val_percent > 0 else 0
    n_val = min(n_val, len(items) - 1)
    if n_val <= 0:
        return [], items

    present = [{b.cls for b in boxes if 0 <= b.cls < n_classes} for _, boxes in items]
    with_class = [sum(1 for s in present if c in s) for c in range(n_classes)]
    target = [_val_target(with_class[c], val_percent) for c in range(n_classes)]
    in_val = [0] * n_classes
    chosen: set[int] = set()

    def cost(i: int) -> tuple[int, int]:
        # Fewer classes that are already full = better; then fewer classes overall.
        s = present[i]
        return (sum(1 for c in s if in_val[c] >= target[c]), len(s))

    def take(i: int) -> None:
        chosen.add(i)
        for c in present[i]:
            in_val[c] += 1

    for c in sorted(range(n_classes), key=lambda k: (with_class[k], k)):
        while in_val[c] < target[c]:
            cands = [i for i in range(len(items)) if i not in chosen and c in present[i]]
            if not cands:
                break
            take(min(cands, key=cost))  # stable: ties keep the shuffled order
    while len(chosen) < n_val:
        rest = [i for i in range(len(items)) if i not in chosen]
        if not rest:
            break
        take(min(rest, key=cost))

    val = [items[i] for i in range(len(items)) if i in chosen]
    train = [items[i] for i in range(len(items)) if i not in chosen]
    return val, train


def split_counts(val: list[Item], train: list[Item], n_classes: int) -> dict:
    """Photos containing each class, per split (what the Augment step shows)."""

    def count(group: list[Item]) -> list[int]:
        out = [0] * n_classes
        for _, boxes in group:
            for c in {b.cls for b in boxes if 0 <= b.cls < n_classes}:
                out[c] += 1
        return out

    return {"trainPhotos": count(train), "valPhotos": count(val)}


def labelled_items(store: DatasetStore, ds_id: str) -> list[Item]:
    d = store.dir(ds_id)
    items = []
    for p in sorted((d / "images").glob("*.jpg")):
        boxes = read_labels(d / "labels" / f"{p.stem}.txt")
        if boxes is not None:
            items.append((p, boxes))
    return items


def split_preview(store: DatasetStore, ds_id: str, val_percent: float) -> dict:
    classes = store.read_meta(ds_id)["classes"]
    items = labelled_items(store, ds_id)
    if len(items) < 2:
        return {"classes": classes, "trainImages": len(items), "valImages": 0, "trainPhotos": [0] * len(classes), "valPhotos": [0] * len(classes)}
    val, train = split_items(items, val_percent, len(classes), random.Random(0))
    return {"classes": classes, "trainImages": len(train), "valImages": len(val), **split_counts(val, train, len(classes))}


def run_build(store: DatasetStore, ds_id: str, req: BuildRequest, job: BuildJob, on_done: Callable[[BuildJob], None] | None = None) -> None:
    """Split, copy val, augment train up to the target, write data.yaml. Runs in a worker thread."""
    d = store.dir(ds_id)
    meta = store.read_meta(ds_id)
    classes = meta["classes"]
    out = d / "builds" / job.id
    try:
        if not classes:
            raise DatasetError("Add at least one class and label the images first.")
        items = labelled_items(store, ds_id)
        if len(items) < 5:
            raise DatasetError("Label at least 5 images before building a training set.")

        rnd = random.Random(req.seed or int(time.time()))
        val, train = split_items(items, req.val_percent, len(classes), rnd)
        target = max(req.target_train, len(train))
        extra = target - len(train)
        enabled = normalize_augmentations(req.augmentations)

        for split in ("train", "val"):
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)

        job.total = len(val) + len(train) + extra
        job.message = "Copying originals…"
        lock = threading.Lock()

        def save(split: str, name: str, img: np.ndarray, boxes: list[Box]) -> None:
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not ok:
                raise RuntimeError("JPEG encode failed")
            (out / "images" / split / f"{name}.jpg").write_bytes(jpg.tobytes())
            (out / "labels" / split / f"{name}.txt").write_text(format_labels(boxes), encoding="utf-8")
            with lock:
                job.done += 1

        def load(p: Path) -> np.ndarray:
            img = cv2.imread(str(p))
            if img is None:
                raise RuntimeError(f"Unreadable image {p.name}")
            return _resize_max(img, TRAIN_MAX_SIDE)

        # Originals (val untouched; train as-is), then augmented copies — all on every CPU core.
        workers = max(2, (os.cpu_count() or 4) - 1)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = []
            for split, group in (("val", val), ("train", train)):
                for p, boxes in group:
                    futures.append(pool.submit(lambda s=split, p=p, b=boxes: save(s, p.stem, load(p), b)))
            for f in futures:
                if job.cancel.is_set():
                    break
                f.result()

            job.message = f"Augmenting {extra} images…" if extra else "No augmentation needed"
            seeds = [rnd.randrange(1 << 30) for _ in range(extra)]

            def make(i: int) -> None:
                if job.cancel.is_set():
                    return
                p, boxes = train[i % len(train)]  # round-robin: every photo gets a fair share
                r = random.Random(seeds[i])
                img, new_boxes = augment_one(load(p), boxes, enabled, r)
                save("train", f"{p.stem}_aug{i:05d}", img, new_boxes)

            for f in [pool.submit(make, i) for i in range(extra)]:
                f.result()

        if job.cancel.is_set():
            job.status, job.message = "cancelled", "Cancelled"
            shutil.rmtree(out, ignore_errors=True)
            return

        yaml = "path: " + out.as_posix() + "\ntrain: images/train\nval: images/val\nnames:\n" + "".join(
            f"  {i}: {_yaml_str(n)}\n" for i, n in enumerate(classes)
        )
        _atomic_write_text(out / "data.yaml", yaml)
        info = {
            "id": job.id,
            "createdAt": now_iso(),
            "classes": classes,
            "trainImages": len(train) + extra,
            "trainOriginals": len(train),
            "valImages": len(val),
            "augmentations": enabled,
            "valPercent": req.val_percent,
            **split_counts(val, train, len(classes)),
        }
        _atomic_write_text(out / "build.json", json.dumps(info, indent=2))
        job.result = info
        job.status, job.message = "done", f"Ready: {info['trainImages']} training + {info['valImages']} validation images"
    except Exception as exc:
        job.status, job.error = "failed", str(exc)
        job.message = "Failed"
        shutil.rmtree(out, ignore_errors=True)
    finally:
        if on_done:
            on_done(job)


def _yaml_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def list_builds(store: DatasetStore, ds_id: str) -> list[dict]:
    out = []
    for b in (store.dir(ds_id) / "builds").glob("*/build.json"):
        try:
            out.append(json.loads(b.read_text(encoding="utf-8")))
        except Exception:
            continue
    return sorted(out, key=lambda x: x["createdAt"], reverse=True)


def preview_samples(store: DatasetStore, ds_id: str, selected: dict[str, bool] | None, count: int = 6) -> list[np.ndarray]:
    """A few augmented examples (boxes drawn) so the operator sees what each setting does."""
    d = store.dir(ds_id)
    classes = store.read_meta(ds_id)["classes"]
    labelled = [p for p in sorted((d / "images").glob("*.jpg")) if (d / "labels" / f"{p.stem}.txt").is_file()]
    if not labelled:
        raise DatasetError("Label some images first.")
    enabled = normalize_augmentations(selected)
    rnd = random.Random()
    out = []
    for i in range(count):
        p = rnd.choice(labelled)
        img = _resize_max(cv2.imread(str(p)), 640)
        img2, boxes = augment_one(img, read_labels(d / "labels" / f"{p.stem}.txt") or [], enabled, random.Random(rnd.randrange(1 << 30)))
        out.append(draw_boxes(img2, boxes, classes))
    return out


def new_build_id() -> str:
    return f"b_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"


__all__ = [
    "AUGMENTATIONS",
    "BuildJob",
    "BuildRequest",
    "augment_one",
    "list_builds",
    "new_build_id",
    "normalize_augmentations",
    "preview_samples",
    "run_build",
    "split_items",
    "split_preview",
]

