import random

import cv2
import numpy as np
import pytest

from visionm_engine.datasets import BuildJob, BuildRequest, DatasetError, DatasetStore, list_builds, run_build
from visionm_engine.datasets.augment import augment_one
from visionm_engine.datasets.store import Box, read_labels


def img_with_box(w=640, h=400, box=(100, 80, 260, 200)):
    img = np.full((h, w, 3), 200, np.uint8)
    x1, y1, x2, y2 = box
    img[y1:y2, x1:x2] = (30, 30, 200)
    return img, Box(0, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)


def test_dataset_lifecycle_and_class_delete_shifts_labels(tmp_path):
    s = DatasetStore(tmp_path)
    d = s.create("Terminals", ["product", "scratch", "dent"])
    ds = d["id"]
    img, _ = img_with_box()
    a = s.add_image(ds, img)["id"]
    s.put_labels(ds, a, [{"cls": 0, "cx": .5, "cy": .5, "w": .2, "h": .2}, {"cls": 1, "cx": .3, "cy": .3, "w": .1, "h": .1}, {"cls": 2, "cx": .7, "cy": .7, "w": .1, "h": .1}])
    assert s.summary(ds)["labelledCount"] == 1
    s.delete_class(ds, 1)  # remove "scratch": its box goes, "dent" becomes class 1
    assert s.read_meta(ds)["classes"] == ["product", "dent"]
    assert [b["cls"] for b in s.get_labels(ds, a)["boxes"]] == [0, 1]
    with pytest.raises(DatasetError):
        s.add_class(ds, "PRODUCT")  # case-insensitive duplicate
    # empty list = labelled with no objects; None = not labelled
    s.put_labels(ds, a, [])
    assert s.get_labels(ds, a) == {"labelled": True, "boxes": []}
    s.put_labels(ds, a, None)
    assert s.get_labels(ds, a)["labelled"] is False


def test_labels_are_clipped_to_image(tmp_path):
    s = DatasetStore(tmp_path)
    ds = s.create("x", ["a"])["id"]
    i = s.add_image(ds, img_with_box()[0])["id"]
    out = s.put_labels(ds, i, [{"cls": 0, "cx": 0.95, "cy": 0.5, "w": 0.2, "h": 0.2}])["boxes"][0]
    assert out["cx"] + out["w"] / 2 <= 1.0 + 1e-6


def _box_px(b, w, h):
    return ((b.cx - b.w / 2) * w, (b.cy - b.h / 2) * h, (b.cx + b.w / 2) * w, (b.cy + b.h / 2) * h)


def _red_bbox(img):
    m = (img[..., 2] > 150) & (img[..., 0] < 100)
    ys, xs = np.where(m)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


@pytest.mark.parametrize("effects", [{"flip_h": True}, {"flip_v": True}, {"rotate90": True}, {"rotate": True, "scale_shift": True}])
def test_geometric_augmentations_move_boxes_with_pixels(effects):
    img, box = img_with_box()
    for seed in range(8):
        out, boxes = augment_one(img, [box], effects, random.Random(seed))
        if not boxes:
            continue
        h, w = out.shape[:2]
        got = _box_px(boxes[0], w, h)
        exp = _red_bbox(out)
        # label box must enclose the red patch (rotation makes it a little loose, never tight-missing)
        assert got[0] <= exp[0] + 3 and got[1] <= exp[1] + 3 and got[2] >= exp[2] - 3 and got[3] >= exp[3] - 3, (effects, seed, got, exp)


def test_disabled_effects_are_never_applied():
    img, box = img_with_box()
    for seed in range(20):
        out, boxes = augment_one(img, [box], {}, random.Random(seed))  # everything off
        assert np.array_equal(out, img) and boxes == [box]


def test_build_split_counts_and_valid_labels(tmp_path):
    s = DatasetStore(tmp_path)
    ds = s.create("Terminals", ["product"])["id"]
    for i in range(10):
        img, box = img_with_box(box=(50 + i * 10, 60, 200 + i * 10, 220))
        iid = s.add_image(ds, img)["id"]
        s.put_labels(ds, iid, [box.to_json()])
    job = BuildJob(ds, "b_test")
    run_build(s, ds, BuildRequest(val_percent=20, target_train=40, augmentations={"flip_h": True, "rotate": True}, seed=1), job)
    assert job.status == "done", job.error
    out = s.dir(ds) / "builds" / "b_test"
    assert len(list((out / "images" / "val").glob("*.jpg"))) == 2
    assert len(list((out / "images" / "train").glob("*.jpg"))) == 40
    for f in (out / "labels" / "train").glob("*.txt"):
        for b in read_labels(f) or []:
            assert 0 <= b.cx - b.w / 2 + 1e-6 and b.cx + b.w / 2 <= 1 + 1e-6
    assert "names:" in (out / "data.yaml").read_text() and list_builds(s, ds)[0]["trainImages"] == 40
    # val images are untouched copies (no augmentation leaked into validation)
    for f in (out / "images" / "val").glob("*.jpg"):
        assert "_aug" not in f.name


def test_build_refuses_too_few_labelled_images(tmp_path):
    s = DatasetStore(tmp_path)
    ds = s.create("x", ["a"])["id"]
    s.add_image(ds, img_with_box()[0])
    job = BuildJob(ds, "b1")
    run_build(s, ds, BuildRequest(), job)
    assert job.status == "failed" and "at least 5" in job.error


def test_split_gives_every_class_its_share_of_validation():
    from pathlib import Path

    from visionm_engine.datasets import split_items

    def b(c):
        return Box(c, 0.5, 0.5, 0.1, 0.1)

    # 20 good parts + 20 of each of 3 defects (every photo also has the product box), like a real line.
    items = [(Path(f"g{i}.jpg"), [b(0)]) for i in range(20)]
    for d in (1, 2, 3):
        items += [(Path(f"d{d}_{i}.jpg"), [b(0), b(d)]) for i in range(20)]
    for seed in range(20):
        val, train = split_items(items, 20, 4, random.Random(seed))
        assert len(val) == 16 and len(train) == 64
        per = [sum(1 for _, bx in val if any(x.cls == c for x in bx)) for c in range(4)]
        assert per == [16, 4, 4, 4], (seed, per)

    # A rare class still gets at least one validation photo but keeps most for training.
    rare = [(Path(f"r{i}.jpg"), [b(0), b(1)]) for i in range(3)] + [(Path(f"p{i}.jpg"), [b(0)]) for i in range(37)]
    val, train = split_items(rare, 20, 2, random.Random(1))
    assert sum(1 for _, bx in val if any(x.cls == 1 for x in bx)) == 1
    assert sum(1 for _, bx in train if any(x.cls == 1 for x in bx)) == 2
    assert split_items(rare, 0, 2, random.Random(1))[0] == []


def test_export_zip_is_standard_yolo(tmp_path):
    import zipfile

    s = DatasetStore(tmp_path / "data")
    ds = s.create("Caps", ["cap", "crack"])["id"]
    with pytest.raises(DatasetError):
        s.export_zip(ds, tmp_path / "empty.zip")  # no photos yet
    img, box = img_with_box()
    a, b, c = (s.add_image(ds, img)["id"] for _ in range(3))
    s.put_labels(ds, a, [box.to_json()])
    s.put_labels(ds, b, [])  # labelled, no objects
    # c stays unlabelled
    out = s.export_zip(ds, tmp_path / "out" / "caps.zip")
    assert out["images"] == 3 and out["labelled"] == 2
    with zipfile.ZipFile(out["path"]) as z:
        names = set(z.namelist())
        assert {f"images/{i}.jpg" for i in (a, b, c)} <= names
        assert f"labels/{a}.txt" in names and f"labels/{b}.txt" in names and f"labels/{c}.txt" not in names
        assert z.read(f"labels/{b}.txt") == b""
        assert z.read("classes.txt").decode().split() == ["cap", "crack"]
        y = z.read("data.yaml").decode()
        assert "nc: 2" in y and '0: "cap"' in y
    only = s.export_zip(ds, tmp_path / "lab.zip", labelled_only=True)
    assert only["images"] == 2
    assert not (tmp_path / "out" / "caps.zip.part").exists()


def _write_jpg(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def test_load_roboflow_style_folder(tmp_path):
    from visionm_engine.datasets import load_yolo_dataset

    src = tmp_path / "Blister v3"
    img, box = img_with_box()
    for split, n in (("train", 3), ("valid", 1)):
        for i in range(n):
            _write_jpg(src / split / "images" / f"p{i}.jpg", img)
    (src / "train" / "labels").mkdir(parents=True)
    (src / "valid" / "labels").mkdir(parents=True)
    (src / "train" / "labels" / "p0.txt").write_text(f"1 {box.cx} {box.cy} {box.w} {box.h}\n")
    (src / "train" / "labels" / "p1.txt").write_text("0 0.1 0.1 0.3 0.1 0.3 0.4 0.1 0.4\n")  # polygon
    (src / "valid" / "labels" / "p0.txt").write_text("")  # labelled, nothing in it
    # train/p2 has no label -> unlabelled
    (src / "data.yaml").write_text("train: ../train/images\nval: ../valid/images\nnc: 2\nnames: {0: good, 1: crack}\n")

    s = DatasetStore(tmp_path / "data")
    r = load_yolo_dataset(s, src)
    assert (r["images"], r["labelled"], r["boxes"]) == (4, 3, 2)
    assert r["classes"] == ["good", "crack"]
    summary = r["dataset"]
    assert summary["name"] == "Blister v3" and summary["imageCount"] == 4 and summary["labelledCount"] == 3
    poly = [b for i in s.list_images(summary["id"]) for b in s.get_labels(summary["id"], i["id"])["boxes"] if b["cls"] == 0]
    assert poly and abs(poly[0]["w"] - 0.2) < 1e-3 and abs(poly[0]["h"] - 0.3) < 1e-3
    assert not [p for p in (tmp_path / "data" / "datasets").iterdir() if p.name.startswith("load_")]


def test_load_round_trips_station_zip_and_unknown_classes(tmp_path):
    from visionm_engine.datasets import load_yolo_dataset

    s = DatasetStore(tmp_path / "data")
    ds = s.create("Caps", ["cap", "crack"])["id"]
    img, box = img_with_box()
    a = s.add_image(ds, img)["id"]
    s.add_image(ds, img)
    s.put_labels(ds, a, [box.to_json(), {**box.to_json(), "cls": 1}])
    z = s.export_zip(ds, tmp_path / "caps.zip")["path"]
    r = load_yolo_dataset(s, z, "Caps again")
    assert (r["images"], r["labelled"], r["boxes"], r["classes"]) == (2, 1, 2, ["cap", "crack"])
    assert r["dataset"]["name"] == "Caps again"

    flat = tmp_path / "flat"
    _write_jpg(flat / "x.jpg", img)
    (flat / "x.txt").write_text("3 0.5 0.5 0.2 0.2\n")  # no class names anywhere
    r = load_yolo_dataset(s, flat)
    assert r["classes"] == ["class_0", "class_1", "class_2", "class_3"] and r["labelled"] == 1


def test_load_rejects_bad_input(tmp_path):
    import zipfile

    from visionm_engine.datasets import load_yolo_dataset

    s = DatasetStore(tmp_path / "data")
    with pytest.raises(DatasetError):
        load_yolo_dataset(s, tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(DatasetError):
        load_yolo_dataset(s, tmp_path / "empty")
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(DatasetError):
        load_yolo_dataset(s, evil)
    assert not (tmp_path / "data" / "escape.txt").exists() and s.list() == []
