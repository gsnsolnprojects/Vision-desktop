"""Training subprocess: `python -m visionm_engine.trainer <config.json>`.

Runs Ultralytics YOLO training in its own process (so a crash or out-of-memory can never take the
station engine down) and reports progress as one JSON object per line, prefixed with "VMTRAIN ".
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PREFIX = "VMTRAIN "


def emit(**event) -> None:
    sys.stdout.write(PREFIX + json.dumps(event, default=float) + "\n")
    sys.stdout.flush()


def _num(v):
    try:
        return round(float(v), 5)
    except Exception:
        return None


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    from ultralytics import YOLO

    t0 = time.time()
    state = {"epoch_start": time.time(), "batches": 0}

    def on_train_start(trainer) -> None:
        emit(event="start", epochs=int(trainer.epochs), batch=int(trainer.batch_size), imgsz=int(trainer.args.imgsz), device=str(trainer.device))

    def on_train_epoch_start(trainer) -> None:
        state["epoch_start"] = time.time()
        state["batches"] = 0

    def on_train_batch_end(trainer) -> None:
        state["batches"] += 1
        nb = len(trainer.train_loader) if getattr(trainer, "train_loader", None) else 0
        if nb and (state["batches"] % max(1, nb // 10) == 0 or state["batches"] == nb):
            emit(event="batch", epoch=int(trainer.epoch) + 1, batch=state["batches"], batches=nb)

    def on_fit_epoch_end(trainer) -> None:
        m = trainer.metrics or {}
        losses = {}
        try:
            names = list(trainer.loss_names)
            vals = trainer.tloss.tolist() if hasattr(trainer.tloss, "tolist") else [trainer.tloss]
            losses = {n: _num(v) for n, v in zip(names, vals)}
        except Exception:
            pass
        emit(
            event="epoch",
            epoch=int(trainer.epoch) + 1,
            epochs=int(trainer.epochs),
            seconds=round(time.time() - state["epoch_start"], 1),
            elapsed=round(time.time() - t0, 1),
            mAP50=_num(m.get("metrics/mAP50(B)")),
            mAP5095=_num(m.get("metrics/mAP50-95(B)")),
            precision=_num(m.get("metrics/precision(B)")),
            recall=_num(m.get("metrics/recall(B)")),
            boxLoss=losses.get("box_loss"),
            clsLoss=losses.get("cls_loss"),
            valBoxLoss=_num(m.get("val/box_loss")),
        )

    def on_train_end(trainer) -> None:
        emit(event="end", best=str(trainer.best), last=str(trainer.last), elapsed=round(time.time() - t0, 1))

    if cfg.get("resume"):
        model = YOLO(cfg["resume"])
    else:
        model = YOLO(cfg["base"])
    for name, fn in (
        ("on_train_start", on_train_start),
        ("on_train_epoch_start", on_train_epoch_start),
        ("on_train_batch_end", on_train_batch_end),
        ("on_fit_epoch_end", on_fit_epoch_end),
        ("on_train_end", on_train_end),
    ):
        model.add_callback(name, fn)

    if cfg.get("resume"):
        model.train(resume=True)
    else:
        model.train(
            data=cfg["data"],
            epochs=int(cfg["epochs"]),
            imgsz=int(cfg["imgsz"]),
            batch=cfg["batch"],  # -1 = largest batch that fits ~60% of GPU memory
            patience=int(cfg["patience"]),
            project=cfg["project"],
            name=cfg["name"],
            exist_ok=True,
            device=cfg.get("device", 0),
            workers=int(cfg.get("workers", 4)),
            cache=cfg.get("cache", "ram"),
            amp=True,
            plots=False,  # plots need a font download and add time; metrics are streamed instead
            verbose=False,
            seed=int(cfg.get("seed", 0)),
            deterministic=False,  # faster cuDNN kernels
            # The build already contains our augmentations; keep YOLO's own mild defaults except
            # the ones the operator turned off for a reason.
            fliplr=0.5 if cfg.get("allowFlipH", True) else 0.0,
            flipud=0.5 if cfg.get("allowFlipV", False) else 0.0,
            hsv_h=0.015 if cfg.get("allowHue", True) else 0.0,
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:
        emit(event="error", message=f"{type(exc).__name__}: {exc}")
        raise
