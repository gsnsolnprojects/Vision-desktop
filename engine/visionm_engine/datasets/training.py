"""Training jobs: launch the trainer subprocess, stream its progress, register the finished model."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

from .store import DatasetError, DatasetStore, _atomic_write_text, now_iso

log = logging.getLogger(__name__)

BASE_MODELS = {"yolov8s": "yolov8s.pt"}
PREFIX = "VMTRAIN "


class TrainingJob:
    def __init__(self, ds_id: str, train_id: str, params: dict, out_dir: Path) -> None:
        self.id = train_id
        self.kind = "train"
        self.ds_id = ds_id
        self.params = params
        self.out_dir = out_dir
        self.status = "starting"  # starting | running | done | failed | cancelled
        self.message = "Starting…"
        self.error: str | None = None
        self.epochs = int(params["epochs"])
        self.epoch = 0
        self.batch = 0
        self.batches = 0
        self.history: list[dict] = []
        self.model_id: str | None = None
        self.best_path: str | None = None
        self.started_at = now_iso()
        self.finished_at: str | None = None
        self.proc: subprocess.Popen | None = None
        self.cancel_requested = False
        self._t0 = time.time()

    def eta_seconds(self) -> float | None:
        done = [h["seconds"] for h in self.history[-5:] if h.get("seconds")]
        if not done or self.status != "running":
            return None
        return round(sum(done) / len(done) * max(0, self.epochs - self.epoch), 0)

    def to_json(self) -> dict:
        best = max((h.get("mAP50") or 0 for h in self.history), default=None)
        return {
            "id": self.id,
            "kind": self.kind,
            "datasetId": self.ds_id,
            "status": self.status,
            "message": self.message,
            "error": self.error,
            "epoch": self.epoch,
            "epochs": self.epochs,
            "batch": self.batch,
            "batches": self.batches,
            "progress": ((self.epoch + (self.batch / self.batches if self.batches else 0)) / self.epochs) if self.epochs else 0,
            "history": self.history,
            "bestMAP50": best,
            "etaSeconds": self.eta_seconds(),
            "params": self.params,
            "modelId": self.model_id,
            "startedAt": self.started_at,
            "finishedAt": self.finished_at,
        }

    def save(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(self.out_dir / "training.json", json.dumps(self.to_json(), indent=2))


class TrainingManager:
    """One training at a time (the GPU is shared with inspection)."""

    def __init__(self, store: DatasetStore, data_dir: Path, register_model: Callable[[Path, str, list[str], dict], str]) -> None:
        self.store = store
        self.base_dir = data_dir / "base_models"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._seed_base_models()
        self.register_model = register_model
        self._job: TrainingJob | None = None
        self._lock = threading.Lock()

    def _seed_base_models(self) -> None:
        """Copy the starting models shipped with the installer into the cache, so training works offline."""
        seed = os.environ.get("VISIONM_BASE_MODELS_SEED")
        if not seed or not Path(seed).is_dir():
            return
        for f in Path(seed).glob("*.pt"):
            dest = self.base_dir / f.name
            if not dest.is_file():
                try:
                    shutil.copy2(f, dest)
                except OSError as exc:
                    log.warning("Could not copy base model %s: %s", f.name, exc)

    @property
    def active(self) -> TrainingJob | None:
        j = self._job
        return j if j and j.status in ("starting", "running") else None

    def current(self) -> TrainingJob | None:
        return self._job

    def start(self, ds_id: str, build_id: str, params: dict) -> TrainingJob:
        d = self.store.dir(ds_id)
        data_yaml = d / "builds" / build_id / "data.yaml"
        if not data_yaml.is_file():
            raise DatasetError("That training set no longer exists. Build it again in the Augment step.", 404)
        build = json.loads((d / "builds" / build_id / "build.json").read_text(encoding="utf-8"))
        with self._lock:
            if self.active:
                raise DatasetError("A training is already running.", 409)
            train_id = f"t_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
            out = d / "trainings" / train_id
            aug = build.get("augmentations", {})
            cfg = {
                "data": str(data_yaml),
                "base": BASE_MODELS.get(params.get("base", "yolov8s"), "yolov8s.pt"),
                "epochs": int(params["epochs"]),
                "imgsz": int(params["imgsz"]),
                "batch": int(params.get("batch", -1)),
                "patience": int(params["patience"]),
                "project": str(d / "trainings"),
                "name": train_id,
                "workers": min(4, os.cpu_count() or 2),
                "cache": "ram",
                "allowFlipH": bool(aug.get("flip_h", True)),
                "allowFlipV": bool(aug.get("flip_v", False)),
                "allowHue": bool(aug.get("hue_saturation", True)),
            }
            job = TrainingJob(ds_id, train_id, {**params, "buildId": build_id, "classes": build["classes"]}, out)
            self._job = job
        self._launch(job, cfg)
        return job

    def resume(self, ds_id: str, train_id: str) -> TrainingJob:
        d = self.store.dir(ds_id)
        out = d / "trainings" / train_id
        last = out / "weights" / "last.pt"
        info_path = out / "training.json"
        if not last.is_file() or not info_path.is_file():
            raise DatasetError("Nothing to resume for this training.", 404)
        info = json.loads(info_path.read_text(encoding="utf-8"))
        with self._lock:
            if self.active:
                raise DatasetError("A training is already running.", 409)
            job = TrainingJob(ds_id, train_id, info["params"], out)
            job.history = info.get("history", [])
            job.epoch = len(job.history)
            self._job = job
        self._launch(job, {"resume": str(last)})
        return job

    def _launch(self, job: TrainingJob, cfg: dict) -> None:
        job.out_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = job.out_dir / "trainer_config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        engine_root = Path(__file__).resolve().parents[2]  # .../engine (so -m visionm_engine works from any cwd)
        env["PYTHONPATH"] = str(engine_root) + os.pathsep + env.get("PYTHONPATH", "")
        job.save()
        try:
            # cwd = base model cache, so yolov8s.pt (and the AMP check model) download once and are reused.
            job.proc = subprocess.Popen(
                [sys.executable, "-m", "visionm_engine.trainer", str(cfg_path)],
                cwd=str(self.base_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception as exc:
            job.status, job.error, job.message = "failed", str(exc), "Could not start training"
            job.save()
            return
        job.status, job.message = "running", "Loading data and base model (first time downloads YOLOv8s)…"
        threading.Thread(target=self._watch, args=(job,), name=f"train-{job.id}", daemon=True).start()

    def _watch(self, job: TrainingJob) -> None:
        log_path = job.out_dir / "train.log"
        best = None
        last_error = None
        tail: list[str] = []
        assert job.proc and job.proc.stdout
        with log_path.open("a", encoding="utf-8") as logf:
            for line in job.proc.stdout:
                logf.write(line)
                if not line.startswith(PREFIX):
                    tail = (tail + [line.rstrip()])[-15:]
                    continue
                try:
                    ev = json.loads(line[len(PREFIX):])
                except ValueError:
                    continue
                kind = ev.get("event")
                if kind == "start":
                    job.epochs = ev.get("epochs", job.epochs)
                    job.message = f"Training on {ev.get('device')} · batch {ev.get('batch')} · {ev.get('imgsz')} px"
                elif kind == "batch":
                    job.batch, job.batches = ev["batch"], ev["batches"]
                elif kind == "epoch":
                    job.epoch = ev["epoch"]
                    job.batch = 0
                    job.history = [h for h in job.history if h["epoch"] < ev["epoch"]] + [ev]
                    m = ev.get("mAP50")
                    job.message = f"Epoch {ev['epoch']}/{ev['epochs']}" + (f" · mAP50 {m * 100:.1f}%" if m is not None else "")
                    job.save()
                elif kind == "end":
                    best = ev.get("best")
                elif kind == "error":
                    last_error = ev.get("message")
        code = job.proc.wait()
        job.finished_at = now_iso()
        if job.cancel_requested:
            job.status, job.message = "cancelled", "Stopped. You can resume it from where it stopped."
        elif code == 0 and best and Path(best).is_file():
            try:
                params = job.params
                name = params.get("modelName") or f"{self.store.read_meta(job.ds_id)['name']} {job.id[2:10]}"
                metrics = {"mAP50": max((h.get("mAP50") or 0 for h in job.history), default=None)}
                last = job.history[-1] if job.history else {}
                metrics.update({"precision": last.get("precision"), "recall": last.get("recall"), "mAP5095": last.get("mAP5095")})
                job.model_id = self.register_model(Path(best), name, params.get("classes", []), metrics)
                job.best_path = best
                job.status = "done"
                job.message = f"Model ready: {name}"
            except Exception as exc:
                log.exception("Registering the trained model failed")
                job.status, job.error, job.message = "failed", f"Training finished but the model could not be added: {exc}", "Failed"
        else:
            job.status = "failed"
            job.error = last_error or ("\n".join(tail[-6:]) if tail else f"Trainer exited with code {code}")
            if "out of memory" in (job.error or "").lower():
                job.error = "The GPU ran out of memory. Lower the image size or set a smaller batch, then try again."
            job.message = "Training failed"
        job.save()

    def cancel(self) -> None:
        job = self.active
        if not job or not job.proc:
            return
        job.cancel_requested = True
        job.message = "Stopping…"
        try:
            import psutil

            parent = psutil.Process(job.proc.pid)
            for child in parent.children(recursive=True):  # dataloader workers
                child.kill()
            parent.kill()
        except Exception:
            job.proc.kill()

    def list_trainings(self, ds_id: str) -> list[dict]:
        out = []
        for p in (self.store.dir(ds_id) / "trainings").glob("*/training.json"):
            try:
                info = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            j = self._job
            if j and j.id == info.get("id"):
                info = j.to_json()
            elif info.get("status") in ("starting", "running"):
                info["status"], info["message"] = "interrupted", "Interrupted (app closed). You can resume it."
            info["canResume"] = info.get("status") in ("cancelled", "interrupted") and (p.parent / "weights" / "last.pt").is_file()
            out.append(info)
        return sorted(out, key=lambda x: x.get("startedAt") or "", reverse=True)
