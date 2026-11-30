"""Station orchestrator: owns the loaded model, the active run and the services around it."""

from __future__ import annotations

import logging
from dataclasses import replace
import threading
from pathlib import Path
from typing import Callable

from .cameras import CameraSettings, apply_camera_controls, resolve_camera_id
from .detectors import Detector, create_detector, is_rfdetr
from .tensorrt_opt import TensorRtOptimizer, engine_info, engine_paths, tensorrt_version
from .gpu import live_stats, resolve_device, system_info
from .model_store import ModelStore, ModelStoreError, meta_to_json
from .datasets import BuildJob, BuildRequest, DatasetError, DatasetStore, TrainingManager, new_build_id, run_build
from .pipeline import Run
from .preview import Preview
from .maintenance import StorageMaintainer
from .run_store import RunStore
from .schemas import LiveSettingsPatch, StartRunRequest, UserIdentity
from .sync import BackendSession, SyncWorker

log = logging.getLogger(__name__)


class StationError(RuntimeError):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


class Station:
    FIRST_FRAME_TIMEOUT_S = 15.0

    def __init__(self, data_dir: Path, publish_frame: Callable[[bytes], None], publish_event: Callable[[dict], None]) -> None:
        self.data_dir = data_dir
        self.models = ModelStore(data_dir)
        self.runs = RunStore(data_dir)
        self.datasets = DatasetStore(data_dir)
        self.training = TrainingManager(self.datasets, data_dir, self._register_trained_model)
        self._builds: dict[str, BuildJob] = {}
        self.sync = SyncWorker(self.runs)
        self.sync.start()
        self.storage = StorageMaintainer(self.runs, data_dir, uploads_enabled=lambda: self.sync.enabled)
        self.storage.start()
        self._publish_frame = publish_frame
        self._publish_event = publish_event
        self._lock = threading.RLock()
        self._detector: Detector | None = None
        self._detector_key: tuple[str, str, str] | None = None
        self._gpu_info = system_info()
        self.optimizer = TensorRtOptimizer()
        self._run: Run | None = None
        self._preview: Preview | None = None
        self._preview_lock = threading.Lock()
        self._state = "idle"  # idle | starting | running | stopping
        self._last_error: str | None = None
        self._user: UserIdentity | None = None

    # ---------- session ----------

    def set_session(
        self, api_base: str, headers: dict[str, str], user: UserIdentity, station_name: str | None = None, upload_enabled: bool = False
    ) -> None:
        self._user = user
        self.sync.enabled = upload_enabled
        if station_name:
            self.sync.station_name = station_name
        self.sync.set_session(BackendSession(api_base=api_base, headers=headers, user=user.model_dump(by_alias=True)))

    def clear_session(self) -> None:
        self._user = None
        self.sync.set_session(None)

    # ---------- status ----------

    def status(self) -> dict:
        run = self._run
        return {
            "state": self._state,
            "lastError": self._last_error,
            "gpu": self._gpu_status(),
            "model": meta_to_json(self._detector.meta) if self._detector else None,
            "run": self._run_status(run) if run else None,
            "sync": self.sync.status(),
            "preview": self._preview.status() if self._preview and self._preview.alive else None,
            "training": self._training_status(),
            "storage": self.storage.status(),
        }

    def _training_status(self) -> dict | None:
        j = self.training.active
        if not j:
            return None
        return {"id": j.id, "datasetId": j.ds_id, "status": j.status, "epoch": j.epoch, "epochs": j.epochs, "message": j.message}

    def _gpu_status(self) -> dict:
        """GPU in use (or the default one when idle) plus live health."""
        info = self._gpu_info
        device = self._detector.device if self._detector else ("cuda:0" if info["cuda"] else "cpu")
        index = int(device.split(":")[1]) if device.startswith("cuda:") else None
        gpu = next((g for g in info["gpus"] if g["index"] == index), None) if index is not None else None
        return {
            "cuda": info["cuda"],
            "name": gpu["name"] if gpu else None,
            "index": index,
            "device": device,
            "count": len([g for g in info["gpus"] if g.get("usable", True)]),
            "live": live_stats(index) if index is not None else None,
        }

    def gpu_name(self, index: int | None) -> str | None:
        gpus = [g for g in self._gpu_info["gpus"] if g.get("usable", True)]
        g = next((g for g in gpus if g["index"] == (index or 0)), gpus[0] if gpus else None)
        return g["name"] if g else None

    def model_json(self, meta) -> dict:
        """Model info plus whether a TensorRT engine is ready for this station's GPU."""
        out = meta_to_json(meta)
        _, weights = self.models.get(meta.id)
        out["tensorrt"] = {
            "supported": tensorrt_version() is not None and self._gpu_info["cuda"] and not is_rfdetr(meta, weights) and weights.suffix == ".pt",
            "ready": engine_info(weights.parent, self.gpu_name(None)) is not None,
            "gpuName": self.gpu_name(None),
        }
        return out

    def optimize_model(self, model_id: str, gpu_index: int | None) -> dict:
        if self._state != "idle":
            raise StationError("Stop the run before optimising: building uses the GPU heavily", 409)
        try:
            meta, weights = self.models.get(model_id)
        except ModelStoreError as exc:
            raise StationError(str(exc), 404) from exc
        if is_rfdetr(meta, weights) or weights.suffix != ".pt":
            raise StationError("TensorRT optimisation is available for YOLO .pt models", 400)
        if not self._gpu_info["cuda"]:
            raise StationError("TensorRT needs an NVIDIA GPU", 400)
        name = self.gpu_name(gpu_index)
        try:
            return self.optimizer.start(meta.id, weights, gpu_index or 0, name or "gpu").to_json()
        except RuntimeError as exc:
            raise StationError(str(exc), 409) from exc

    def gpu_info(self) -> dict:
        info = system_info()
        self._gpu_info = info
        return info

    @staticmethod
    def _run_status(run: Run) -> dict:
        return {
            "id": run.run_id,
            "startedAt": run.started_at,
            "live": run.config_for_store.get("live"),
            "presetName": run.config_for_store.get("presetName"),
            "camera": {
                "cameraId": run.capture.settings.camera_id,
                "cameraName": (run.config_for_store.get("camera") or {}).get("cameraName"),
                "status": run.capture.status,
                "error": run.capture.error,
                "resolution": list(run.capture.resolution),
                "pixelFormat": run.capture.pixel_format,
                "warning": run.capture.warning,
                "health": run.capture.health.to_json(),
            },
            "analytics": run.analytics_json(),
            "stats": run.stats.to_json(),
        }

    # ---------- run lifecycle ----------

    def record_run_controls(self, camera_id: str, values: dict) -> None:
        """Camera settings changed during a run: keep them in the run's saved config (shown in the report)."""
        run = self._run
        if run is None or run.capture.settings.camera_id != camera_id:
            return
        cam = run.config_for_store.setdefault("camera", {})
        merged = dict(cam.get("controls") or {})
        merged.update(values)
        cam["controls"] = merged
        run.capture.settings.controls = merged  # reapplied if the camera reconnects

    # ---------- camera preview (Run Setup) ----------

    def start_preview(self, settings: CameraSettings, max_width: int | None = None) -> dict:
        if self._run is not None:
            raise StationError("Stop the run before previewing a camera", 409)
        with self._preview_lock:
            current = self._preview
            if current and current.alive and replace(current.settings, controls=None) == replace(settings, controls=None):
                # Same camera / size / rate: no need to reopen it. New image controls are applied live.
                current.keepalive()
                if max_width:
                    current.max_width = max(160, min(int(max_width), 4096))
                if settings.controls and settings.controls != current.settings.controls:
                    try:
                        apply_camera_controls(settings.camera_id, settings.controls)
                    except Exception:
                        log.warning("Could not apply camera settings to the running preview", exc_info=True)
                    current.settings = settings
                return current.status()
            if current:
                current.stop()
            self._preview = Preview(settings, self._publish_frame, max_width or 960)
            self._preview.start()
            return self._preview.status()

    def keepalive_preview(self) -> bool:
        p = self._preview
        if p and p.alive:
            p.keepalive()
            return True
        return False

    def stop_preview(self, camera_id: str | None = None) -> None:
        """Stop the preview (only if it uses `camera_id`, when given). Frees the camera for runs and checks."""
        with self._preview_lock:
            p = self._preview
            if p and (camera_id is None or p.camera_id == camera_id):
                p.stop()
                self._preview = None

    # ---------- datasets / training ----------

    def _register_trained_model(self, best: Path, name: str, classes: list[str], metrics: dict) -> str:
        meta = self.models.import_file(best, name=name, model_type="YOLO")
        self.models.update_meta(meta.id, class_names=classes or meta.class_names, metrics=metrics)
        return meta.id

    def capture_to_dataset(self, ds_id: str) -> dict:
        p = self._preview
        img = p.latest_image() if p and p.alive else None
        if img is None:
            raise StationError("Start the camera preview first.", 409)
        return self.datasets.add_image(ds_id, img)

    def start_build(self, ds_id: str, req: BuildRequest) -> dict:
        if any(j.status == "running" and j.ds_id == ds_id for j in self._builds.values()):
            raise StationError("A training set is already being built for this dataset.", 409)
        self.datasets.dir(ds_id)  # 404 if missing
        job = BuildJob(ds_id, new_build_id())
        self._builds[job.id] = job
        threading.Thread(target=run_build, args=(self.datasets, ds_id, req, job), name=f"build-{job.id}", daemon=True).start()
        return job.to_json()

    def build_job(self, job_id: str) -> dict:
        job = self._builds.get(job_id)
        if job is None:
            raise StationError("Unknown job", 404)
        return job.to_json()

    def cancel_build(self, job_id: str) -> None:
        job = self._builds.get(job_id)
        if job:
            job.cancel.set()

    def start_training(self, ds_id: str, build_id: str, params: dict) -> dict:
        if self._run is not None:
            raise StationError("Stop the running inspection first: training needs the GPU.", 409)
        try:
            return self.training.start(ds_id, build_id, params).to_json()
        except DatasetError as exc:
            raise StationError(str(exc), exc.status) from exc

    def resume_training(self, ds_id: str, train_id: str) -> dict:
        if self._run is not None:
            raise StationError("Stop the running inspection first: training needs the GPU.", 409)
        try:
            return self.training.resume(ds_id, train_id).to_json()
        except DatasetError as exc:
            raise StationError(str(exc), exc.status) from exc

    def start_run(self, req: StartRunRequest) -> dict:
        if self.training.active:
            raise StationError("A model is training on the GPU. Wait for it to finish or stop it first.", 409)
        self.stop_preview()  # a run needs the camera (and the GPU) to itself
        with self._lock:
            if self._state != "idle":
                raise StationError(f"Cannot start: station is {self._state}", 409)
            self._state = "starting"
            self._last_error = None
        try:
            try:
                meta, path = self.models.get(req.model_id)
            except ModelStoreError as exc:
                raise StationError(str(exc), 404) from exc
            device = resolve_device(req.gpu_index)
            load_path, task = path, None
            if req.precision == "trt":
                if is_rfdetr(meta, path):
                    raise StationError("TensorRT mode is for YOLO models. Use Accurate or Fast for RF-DETR.", 400)
                gpu_name = self.gpu_name(int(device.split(":")[1]) if device.startswith("cuda:") else None)
                info = engine_info(path.parent, gpu_name)
                if info is None:
                    raise StationError(f"This model isn't optimised for {gpu_name or 'this GPU'} yet. Open Models and click 'Optimize for this GPU'.", 409)
                load_path, task = engine_paths(path.parent, gpu_name)[0], info.get("task")
            key = (meta.id, req.precision, device)
            if self._detector_key != key:
                self._detector = None
                log.info("Loading model %s (%s, %s) on %s", meta.name, meta.model_type, req.precision, device)
                det = create_detector(meta, load_path, req.precision, device, task)
                warm = det.warmup(req.camera.width, req.camera.height)
                log.info("Model ready on %s, warm-up %.1f ms/frame", det.device, warm)
                if det.class_names and det.class_names != meta.class_names:
                    self.models.update_class_names(meta.id, det.class_names)
                    meta.class_names = det.class_names
                self._detector, self._detector_key = det, key
            detector = self._detector
            assert detector is not None

            config = req.model_dump(by_alias=True)
            model_json = meta_to_json(meta)
            sync_enabled = bool(meta.backend_model_id) and self._user is not None
            run_id = self.runs.create_run(
                model=model_json,
                user=self._user.model_dump(by_alias=True) if self._user else None,
                camera_name=req.camera.camera_name or req.camera.camera_id,
                config=config,
                sync=sync_enabled,
            )
            run = Run(
                run_id=run_id,
                detector=detector,
                camera=CameraSettings(
                    camera_id=resolve_camera_id(req.camera.camera_id, req.camera.camera_name),
                    width=req.camera.width,
                    height=req.camera.height,
                    fps=req.camera.fps,
                    pixel_format=req.camera.pixel_format,
                    controls=req.camera.settings_controls(),
                ),
                live=req.live.model_dump(),
                store=self.runs,
                publish_frame=self._publish_frame,
                on_defect=lambda entry: self._publish_event({"type": "defect", "defect": entry}),
                stream_quality=req.stream_quality,
                config_for_store=config,
                snapshots_allowed=self.storage.snapshots_allowed,
            )
            run.start()
            if not run.capture.first_frame.wait(self.FIRST_FRAME_TIMEOUT_S):
                err = run.capture.error or "Camera did not deliver a frame"
                run.stop()
                self.runs.delete_run(run_id)  # nothing was inspected; don't clutter history
                raise StationError(f"Camera failed to start: {err}", 503)
            with self._lock:
                self._run = run
                self._state = "running"
            self._publish_event({"type": "status", "status": self.status()})
            self.sync.nudge()
            return self.status()
        except StationError as exc:
            self._fail(str(exc))
            raise
        except Exception as exc:
            log.exception("Failed to start run")
            self._fail(str(exc))
            raise StationError(str(exc), 500) from exc

    def _fail(self, message: str) -> None:
        with self._lock:
            self._state = "idle"
            self._last_error = message
        self._publish_event({"type": "status", "status": self.status()})

    def stop_run(self) -> dict | None:
        with self._lock:
            run = self._run
            if run is None or self._state != "running":
                return None
            self._state = "stopping"
        try:
            run.stop()
        finally:
            with self._lock:
                self._run = None
                self._state = "idle"
        self.sync.nudge()
        self._publish_event({"type": "status", "status": self.status()})
        return self.runs.get_run(run.run_id)

    def update_live(self, patch: LiveSettingsPatch) -> dict:
        run = self._run
        if run is None:
            raise StationError("No run is active", 409)
        run.update_live(patch.model_dump(exclude_none=True))
        return run.config_for_store["live"]

    def unload_model(self) -> None:
        with self._lock:
            if self._state != "idle":
                raise StationError("Stop the run before unloading the model", 409)
            self._detector, self._detector_key = None, None
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass

    def shutdown(self) -> None:
        try:
            self.training.cancel()  # never leave a trainer process running without the app; it can be resumed
            self.stop_preview()
            self.stop_run()
        finally:
            self.sync.stop()
            self.storage.stop()
            self.runs.close()
