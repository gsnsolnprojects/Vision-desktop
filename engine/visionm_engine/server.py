"""Local HTTP + WebSocket API consumed by the desktop UI.

Bound to 127.0.0.1 only and protected by a per-launch random token that the
Electron main process generates and hands to the UI.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from . import __version__
from .cameras import list_cameras
from .detectors import preload_runtime
from .exporter import build_run_report
from .model_store import ModelStoreError, meta_to_json
from .datasets import AUGMENTATIONS, BuildRequest, DatasetError, list_builds, load_yolo_dataset, preview_samples, split_preview
from .schemas import (
    AugmentationChoice,
    BuildStartRequest,
    DatasetCreateRequest,
    DatasetExportRequest,
    DatasetLoadRequest,
    ImportImagesRequest,
    LabelsRequest,
    NameRequest,
    TrainStartRequest,
)
from .schemas import CameraCheckRequest, CameraControlsRequest, PreviewStartRequest, ImportModelRequest, LibraryModelInfo, LiveSettingsPatch, RunMetaPatch, SessionRequest, StartRunRequest, StorageConfig
from .station import Station, StationError

log = logging.getLogger(__name__)


class Broadcaster:
    """Fan-out to WebSocket clients. Frames are latest-only per client; events are queued."""

    class _Client:
        def __init__(self) -> None:
            self.frame: bytes | None = None
            self.events: asyncio.Queue[dict] = asyncio.Queue(maxsize=256)
            self.wake = asyncio.Event()

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._clients: set[Broadcaster._Client] = set()

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    # Called from worker threads.
    def publish_frame(self, packet: bytes) -> None:
        if self._loop is not None and self._clients:
            self._loop.call_soon_threadsafe(self._set_frame, packet)

    def publish_event(self, event: dict) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._push_event, event)

    def _set_frame(self, packet: bytes) -> None:
        for c in self._clients:
            c.frame = packet
            c.wake.set()

    def _push_event(self, event: dict) -> None:
        for c in self._clients:
            if c.events.full():
                c.events.get_nowait()
            c.events.put_nowait(event)
            c.wake.set()

    async def serve(self, ws: WebSocket) -> None:
        client = self._Client()
        self._clients.add(client)
        try:
            while True:
                await client.wake.wait()
                client.wake.clear()
                while not client.events.empty():
                    await ws.send_json(client.events.get_nowait())
                if client.frame is not None:
                    frame, client.frame = client.frame, None
                    await ws.send_bytes(frame)
        finally:
            self._clients.discard(client)


def create_app(data_dir: Path, token: str) -> FastAPI:
    broadcaster = Broadcaster()
    station = Station(data_dir, broadcaster.publish_frame, broadcaster.publish_event)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        broadcaster.bind(asyncio.get_running_loop())
        threading.Thread(target=preload_runtime, name="preload", daemon=True).start()
        log.info("Engine %s ready (data dir %s)", __version__, data_dir)
        yield
        await asyncio.to_thread(station.shutdown)
        log.info("Engine stopped")

    app = FastAPI(title="Vision-M Station Engine", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.station = station
    # The UI is served from file:// (Origin "null") when packaged and from the Vite dev server in development.
    # Every request still needs the per-launch token; CORS only lets the app's own pages read responses.
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^(null|http://localhost:\d+|http://127\.0\.0\.1:\d+)$",
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["x-engine-token", "content-type"],
    )

    def check_token(supplied: str | None) -> None:
        if not supplied or not hmac.compare_digest(supplied, token):
            raise HTTPException(status_code=401, detail="Invalid engine token")

    def auth(request: Request, t: str | None = Query(default=None)) -> None:
        # Header for fetch(); query param for <img src> and WebSocket URLs.
        check_token(request.headers.get("x-engine-token") or t)

    @app.exception_handler(StationError)
    async def _station_error(_: Request, exc: StationError) -> JSONResponse:
        return JSONResponse(status_code=exc.status, content={"error": str(exc)})

    @app.exception_handler(DatasetError)
    async def _dataset_error(_: Request, exc: DatasetError) -> JSONResponse:
        return JSONResponse(status_code=exc.status, content={"error": str(exc)})

    @app.exception_handler(ModelStoreError)
    async def _model_error(_: Request, exc: ModelStoreError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"error": str(exc)})

    @app.post("/shutdown", dependencies=[Depends(auth)])
    def shutdown() -> dict:
        # Graceful exit: lifespan shutdown stops the run and flushes everything to disk.
        request_exit = getattr(app.state, "request_exit", None)
        if request_exit:
            request_exit()
        return {"ok": True}

    @app.get("/health")
    def health() -> dict:
        return {"ok": True, "version": __version__}

    # ---------- session / status ----------

    @app.get("/status", dependencies=[Depends(auth)])
    def status() -> dict:
        return station.status()

    @app.get("/storage", dependencies=[Depends(auth)])
    def storage() -> dict:
        return station.storage.status()

    @app.put("/storage/config", dependencies=[Depends(auth)])
    def storage_config(body: StorageConfig) -> dict:
        station.storage.set_retention(body.retention_days)
        return station.storage.status()

    @app.post("/storage/cleanup", dependencies=[Depends(auth)])
    def storage_cleanup() -> dict:
        return station.storage.cleanup()

    @app.get("/gpus", dependencies=[Depends(auth)])
    def gpus() -> dict:
        return station.gpu_info()

    @app.post("/session", dependencies=[Depends(auth)])
    def set_session(body: SessionRequest) -> dict:
        station.set_session(body.api_base, body.headers, body.user, body.station_name, body.upload_enabled)
        return {"ok": True}

    @app.delete("/session", dependencies=[Depends(auth)])
    def clear_session() -> dict:
        station.clear_session()
        return {"ok": True}

    # ---------- cameras ----------

    @app.post("/cameras/check", dependencies=[Depends(auth)])
    def camera_check(body: CameraCheckRequest) -> dict:
        from .camera_check import check_camera
        from .cameras import CameraSettings, resolve_camera_id

        active = station._run  # noqa: SLF001
        if active is not None and active.capture.settings.camera_id == body.camera.camera_id:
            raise StationError("This camera is in use by the running inspection. Stop the run to check it.", 409)
        station.stop_preview(body.camera.camera_id)  # the check needs the camera to itself
        c = body.camera
        settings = CameraSettings(
            camera_id=resolve_camera_id(c.camera_id, c.camera_name), width=c.width, height=c.height, fps=c.fps, pixel_format=c.pixel_format, controls=c.settings_controls()
        )
        return check_camera(settings, c.camera_name)

    # ---------- datasets ----------

    ds = station.datasets

    @app.get("/datasets", dependencies=[Depends(auth)])
    def datasets_list() -> dict:
        return {"datasets": ds.list()}

    @app.post("/datasets", dependencies=[Depends(auth)])
    def dataset_create(body: DatasetCreateRequest) -> dict:
        return {"dataset": ds.create(body.name, body.classes)}

    @app.get("/datasets/{ds_id}", dependencies=[Depends(auth)])
    def dataset_get(ds_id: str) -> dict:
        return {"dataset": ds.summary(ds_id), "classCounts": ds.class_counts(ds_id)}

    @app.patch("/datasets/{ds_id}", dependencies=[Depends(auth)])
    def dataset_rename(ds_id: str, body: NameRequest) -> dict:
        return {"dataset": ds.rename(ds_id, body.name)}

    @app.delete("/datasets/{ds_id}", dependencies=[Depends(auth)])
    def dataset_delete(ds_id: str) -> dict:
        active = station.training.active
        if active and active.ds_id == ds_id:
            raise StationError("This dataset is training. Stop the training first.", 409)
        ds.delete(ds_id)
        return {"ok": True}

    @app.post("/datasets/{ds_id}/classes", dependencies=[Depends(auth)])
    def class_add(ds_id: str, body: NameRequest) -> dict:
        return {"dataset": ds.add_class(ds_id, body.name)}

    @app.patch("/datasets/{ds_id}/classes/{index}", dependencies=[Depends(auth)])
    def class_rename(ds_id: str, index: int, body: NameRequest) -> dict:
        return {"dataset": ds.rename_class(ds_id, index, body.name)}

    @app.delete("/datasets/{ds_id}/classes/{index}", dependencies=[Depends(auth)])
    def class_delete(ds_id: str, index: int) -> dict:
        return {"dataset": ds.delete_class(ds_id, index)}

    @app.get("/datasets/{ds_id}/images", dependencies=[Depends(auth)])
    def images_list(ds_id: str) -> dict:
        return {"images": ds.list_images(ds_id)}

    @app.post("/datasets/{ds_id}/capture", dependencies=[Depends(auth)])
    def image_capture(ds_id: str) -> dict:
        return {"image": station.capture_to_dataset(ds_id)}

    @app.post("/datasets/{ds_id}/import", dependencies=[Depends(auth)])
    def images_import(ds_id: str, body: ImportImagesRequest) -> dict:
        return ds.import_files(ds_id, body.paths)

    @app.post("/datasets/load", dependencies=[Depends(auth)])
    def dataset_load(body: DatasetLoadRequest) -> dict:
        return load_yolo_dataset(ds, body.path, body.name)

    @app.post("/datasets/{ds_id}/export", dependencies=[Depends(auth)])
    def dataset_export(ds_id: str, body: DatasetExportRequest) -> dict:
        if not body.path.lower().endswith(".zip"):
            raise DatasetError("The download must be a .zip file.")
        return ds.export_zip(ds_id, Path(body.path), body.labelled_only)

    @app.get("/datasets/{ds_id}/images/{img_id}/file", dependencies=[Depends(auth)])
    def image_file(ds_id: str, img_id: str, thumb: bool = False) -> FileResponse:
        return FileResponse(ds.image_path(ds_id, img_id, thumb), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=31536000, immutable"})

    @app.delete("/datasets/{ds_id}/images/{img_id}", dependencies=[Depends(auth)])
    def image_delete(ds_id: str, img_id: str) -> dict:
        ds.delete_image(ds_id, img_id)
        return {"ok": True}

    @app.get("/datasets/{ds_id}/images/{img_id}/labels", dependencies=[Depends(auth)])
    def labels_get(ds_id: str, img_id: str) -> dict:
        return ds.get_labels(ds_id, img_id)

    @app.put("/datasets/{ds_id}/images/{img_id}/labels", dependencies=[Depends(auth)])
    def labels_put(ds_id: str, img_id: str, body: LabelsRequest) -> dict:
        return ds.put_labels(ds_id, img_id, None if body.boxes is None else [b.model_dump() for b in body.boxes])

    @app.get("/augmentations", dependencies=[Depends(auth)])
    def augmentation_list() -> dict:
        return {"augmentations": [{"key": k, "label": v[0], "description": v[1], "default": v[2]} for k, v in AUGMENTATIONS.items()]}

    @app.post("/datasets/{ds_id}/augment/preview", dependencies=[Depends(auth)])
    def augment_preview(ds_id: str, body: AugmentationChoice) -> dict:
        import base64

        from .annotate import encode_jpeg

        imgs = preview_samples(ds, ds_id, body.augmentations, count=6)
        return {"samples": ["data:image/jpeg;base64," + base64.b64encode(encode_jpeg(i, 80)).decode() for i in imgs]}

    @app.get("/datasets/{ds_id}/split-preview", dependencies=[Depends(auth)])
    def dataset_split_preview(ds_id: str, valPercent: float = 20) -> dict:
        return split_preview(ds, ds_id, max(0.0, min(50.0, valPercent)))

    @app.get("/datasets/{ds_id}/builds", dependencies=[Depends(auth)])
    def builds_list(ds_id: str) -> dict:
        return {"builds": list_builds(ds, ds_id)}

    @app.post("/datasets/{ds_id}/builds", dependencies=[Depends(auth)])
    def build_start(ds_id: str, body: BuildStartRequest) -> dict:
        req = BuildRequest(val_percent=body.val_percent, target_train=body.target_train, augmentations=body.augmentations, seed=body.seed)
        return {"job": station.start_build(ds_id, req)}

    @app.get("/jobs/build/{job_id}", dependencies=[Depends(auth)])
    def build_status(job_id: str) -> dict:
        return {"job": station.build_job(job_id)}

    @app.post("/jobs/build/{job_id}/cancel", dependencies=[Depends(auth)])
    def build_cancel(job_id: str) -> dict:
        station.cancel_build(job_id)
        return {"ok": True}

    @app.get("/datasets/{ds_id}/trainings", dependencies=[Depends(auth)])
    def trainings_list(ds_id: str) -> dict:
        return {"trainings": station.training.list_trainings(ds_id)}

    @app.post("/datasets/{ds_id}/trainings", dependencies=[Depends(auth)])
    def training_start(ds_id: str, body: TrainStartRequest) -> dict:
        params = body.model_dump(by_alias=True)
        build_id = params.pop("buildId")
        return {"job": station.start_training(ds_id, build_id, params)}

    @app.post("/datasets/{ds_id}/trainings/{train_id}/resume", dependencies=[Depends(auth)])
    def training_resume(ds_id: str, train_id: str) -> dict:
        return {"job": station.resume_training(ds_id, train_id)}

    @app.get("/training", dependencies=[Depends(auth)])
    def training_current() -> dict:
        j = station.training.current()
        return {"job": j.to_json() if j else None}

    @app.post("/training/stop", dependencies=[Depends(auth)])
    def training_stop() -> dict:
        station.training.cancel()
        return {"ok": True}

    @app.get("/cameras/modes", dependencies=[Depends(auth)])
    def camera_mode_list(camera_id: str = Query(alias="cameraId"), name: str | None = None) -> dict:
        from .cameras import camera_modes

        return {"modes": camera_modes(camera_id, name)}

    @app.post("/preview/start", dependencies=[Depends(auth)])
    def preview_start(body: PreviewStartRequest) -> dict:
        from .cameras import CameraSettings, resolve_camera_id

        c = body.camera
        return station.start_preview(
            CameraSettings(
                camera_id=resolve_camera_id(c.camera_id, c.camera_name), width=c.width, height=c.height, fps=c.fps, pixel_format=c.pixel_format, controls=c.settings_controls()
            ),
            body.max_width,
        )

    @app.get("/cameras/controls", dependencies=[Depends(auth)])
    def camera_control_list(camera_id: str = Query(alias="cameraId")) -> dict:
        from .cameras import camera_controls

        return {"controls": camera_controls(camera_id)}

    @app.post("/cameras/controls", dependencies=[Depends(auth)])
    def camera_control_apply(body: CameraControlsRequest) -> dict:
        """Apply image controls now (works while the preview or a run is streaming)."""
        from .cameras import CameraError, apply_camera_controls

        values = {k: v.model_dump() for k, v in body.values.items()}
        try:
            result = apply_camera_controls(body.camera_id, values)
            station.record_run_controls(body.camera_id, values)
            return result
        except CameraError as exc:
            raise StationError(str(exc), 400) from exc
        except Exception as exc:
            raise StationError(f"Could not change camera settings: {exc}", 500) from exc

    @app.post("/preview/keepalive", dependencies=[Depends(auth)])
    def preview_keepalive() -> dict:
        return {"active": station.keepalive_preview()}

    @app.post("/preview/stop", dependencies=[Depends(auth)])
    def preview_stop() -> dict:
        station.stop_preview()
        return {"ok": True}

    @app.get("/cameras", dependencies=[Depends(auth)])
    def cameras() -> dict:
        return {"cameras": [{"id": c.id, "kind": c.kind, "name": c.name} for c in list_cameras()]}

    # ---------- models ----------

    @app.get("/models", dependencies=[Depends(auth)])
    def models() -> dict:
        return {"models": [station.model_json(m) for m in station.models.list()]}

    @app.post("/models/{model_id}/optimize", dependencies=[Depends(auth)])
    def optimize_model(model_id: str, gpu_index: int | None = None) -> dict:
        return {"job": station.optimize_model(model_id, gpu_index)}

    @app.get("/models/optimize/{job_id}", dependencies=[Depends(auth)])
    def optimize_status(job_id: str) -> dict:
        job = station.optimizer.job(job_id)
        if job is None:
            raise HTTPException(404, "Unknown optimisation job")
        return {"job": job.to_json()}

    @app.post("/models/import", dependencies=[Depends(auth)])
    def import_model(body: ImportModelRequest) -> dict:
        return {"model": meta_to_json(station.models.import_file(Path(body.path), body.name, body.model_type))}

    @app.post("/models/download", dependencies=[Depends(auth)])
    def download_model(body: LibraryModelInfo) -> dict:
        session = station.sync._session  # noqa: SLF001 - the engine holds one backend session
        if session is None:
            raise StationError("Sign in before downloading library models", 401)
        info = body.model_dump(by_alias=True)
        job = station.models.start_download(api_base=session.api_base, headers=session.headers, info=info)
        return {"job": job.to_json()}

    @app.get("/models/download/{job_id}", dependencies=[Depends(auth)])
    def download_status(job_id: str) -> dict:
        job = station.models.job(job_id)
        if job is None:
            raise HTTPException(404, "Unknown download")
        return {"job": job.to_json()}

    @app.delete("/models/{model_id}", dependencies=[Depends(auth)])
    def delete_model(model_id: str) -> dict:
        if station._detector_key and station._detector_key[0] == model_id:  # noqa: SLF001
            station.unload_model()
        station.models.delete(model_id)
        return {"ok": True}

    # ---------- runs ----------

    @app.post("/runs/start", dependencies=[Depends(auth)])
    def start_run(body: StartRunRequest) -> dict:
        return station.start_run(body)

    @app.post("/runs/stop", dependencies=[Depends(auth)])
    def stop_run() -> dict:
        return {"run": station.stop_run()}

    @app.patch("/runs/live", dependencies=[Depends(auth)])
    def update_live(body: LiveSettingsPatch) -> dict:
        return {"live": station.update_live(body)}

    @app.get("/runs", dependencies=[Depends(auth)])
    def list_runs(limit: int = 200) -> dict:
        return {"runs": station.runs.list_runs(min(max(limit, 1), 1000))}

    @app.get("/runs/{run_id}", dependencies=[Depends(auth)])
    def get_run(run_id: str) -> dict:
        run = station.runs.get_run(run_id)
        if run is None:
            raise HTTPException(404, "Run not found")
        return {"run": run, "defects": station.runs.list_defects(run_id)}

    @app.patch("/runs/{run_id}", dependencies=[Depends(auth)])
    def update_run(run_id: str, body: RunMetaPatch) -> dict:
        if not station.runs.update_meta(run_id, body.name, body.notes):
            raise HTTPException(404, "Run not found")
        return {"run": station.runs.get_run(run_id)}

    @app.delete("/runs/{run_id}", dependencies=[Depends(auth)])
    def delete_run(run_id: str) -> dict:
        active = station._run  # noqa: SLF001
        if active is not None and active.run_id == run_id:
            raise StationError("Stop the run before deleting it", 409)
        station.runs.delete_run(run_id)
        return {"ok": True}

    @app.get("/runs/{run_id}/defects/{defect_id}/image", dependencies=[Depends(auth)])
    def defect_image(run_id: str, defect_id: str, size: Literal["full", "thumb"] = "full") -> Response:
        cache = {"Cache-Control": "private, max-age=31536000, immutable"}
        if size == "thumb":
            data = station.runs.defect_thumb(run_id, defect_id)
            if data is not None:
                return Response(data, media_type="image/jpeg", headers=cache)
        path = station.runs.defect_image_path(run_id, defect_id)
        if path is None:
            raise HTTPException(404, "Image not found")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=31536000, immutable"})

    @app.get("/runs/{run_id}/report.xlsx", dependencies=[Depends(auth)])
    def run_report(run_id: str) -> Response:
        try:
            data = build_run_report(station.runs, run_id)
        except KeyError:
            raise HTTPException(404, "Run not found") from None
        return Response(
            data,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{run_id}.xlsx"'},
        )

    @app.post("/sync/now", dependencies=[Depends(auth)])
    def sync_now() -> dict:
        station.sync.nudge()
        return {"ok": True}

    # ---------- stream ----------

    @app.websocket("/ws")
    async def ws_stream(ws: WebSocket, t: str | None = Query(default=None)) -> None:
        if not t or not hmac.compare_digest(t, token):
            await ws.close(code=4401)
            return
        await ws.accept()
        await ws.send_json({"type": "status", "status": await asyncio.to_thread(station.status)})
        try:
            await broadcaster.serve(ws)
        except (WebSocketDisconnect, RuntimeError):
            pass

    return app
