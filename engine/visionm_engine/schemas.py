"""Request / response models for the engine's local HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class ApiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class LiveSettings(ApiModel):
    """Settings that can change while a run is live."""

    confidence: float = Field(0.25, ge=0.01, le=1.0)
    good_classes: list[str] = Field(default_factory=lambda: ["product"])
    verdict_enabled: bool = True
    defect_logging_enabled: bool = True
    center_guide_enabled: bool = True
    center_guide_percent: float = Field(40, ge=40, le=95)


class LiveSettingsPatch(ApiModel):
    confidence: float | None = Field(None, ge=0.01, le=1.0)
    good_classes: list[str] | None = None
    verdict_enabled: bool | None = None
    defect_logging_enabled: bool | None = None
    center_guide_enabled: bool | None = None
    center_guide_percent: float | None = Field(None, ge=40, le=95)


class CameraControlValue(ApiModel):
    value: int | None = None
    auto: bool = False


class CameraConfig(ApiModel):
    camera_id: str
    camera_name: str | None = None
    width: int = Field(1280, ge=160, le=7680)
    height: int = Field(720, ge=120, le=4320)
    fps: int = Field(0, ge=0, le=240)  # 0 = auto (fastest the camera sustains)
    pixel_format: Literal["auto", "mjpg", "yuy2"] = "auto"
    # Image controls saved with the preset (exposure, gain, white balance, ...). None = leave camera as is.
    controls: dict[str, CameraControlValue] | None = None

    def settings_controls(self) -> dict | None:
        return {k: v.model_dump() for k, v in self.controls.items()} if self.controls else None


class CameraControlsRequest(ApiModel):
    camera_id: str
    values: dict[str, CameraControlValue]


class CameraCheckRequest(ApiModel):
    camera: CameraConfig


class PreviewStartRequest(ApiModel):
    camera: CameraConfig
    max_width: int | None = Field(None, ge=160, le=4096)  # None = light preview; tuner asks for full size


class StartRunRequest(ApiModel):
    model_id: str
    camera: CameraConfig
    live: LiveSettings = Field(default_factory=LiveSettings)
    precision: Literal["fp32", "fp16", "trt"] = "fp32"  # trt = TensorRT FP16 engine (YOLO, after optimisation)
    gpu_index: int | None = Field(None, ge=0, le=15)  # None = first NVIDIA GPU
    stream_quality: int = Field(80, ge=40, le=95)
    preset_name: str | None = None


class UserIdentity(ApiModel):
    id: str
    email: str | None = None
    role: str | None = None
    company: str | None = None
    company_id: str | None = None


class SessionRequest(ApiModel):
    """Sent by the UI after login and on every token refresh so the engine can sync to the backend."""

    api_base: str
    headers: dict[str, str]
    user: UserIdentity
    station_name: str | None = None
    upload_enabled: bool = False


class StorageConfig(ApiModel):
    retention_days: Literal[0, 7, 30, 90, 365] = 30  # 0 = keep snapshots forever


class RunMetaPatch(ApiModel):
    name: str | None = Field(None, max_length=120)
    notes: str | None = Field(None, max_length=2000)


class ImportModelRequest(ApiModel):
    path: str
    name: str | None = None
    model_type: str | None = None


class LibraryModelInfo(ApiModel):
    model_id: str
    name: str | None = None
    model_type: str | None = None
    model_version: str | int | None = None
    class_names: list[str] = Field(default_factory=list)
    metrics: dict | None = None
    company: str | None = None
    project: str | None = None
    project_id: str | None = None


# ---------- datasets / training ----------


class DatasetCreateRequest(ApiModel):
    name: str = Field(..., max_length=60)
    classes: list[str] = Field(default_factory=list, max_length=100)


class NameRequest(ApiModel):
    name: str = Field(..., max_length=60)


class BoxModel(ApiModel):
    cls: int = Field(..., ge=0, le=999)
    cx: float = Field(..., ge=0, le=1)
    cy: float = Field(..., ge=0, le=1)
    w: float = Field(..., ge=0, le=1)
    h: float = Field(..., ge=0, le=1)


class LabelsRequest(ApiModel):
    # None = mark as not labelled; [] = labelled, no objects
    boxes: list[BoxModel] | None = None


class ImportImagesRequest(ApiModel):
    paths: list[str] = Field(..., max_length=5000)


class DatasetLoadRequest(ApiModel):
    path: str = Field(..., max_length=1000)  # folder or .zip chosen in the app's Open dialog
    name: str | None = Field(None, max_length=60)


class DatasetExportRequest(ApiModel):
    path: str = Field(..., max_length=1000)  # .zip chosen in the app's Save dialog
    labelled_only: bool = False


class AugmentationChoice(ApiModel):
    augmentations: dict[str, bool] = Field(default_factory=dict)


class BuildStartRequest(ApiModel):
    val_percent: int = Field(20, ge=0, le=50)
    target_train: int = Field(1000, ge=1, le=50000)
    augmentations: dict[str, bool] = Field(default_factory=dict)
    seed: int = 0


class TrainStartRequest(ApiModel):
    build_id: str
    base: Literal["yolov8s"] = "yolov8s"
    epochs: int = Field(100, ge=1, le=1000)
    imgsz: int = Field(640, ge=320, le=1280)
    batch: int = Field(-1, ge=-1, le=128)  # -1 = automatic
    patience: int = Field(30, ge=0, le=500)
    model_name: str | None = Field(None, max_length=60)
