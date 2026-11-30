import { useEffect, useMemo, useState } from "react";
import type { EngineInfo } from "../../../shared/ipc";

// ---------- engine API types ----------

export interface StationModel {
  id: string;
  name: string;
  modelType: string;
  classNames: string[];
  source: "library" | "file";
  backendModelId: string | null;
  company: string | null;
  project: string | null;
  projectId: string | null;
  modelVersion: string | null;
  metrics: { mAP50?: number; precision?: number; recall?: number } | null;
  importedAt: string | null;
  sizeBytes: number;
  /** TensorRT ("Fastest") availability for this station's GPU. */
  tensorrt?: { supported: boolean; ready: boolean; gpuName: string | null };
}

export interface OptimizeJob {
  id: string;
  modelId: string;
  gpuName: string;
  status: "running" | "done" | "failed";
  elapsedS: number;
  error: string | null;
}

export interface CameraInfo {
  id: string;
  kind: string;
  name: string;
}

export interface LiveSettings {
  confidence: number;
  goodClasses: string[];
  verdictEnabled: boolean;
  defectLoggingEnabled: boolean;
  centerGuideEnabled: boolean;
  centerGuidePercent: number;
}

export interface RunAnalytics {
  framesProcessed: number;
  totalProducts: number;
  goodProducts: number;
  badProducts: number;
  classCounts: Record<string, number>;
  runStartedAt?: string;
}

export interface RunStats {
  framesInferred?: number;
  framesSkipped?: number;
  inferenceErrors?: number;
  avgInferMs?: number | null;
  inferMs?: number | null;
  latencyMs?: number | null;
  inferFps?: number | null;
  cameraFps?: number | null;
  /** Mean picture brightness 0-255 (live runs). */
  brightness?: number | null;
}

export type Verdict = "NO_PRODUCT" | "OK" | "NOT_OK";

export interface Detection {
  class: string;
  confidence: number;
  bbox: [number, number, number, number];
  polygon?: [number, number][];
}

export interface CameraHealth {
  brightness: number | null;
  dark: boolean;
  slow: boolean;
}

export interface FrameHeader {
  type: "frame";
  runId: string;
  seq: number;
  width: number;
  height: number;
  detections: Detection[];
  verdict: Verdict | null;
  frameVerdict: Verdict | null;
  productInRegion: boolean;
  analytics: RunAnalytics;
  defectCount: number;
  cameraHealth?: CameraHealth;
  stats: RunStats & { inferMsFrame?: number; latencyMsFrame?: number };
}

export interface DefectEntry {
  id: string;
  runId: string;
  timestamp: string;
  verdict: "NOT_OK";
  defectClasses: string[];
  synced?: boolean;
  /** false when the snapshot image was removed (retention / low disk) or never saved (disk full). */
  hasImage?: boolean;
}

export interface StorageStatus {
  retentionDays: number;
  snapshotsBytes: number | null;
  freeBytes: number;
  totalBytes: number;
  lowDisk: boolean;
  snapshotsPaused: boolean;
  lastCleanupAt: string | null;
  lastRemoved: number;
  lastFreedBytes: number;
}

export interface ActiveRun {
  id: string;
  startedAt: string;
  live: LiveSettings & Record<string, unknown>;
  presetName?: string | null;
  camera: {
    cameraId?: string;
    cameraName?: string | null;
    status: "connecting" | "streaming" | "reconnecting";
    error: string | null;
    resolution: [number, number];
    pixelFormat?: string | null;
    warning?: string | null;
    health?: CameraHealth;
  };
  analytics: RunAnalytics;
  stats: RunStats;
}

export interface EngineStatus {
  state: "idle" | "starting" | "running" | "stopping";
  lastError: string | null;
  gpu: { cuda: boolean; name: string | null; index: number | null; device: string; count: number; live: GpuLive | null };
  model: StationModel | null;
  run: ActiveRun | null;
  storage?: StorageStatus;
  sync: { enabled: boolean; signedIn: boolean; pendingRuns: number; lastError: string | null; lastSuccessAt: string | null };
  training?: { id: string; datasetId: string; status: string; epoch: number; epochs: number; message: string } | null;
  preview?: { cameraId: string; status: string; error: string | null; resolution: [number, number]; pixelFormat: string | null; warning: string | null } | null;
}

// ---------- datasets / training ----------

export interface DatasetSummary {
  id: string;
  name: string;
  classes: string[];
  createdAt: string;
  updatedAt: string;
  imageCount: number;
  labelledCount: number;
}

export interface DatasetImage {
  id: string;
  labelled: boolean;
  boxCount: number;
}

/** Normalised YOLO box (0..1, centre + size). */
export interface LabelBox {
  cls: number;
  cx: number;
  cy: number;
  w: number;
  h: number;
}

export interface AugmentationInfo {
  key: string;
  label: string;
  description: string;
  default: boolean;
}

export interface SplitPreview {
  classes: string[];
  trainImages: number;
  valImages: number;
  /** Photos containing each class, per split. */
  trainPhotos: number[];
  valPhotos: number[];
}

export interface BuildInfo {
  id: string;
  createdAt: string;
  classes: string[];
  trainImages: number;
  trainOriginals: number;
  valImages: number;
  augmentations: Record<string, boolean>;
  valPercent: number;
}

export interface BuildJob {
  id: string;
  status: "running" | "done" | "failed" | "cancelled";
  progress: number;
  done: number;
  total: number;
  message: string;
  error: string | null;
  result: BuildInfo | null;
}

export interface EpochStat {
  epoch: number;
  epochs: number;
  seconds?: number;
  mAP50?: number | null;
  mAP5095?: number | null;
  precision?: number | null;
  recall?: number | null;
  boxLoss?: number | null;
  clsLoss?: number | null;
  valBoxLoss?: number | null;
}

export interface TrainingJob {
  id: string;
  datasetId: string;
  status: "starting" | "running" | "done" | "failed" | "cancelled" | "interrupted";
  message: string;
  error: string | null;
  epoch: number;
  epochs: number;
  batch: number;
  batches: number;
  progress: number;
  history: EpochStat[];
  bestMAP50: number | null;
  etaSeconds: number | null;
  params: { epochs: number; imgsz: number; batch: number; patience: number; modelName?: string | null; buildId: string; classes?: string[] };
  modelId: string | null;
  startedAt: string;
  finishedAt: string | null;
  canResume?: boolean;
}

export interface TrainParams {
  buildId: string;
  epochs: number;
  imgsz: number;
  batch: number;
  patience: number;
  modelName?: string | null;
}

/** An image control the camera supports (exposure, gain, white balance, ...). */
export interface CameraControl {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  default: number;
  value: number;
  auto: boolean;
  autoSupported: boolean;
}

/** Saved control values: { exposure: { value: -6, auto: false }, ... } */
export type CameraControlValues = Record<string, { value: number | null; auto: boolean }>;

/** A size the camera really supports, with its top frame rate. */
export interface CameraMode {
  width: number;
  height: number;
  maxFps: number;
  formats: string[];
}

/** Header of a Run Setup preview frame (no model, just the camera). */
export interface PreviewHeader {
  type: "preview";
  cameraId: string;
  seq: number;
  width: number;
  height: number;
  sourceWidth: number;
  sourceHeight: number;
  pixelFormat: string | null;
  warning: string | null;
  cameraFps: number | null;
  sharpness: number | null;
  brightness: number | null;
}

export interface CameraCheckItem {
  key: string;
  label: string;
  status: "ok" | "warn" | "error";
  value: string;
  tip: string | null;
}

export interface CameraCheckResult {
  ok: boolean;
  items: CameraCheckItem[];
  preview: string | null;
  measured?: { width: number; height: number; fps: number; format: string | null; brightness: number; sharpness: number; openSeconds: number };
}

export interface GpuLive {
  utilization: number;
  memoryUsedMb: number;
  memoryTotalMb: number;
  temperatureC: number;
  powerW?: number;
}

export interface GpuSystemInfo {
  cuda: boolean;
  cudaVersion: string | null;
  driverVersion: string | null;
  gpus: { index: number; name: string; memoryTotalMb: number; computeCapability?: string; usable?: boolean; live?: GpuLive | null }[];
}

export interface RunRecord {
  id: string;
  name: string | null;
  notes: string | null;
  startedAt: string;
  endedAt: string | null;
  status: "running" | "completed" | "interrupted";
  model: { id: string; name: string; modelType: string | null; backendModelId: string | null };
  company: string | null;
  project: string | null;
  projectId: string | null;
  user: { id: string; email?: string | null } | null;
  cameraName: string | null;
  config: {
    live?: LiveSettings;
    camera?: { cameraId: string; cameraName?: string; width: number; height: number; fps: number; pixelFormat?: string };
    precision?: string;
    presetName?: string | null;
  };
  analytics: Partial<RunAnalytics>;
  stats: RunStats;
  defectCount: number;
  syncState: "pending" | "synced" | "local_only";
  syncError: string | null;
  backendRunId: string | null;
}

export interface DownloadJob {
  id: string;
  modelId: string;
  status: "running" | "done" | "failed";
  bytesDone: number;
  bytesTotal: number | null;
  error: string | null;
}

export interface StartRunRequest {
  modelId: string;
  camera: {
    cameraId: string;
    cameraName?: string;
    width: number;
    height: number;
    fps: number;
    pixelFormat?: "auto" | "mjpg" | "yuy2";
    controls?: CameraControlValues | null;
  };
  live: LiveSettings;
  precision: "fp32" | "fp16" | "trt";
  gpuIndex?: number | null;
  streamQuality?: number;
  presetName?: string | null;
}

// ---------- client ----------

export class EngineError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

export class EngineClient {
  constructor(readonly baseUrl: string, readonly wsUrl: string, private readonly token: string) {}

  private async request<T>(method: string, path: string, body?: unknown): Promise<T> {
    let res: Response;
    try {
      res = await fetch(this.baseUrl + path, {
        method,
        headers: { "x-engine-token": this.token, ...(body !== undefined ? { "Content-Type": "application/json" } : {}) },
        body: body !== undefined ? JSON.stringify(body) : undefined,
      });
    } catch {
      throw new EngineError("Inference engine is not reachable", 0);
    }
    const data = await res.json().catch(() => null);
    if (!res.ok) {
      const msg = data?.error ?? (typeof data?.detail === "string" ? data.detail : null) ?? `Engine error ${res.status}`;
      throw new EngineError(String(Array.isArray(data?.detail) ? data.detail.map((d: { msg: string }) => d.msg).join("; ") : msg), res.status);
    }
    return data as T;
  }

  status = () => this.request<EngineStatus>("GET", "/status");
  gpus = () => this.request<GpuSystemInfo>("GET", "/gpus");
  storage = () => this.request<StorageStatus>("GET", "/storage");
  setRetention = (retentionDays: number) => this.request<StorageStatus>("PUT", "/storage/config", { retentionDays });
  cleanupStorage = () => this.request<StorageStatus>("POST", "/storage/cleanup");
  // ----- datasets -----
  datasets = () => this.request<{ datasets: DatasetSummary[] }>("GET", "/datasets").then((r) => r.datasets);
  createDataset = (name: string, classes: string[]) =>
    this.request<{ dataset: DatasetSummary }>("POST", "/datasets", { name, classes }).then((r) => r.dataset);
  dataset = (id: string) => this.request<{ dataset: DatasetSummary; classCounts: { classes: string[]; boxes: number[] } }>("GET", `/datasets/${id}`);
  renameDataset = (id: string, name: string) => this.request<{ dataset: DatasetSummary }>("PATCH", `/datasets/${id}`, { name }).then((r) => r.dataset);
  deleteDataset = (id: string) => this.request("DELETE", `/datasets/${id}`);
  addClass = (id: string, name: string) => this.request<{ dataset: DatasetSummary }>("POST", `/datasets/${id}/classes`, { name }).then((r) => r.dataset);
  renameClass = (id: string, index: number, name: string) =>
    this.request<{ dataset: DatasetSummary }>("PATCH", `/datasets/${id}/classes/${index}`, { name }).then((r) => r.dataset);
  deleteClass = (id: string, index: number) => this.request<{ dataset: DatasetSummary }>("DELETE", `/datasets/${id}/classes/${index}`).then((r) => r.dataset);
  datasetImages = (id: string) => this.request<{ images: DatasetImage[] }>("GET", `/datasets/${id}/images`).then((r) => r.images);
  captureImage = (id: string) => this.request<{ image: DatasetImage }>("POST", `/datasets/${id}/capture`).then((r) => r.image);
  importImages = (id: string, paths: string[]) =>
    this.request<{ added: DatasetImage[]; skipped: string[] }>("POST", `/datasets/${id}/import`, { paths });
  deleteImage = (id: string, imgId: string) => this.request("DELETE", `/datasets/${id}/images/${imgId}`);
  getLabels = (id: string, imgId: string) => this.request<{ labelled: boolean; boxes: LabelBox[] }>("GET", `/datasets/${id}/images/${imgId}/labels`);
  putLabels = (id: string, imgId: string, boxes: LabelBox[] | null) =>
    this.request<{ labelled: boolean; boxes: LabelBox[] }>("PUT", `/datasets/${id}/images/${imgId}/labels`, { boxes });
  augmentations = () => this.request<{ augmentations: AugmentationInfo[] }>("GET", "/augmentations").then((r) => r.augmentations);
  augmentPreview = (id: string, augmentations: Record<string, boolean>) =>
    this.request<{ samples: string[] }>("POST", `/datasets/${id}/augment/preview`, { augmentations }).then((r) => r.samples);
  splitPreview = (id: string, valPercent: number) => this.request<SplitPreview>("GET", `/datasets/${id}/split-preview?valPercent=${valPercent}`);
  builds = (id: string) => this.request<{ builds: BuildInfo[] }>("GET", `/datasets/${id}/builds`).then((r) => r.builds);
  startBuild = (id: string, req: { valPercent: number; targetTrain: number; augmentations: Record<string, boolean> }) =>
    this.request<{ job: BuildJob }>("POST", `/datasets/${id}/builds`, req).then((r) => r.job);
  buildJob = (jobId: string) => this.request<{ job: BuildJob }>("GET", `/jobs/build/${jobId}`).then((r) => r.job);
  cancelBuild = (jobId: string) => this.request("POST", `/jobs/build/${jobId}/cancel`);
  trainings = (id: string) => this.request<{ trainings: TrainingJob[] }>("GET", `/datasets/${id}/trainings`).then((r) => r.trainings);
  startTraining = (id: string, p: TrainParams) => this.request<{ job: TrainingJob }>("POST", `/datasets/${id}/trainings`, p).then((r) => r.job);
  resumeTraining = (id: string, trainId: string) =>
    this.request<{ job: TrainingJob }>("POST", `/datasets/${id}/trainings/${trainId}/resume`).then((r) => r.job);
  currentTraining = () => this.request<{ job: TrainingJob | null }>("GET", "/training").then((r) => r.job);
  stopTraining = () => this.request("POST", "/training/stop");
  datasetImageUrl(id: string, imgId: string, thumb = false): string {
    return `${this.baseUrl}/datasets/${id}/images/${imgId}/file?thumb=${thumb}&t=${this.token}`;
  }

  /** Sizes / top frame rates the camera supports, or null if it can't report them. */
  cameraModes = (cameraId: string, name?: string) =>
    this.request<{ modes: CameraMode[] | null }>("GET", `/cameras/modes?cameraId=${encodeURIComponent(cameraId)}${name ? `&name=${encodeURIComponent(name)}` : ""}`).then((r) => r.modes);
  cameraControls = (cameraId: string) =>
    this.request<{ controls: CameraControl[] | null }>("GET", `/cameras/controls?cameraId=${encodeURIComponent(cameraId)}`).then((r) => r.controls);
  applyCameraControls = (cameraId: string, values: CameraControlValues) =>
    this.request<{ applied: string[]; skipped: string[]; controls: CameraControl[] }>("POST", "/cameras/controls", { cameraId, values });
  previewStart = (camera: StartRunRequest["camera"], maxWidth?: number) => this.request("POST", "/preview/start", { camera, maxWidth });
  previewKeepalive = () => this.request<{ active: boolean }>("POST", "/preview/keepalive");
  previewStop = () => this.request("POST", "/preview/stop");
  /** Opens the camera for a few seconds and reports size, speed, format, brightness and focus. */
  checkCamera = (camera: StartRunRequest["camera"]) => this.request<CameraCheckResult>("POST", "/cameras/check", { camera });
  cameras = () => this.request<{ cameras: CameraInfo[] }>("GET", "/cameras").then((r) => r.cameras);
  models = () => this.request<{ models: StationModel[] }>("GET", "/models").then((r) => r.models);
  importModel = (path: string, name?: string) =>
    this.request<{ model: StationModel }>("POST", "/models/import", { path, name }).then((r) => r.model);
  downloadModel = (info: Record<string, unknown>) =>
    this.request<{ job: DownloadJob }>("POST", "/models/download", info).then((r) => r.job);
  downloadStatus = (jobId: string) =>
    this.request<{ job: DownloadJob }>("GET", `/models/download/${jobId}`).then((r) => r.job);
  optimizeModel = (id: string, gpuIndex?: number | null) =>
    this.request<{ job: OptimizeJob }>("POST", `/models/${encodeURIComponent(id)}/optimize${gpuIndex != null ? `?gpu_index=${gpuIndex}` : ""}`).then((r) => r.job);
  optimizeStatus = (jobId: string) => this.request<{ job: OptimizeJob }>("GET", `/models/optimize/${jobId}`).then((r) => r.job);
  deleteModel = (id: string) => this.request("DELETE", `/models/${encodeURIComponent(id)}`);

  startRun = (req: StartRunRequest) => this.request<EngineStatus>("POST", "/runs/start", req);
  stopRun = () => this.request<{ run: RunRecord | null }>("POST", "/runs/stop").then((r) => r.run);
  updateLive = (patch: Partial<LiveSettings>) =>
    this.request<{ live: LiveSettings }>("PATCH", "/runs/live", patch).then((r) => r.live);
  runs = () => this.request<{ runs: RunRecord[] }>("GET", "/runs").then((r) => r.runs);
  run = (id: string) => this.request<{ run: RunRecord; defects: DefectEntry[] }>("GET", `/runs/${id}`);
  deleteRun = (id: string) => this.request("DELETE", `/runs/${id}`);
  updateRunMeta = (id: string, meta: { name?: string | null; notes?: string | null }) =>
    this.request<{ run: RunRecord }>("PATCH", `/runs/${id}`, meta).then((r) => r.run);
  syncNow = () => this.request("POST", "/sync/now");

  setSession = (session: { apiBase: string; headers: Record<string, string>; user: Record<string, unknown>; stationName?: string; uploadEnabled?: boolean }) =>
    this.request("POST", "/session", session);
  clearSession = () => this.request("DELETE", "/session");

  defectImageUrl(runId: string, defectId: string, size: "full" | "thumb" = "full"): string {
    return `${this.baseUrl}/runs/${runId}/defects/${defectId}/image?size=${size}&t=${this.token}`;
  }

  streamUrl(): string {
    return `${this.wsUrl}?t=${this.token}`;
  }
}

/** Current engine process info (from the main process) and a client when it is ready. */
export function useEngine(): { info: EngineInfo | null; client: EngineClient | null } {
  const [info, setInfo] = useState<EngineInfo | null>(null);
  useEffect(() => {
    let alive = true;
    void window.station.engine.info().then((i) => alive && setInfo(i));
    const off = window.station.engine.onChange((i) => setInfo(i));
    return () => {
      alive = false;
      off();
    };
  }, []);
  const client = useMemo(
    () => (info?.state === "ready" && info.baseUrl && info.wsUrl && info.token ? new EngineClient(info.baseUrl, info.wsUrl, info.token) : null),
    [info?.state, info?.baseUrl, info?.wsUrl, info?.token],
  );
  return { info, client };
}
