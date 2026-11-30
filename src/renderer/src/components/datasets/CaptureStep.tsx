import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { toast } from "sonner";
import { ArrowRight, Camera, FolderInput, Loader2, Pause, Play, Trash2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import type { CameraInfo, DatasetImage, DatasetSummary, StartRunRequest } from "@/lib/engine";
import { listPresets, loadLastConfig } from "@/lib/presets";
import { useStation } from "@/lib/station";
import { DownloadDatasetButton } from "./DownloadDatasetButton";
import { usePreviewStream } from "@/lib/usePreviewStream";
import { cn, errorMessage } from "@/lib/utils";

const LAST = "__last__";
const INTERVALS = [1, 2, 3, 5, 10];

/** Step ① — photos from the station camera (with saved camera settings), or imported files. */
export function CaptureStep({ dataset, onChanged, onNext }: { dataset: DatasetSummary; onChanged(): void; onNext(): void }) {
  const { client, status } = useStation();
  const presets = useMemo(() => listPresets(), []);
  const last = useMemo(() => loadLastConfig(), []);
  const [source, setSource] = useState<string>(() => localStorage.getItem("station.capture.source") ?? (last ? LAST : presets[0]?.id ?? LAST));
  const [cameras, setCameras] = useState<CameraInfo[]>([]);
  const [recent, setRecent] = useState<DatasetImage[]>([]);
  const [count, setCount] = useState(dataset.imageCount);
  const [capturing, setCapturing] = useState(false);
  const [flash, setFlash] = useState(false);
  const [auto, setAuto] = useState(false);
  const [interval, setIntervalS] = useState(2);
  const [importing, setImporting] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const running = status?.state === "running";

  useEffect(() => {
    if (!client) return;
    void client.cameras().then(setCameras).catch(() => undefined);
    void client.datasetImages(dataset.id).then((imgs) => {
      setCount(imgs.length);
      setRecent(imgs.slice(-12).reverse());
    });
  }, [client, dataset.id]);

  // Camera + its saved settings come from a Run Setup preset (or the last Run Setup), so photos match inspection.
  const cfg = source === LAST ? last : (presets.find((p) => p.id === source) ?? last);
  const camera: StartRunRequest["camera"] | null = useMemo(() => {
    if (!cfg || cameras.length === 0) return null;
    const byName = cfg.cameraName ? cameras.filter((c) => c.name === cfg.cameraName) : [];
    const cam = byName.length === 1 ? byName[0] : (cameras.find((c) => c.id === cfg.cameraId) ?? cameras[0]);
    return { cameraId: cam.id, cameraName: cam.name, width: cfg.width, height: cfg.height, fps: cfg.fps, pixelFormat: cfg.pixelFormat ?? "auto" };
  }, [cfg, cameras]);

  const { hdr, error, starting } = usePreviewStream({
    camera,
    controls: cfg?.cameraControls ?? null,
    enabled: !!camera && !running,
    maxWidth: 1280,
    canvasRef,
  });

  const capture = useCallback(async () => {
    if (!client || capturing || !hdr) return;
    setCapturing(true);
    try {
      const img = await client.captureImage(dataset.id);
      setRecent((r) => [img, ...r].slice(0, 12));
      setCount((c) => c + 1);
      setFlash(true);
      window.setTimeout(() => setFlash(false), 120);
    } catch (err) {
      toast.error(`Capture failed: ${errorMessage(err)}`);
      setAuto(false);
    } finally {
      setCapturing(false);
    }
  }, [client, capturing, hdr, dataset.id]);

  // Space = capture (ignored while typing in a field).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (e.code === "Space" && !["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName) && !t.isContentEditable) {
        e.preventDefault();
        void capture();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [capture]);

  // Auto-capture every N seconds while the operator moves parts around.
  const captureRef = useRef(capture);
  captureRef.current = capture;
  useEffect(() => {
    if (!auto) return;
    const t = window.setInterval(() => void captureRef.current(), interval * 1000);
    return () => window.clearInterval(t);
  }, [auto, interval]);

  useEffect(() => () => onChanged(), []); // eslint-disable-line react-hooks/exhaustive-deps

  const importFiles = async () => {
    if (!client) return;
    const paths = await window.station.dialog.openImages();
    if (!paths.length) return;
    setImporting(true);
    try {
      const r = await client.importImages(dataset.id, paths);
      setCount((c) => c + r.added.length);
      setRecent((rec) => [...r.added.slice().reverse(), ...rec].slice(0, 12));
      toast.success(`Imported ${r.added.length} image(s)`, { description: r.skipped.length ? `Skipped ${r.skipped.length} unreadable file(s)` : undefined });
      onChanged();
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setImporting(false);
    }
  };

  const remove = async (img: DatasetImage) => {
    if (!client) return;
    try {
      await client.deleteImage(dataset.id, img.id);
      setRecent((r) => r.filter((x) => x.id !== img.id));
      setCount((c) => c - 1);
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  return (
    <div className="flex h-full min-h-0">
      <div className="relative min-w-0 flex-1 bg-black">
        <canvas ref={canvasRef} className="h-full w-full object-contain" />
        {flash && <div className="pointer-events-none absolute inset-0 bg-white/40" />}
        {running ? (
          <Overlay>An inspection is running. Stop it to capture photos.</Overlay>
        ) : !cfg ? (
          <Overlay>Set up a camera in Run Setup first (camera, size and settings), then come back.</Overlay>
        ) : error ? (
          <Overlay className="text-red-400">{error}</Overlay>
        ) : (
          (starting || !hdr) && (
            <Overlay>
              <Loader2 className="mr-2 h-5 w-5 animate-spin" /> Opening camera…
            </Overlay>
          )
        )}
        {hdr && (
          <div className="tabular absolute bottom-3 left-3 rounded-md bg-black/70 px-3 py-1.5 text-xs text-slate-200">
            {hdr.sourceWidth}×{hdr.sourceHeight} {hdr.pixelFormat ?? ""} · {hdr.cameraFps?.toFixed(0)} fps · brightness {hdr.brightness?.toFixed(0)}/255 · focus {hdr.sharpness?.toFixed(0)}
          </div>
        )}
      </div>

      <aside className="flex w-[340px] shrink-0 flex-col border-l">
        <div className="space-y-4 border-b p-4">
          <div className="space-y-1">
            <p className="text-3xl font-semibold tabular">{count}</p>
            <p className="text-xs text-muted-foreground">photos in this dataset · aim for 50–200, including defects</p>
          </div>
          <div className="space-y-2">
            <Label className="text-xs">Camera settings from</Label>
            <Select
              value={source}
              onValueChange={(v) => {
                setSource(v);
                localStorage.setItem("station.capture.source", v);
              }}
            >
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {last && <SelectItem value={LAST}>Last Run Setup settings</SelectItem>}
                {presets.map((p) => (
                  <SelectItem key={p.id} value={p.id}>
                    Preset: {p.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            {camera && (
              <p className="text-xs text-muted-foreground">
                {camera.cameraName} · {camera.width}×{camera.height}
              </p>
            )}
          </div>
          <Button size="lg" className="w-full" onClick={() => void capture()} disabled={!hdr || capturing}>
            <Camera className="mr-2 h-5 w-5" /> Capture <span className="ml-2 text-xs opacity-70">(Space)</span>
          </Button>
          <div className="flex items-center gap-2">
            <Button variant={auto ? "secondary" : "outline"} className="flex-1" onClick={() => setAuto((a) => !a)} disabled={!hdr}>
              {auto ? <Pause className="mr-2 h-4 w-4" /> : <Play className="mr-2 h-4 w-4" />}
              {auto ? "Stop auto" : "Auto-capture"}
            </Button>
            <Select value={String(interval)} onValueChange={(v) => setIntervalS(Number(v))}>
              <SelectTrigger className="w-24" aria-label="Auto-capture interval">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {INTERVALS.map((s) => (
                  <SelectItem key={s} value={String(s)}>
                    every {s}s
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <Button variant="outline" className="w-full" onClick={() => void importFiles()} disabled={importing}>
            {importing ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : <FolderInput className="mr-2 h-4 w-4" />} Import images
          </Button>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto p-4">
          <p className="mb-2 text-xs text-muted-foreground">Latest photos</p>
          <div className="grid grid-cols-3 gap-2">
            {recent.map((img) => (
              <div key={img.id} className="group relative overflow-hidden rounded border">
                {client && <img src={client.datasetImageUrl(dataset.id, img.id, true)} alt="" className="aspect-[4/3] w-full object-cover" loading="lazy" />}
                <button
                  type="button"
                  onClick={() => void remove(img)}
                  className="absolute right-1 top-1 hidden rounded bg-black/70 p-1 text-white group-hover:block"
                  title="Delete photo"
                >
                  <Trash2 className="h-3 w-3" />
                </button>
              </div>
            ))}
          </div>
          <p className="mt-4 text-xs text-muted-foreground">
            Tips: move and rotate the parts between shots, include every defect type several times, and keep the same lighting you'll use on the line.
          </p>
        </div>

        <div className="space-y-2 border-t p-4">
          <DownloadDatasetButton dataset={dataset} labelledOnly={false} count={count} />
          <Button className="w-full" onClick={onNext} disabled={count === 0}>
            Next: Label <ArrowRight className="ml-2 h-4 w-4" />
          </Button>
        </div>
      </aside>
    </div>
  );
}

function Overlay({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={cn("absolute inset-0 flex items-center justify-center p-6 text-center text-slate-300", className)}>{children}</div>;
}
