import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { CartesianGrid, Line, LineChart, XAxis, YAxis } from "recharts";
import { CheckCircle2, Loader2, Play, RotateCcw, Sparkles, Square } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Progress } from "@/components/ui/progress";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import type { BuildInfo, DatasetSummary, TrainingJob } from "@/lib/engine";
import { useStation } from "@/lib/station";
import { errorMessage, formatDateTime } from "@/lib/utils";
import { SELECTED_MODEL_KEY } from "@/pages/ModelsPage";
import type { Page } from "@/App";

const chartConfig = {
  mAP50: { label: "mAP50 %", color: "hsl(var(--success))" },
  mAP5095: { label: "mAP50-95 %", color: "hsl(var(--primary))" },
  boxLoss: { label: "Box loss", color: "hsl(var(--warning))" },
} satisfies ChartConfig;

function fmtDuration(s: number | null | undefined): string {
  if (s == null) return "–";
  const m = Math.floor(s / 60);
  return m >= 60 ? `${Math.floor(m / 60)}h ${m % 60}m` : m > 0 ? `${m}m ${Math.round(s % 60)}s` : `${Math.round(s)}s`;
}

/** Step ④ — train YOLOv8s on a built training set, with live progress. */
export function TrainStep({ dataset, onTrained, onNavigate, onGoAugment }: { dataset: DatasetSummary; onTrained(): void; onNavigate(p: Page): void; onGoAugment(): void }) {
  const { client, status } = useStation();
  const [builds, setBuilds] = useState<BuildInfo[]>([]);
  const [buildId, setBuildId] = useState("");
  const [epochs, setEpochs] = useState(100);
  const [imgsz, setImgsz] = useState(640);
  const [batch, setBatch] = useState(-1);
  const [patience, setPatience] = useState(30);
  const [modelName, setModelName] = useState(`${dataset.name} v1`);
  const [job, setJob] = useState<TrainingJob | null>(null);
  const [history, setHistory] = useState<TrainingJob[]>([]);
  const [starting, setStarting] = useState(false);
  const poll = useRef<number | undefined>(undefined);
  const inspecting = status?.state === "running";
  const otherTraining = status?.training && status.training.datasetId !== dataset.id;

  const loadLists = useCallback(async () => {
    if (!client) return;
    const [b, t] = await Promise.all([client.builds(dataset.id), client.trainings(dataset.id)]);
    setBuilds(b);
    setBuildId((cur) => cur || b[0]?.id || "");
    setHistory(t);
    const live = t.find((x) => x.status === "running" || x.status === "starting");
    if (live) setJob(live);
    const done = t.filter((x) => x.status === "done").length;
    setModelName((n) => (n === `${dataset.name} v1` ? `${dataset.name} v${done + 1}` : n));
  }, [client, dataset.id, dataset.name]);

  useEffect(() => {
    void loadLists();
  }, [loadLists]);

  // Follow the running training.
  useEffect(() => {
    if (!client || !job || !["starting", "running"].includes(job.status)) return;
    window.clearInterval(poll.current);
    poll.current = window.setInterval(async () => {
      try {
        const j = await client.currentTraining();
        if (!j || j.id !== job.id) return;
        setJob(j);
        if (!["starting", "running"].includes(j.status)) {
          window.clearInterval(poll.current);
          if (j.status === "done") {
            toast.success("Training finished", { description: j.message });
            onTrained();
          } else if (j.status === "failed") toast.error("Training failed", { description: j.error ?? undefined });
          void loadLists();
        }
      } catch {
        /* engine restarting */
      }
    }, 1500);
    return () => window.clearInterval(poll.current);
  }, [client, job?.id, job?.status]); // eslint-disable-line react-hooks/exhaustive-deps

  const start = async () => {
    if (!client || !buildId) return;
    setStarting(true);
    try {
      setJob(await client.startTraining(dataset.id, { buildId, epochs, imgsz, batch, patience, modelName: modelName.trim() || null }));
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setStarting(false);
    }
  };

  const resume = async (t: TrainingJob) => {
    if (!client) return;
    try {
      setJob(await client.resumeTraining(dataset.id, t.id));
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const stop = async () => {
    if (!client || !window.confirm("Stop training? You can resume it later from where it stopped.")) return;
    await client.stopTraining().catch((err) => toast.error(errorMessage(err)));
  };

  const useModel = (modelId: string) => {
    localStorage.setItem(SELECTED_MODEL_KEY, modelId);
    onNavigate("setup");
  };

  const active = job && ["starting", "running"].includes(job.status);
  const chartData = useMemo(
    () =>
      (job?.history ?? []).map((h) => ({
        epoch: h.epoch,
        mAP50: h.mAP50 != null ? +(h.mAP50 * 100).toFixed(1) : null,
        mAP5095: h.mAP5095 != null ? +(h.mAP5095 * 100).toFixed(1) : null,
        boxLoss: h.boxLoss ?? null,
      })),
    [job?.history],
  );

  if (builds.length === 0) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 p-8 text-center">
        <Sparkles className="h-10 w-10 text-muted-foreground" />
        <p className="font-medium">Build a training set first</p>
        <p className="text-sm text-muted-foreground">Training uses the augmented set from the Augment step.</p>
        <Button onClick={onGoAugment}>Go to Augment</Button>
      </div>
    );
  }

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto grid max-w-6xl gap-5 p-6 lg:grid-cols-[380px_1fr]">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Training settings</CardTitle>
            <CardDescription>Base model: YOLOv8s (downloaded once, then cached).</CardDescription>
          </CardHeader>
          <CardContent>
            <fieldset disabled={!!active} className="space-y-4">
              <div className="space-y-2">
                <Label>Training set</Label>
                <Select value={buildId} onValueChange={setBuildId}>
                  <SelectTrigger aria-label="Training set">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {builds.map((b) => (
                      <SelectItem key={b.id} value={b.id}>
                        {b.trainImages} train + {b.valImages} val · {formatDateTime(b.createdAt)}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div className="space-y-2">
                <Label htmlFor="model-name">Model name</Label>
                <Input id="model-name" maxLength={60} value={modelName} onChange={(e) => setModelName(e.target.value)} />
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div className="space-y-2">
                  <Label htmlFor="epochs">Epochs</Label>
                  <Input id="epochs" type="number" min={1} max={1000} value={epochs} onChange={(e) => setEpochs(Math.max(1, Math.min(1000, Number(e.target.value) || 1)))} />
                </div>
                <div className="space-y-2">
                  <Label>Image size</Label>
                  <Select value={String(imgsz)} onValueChange={(v) => setImgsz(Number(v))}>
                    <SelectTrigger aria-label="Image size">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {[320, 480, 640, 800, 960, 1280].map((s) => (
                        <SelectItem key={s} value={String(s)}>
                          {s} px{s === 640 ? " (recommended)" : ""}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
                <div className="space-y-2">
                  <Label>Batch size</Label>
                  <Select value={String(batch)} onValueChange={(v) => setBatch(Number(v))}>
                    <SelectTrigger aria-label="Batch size">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="-1">Auto (fits GPU)</SelectItem>
                      {[4, 8, 16, 32].map((b) => (
                        <SelectItem key={b} value={String(b)}>
                          {b}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
                <div className="space-y-2">
                  <Label htmlFor="patience">Early stop after</Label>
                  <Input id="patience" type="number" min={0} max={500} value={patience} onChange={(e) => setPatience(Math.max(0, Math.min(500, Number(e.target.value) || 0)))} />
                </div>
              </div>
              <p className="text-xs text-muted-foreground">
                Early stop: training ends when accuracy hasn't improved for that many epochs (0 = never). Bigger image sizes find small defects better but train slower and use more GPU memory.
              </p>
            </fieldset>
            <div className="pt-4">
              {active ? (
                <Button variant="destructive" className="w-full" onClick={() => void stop()}>
                  <Square className="mr-2 h-4 w-4" /> Stop training
                </Button>
              ) : (
                <Button className="w-full" onClick={() => void start()} disabled={starting || !buildId || inspecting || !!otherTraining}>
                  {starting ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : <Play className="mr-2 h-4 w-4" />} Start training
                </Button>
              )}
              {inspecting && <p className="pt-2 text-xs text-amber-500">Stop the running inspection first — training needs the GPU.</p>}
              {otherTraining && <p className="pt-2 text-xs text-amber-500">Another dataset is training right now.</p>}
            </div>
          </CardContent>
        </Card>

        <div className="space-y-5">
          <Card>
            <CardHeader>
              <CardTitle className="text-base">Progress</CardTitle>
              <CardDescription>{job ? job.message : "Not started yet."}</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              {job && (
                <>
                  <div className="space-y-1">
                    <Progress value={job.progress * 100} />
                    <div className="tabular flex flex-wrap justify-between gap-2 text-xs text-muted-foreground">
                      <span>
                        Epoch {job.epoch}/{job.epochs}
                        {job.batches ? ` · batch ${job.batch}/${job.batches}` : ""}
                      </span>
                      <span>Best mAP50: {job.bestMAP50 != null ? `${(job.bestMAP50 * 100).toFixed(1)}%` : "–"}</span>
                      <span>{active ? `About ${fmtDuration(job.etaSeconds)} left` : job.finishedAt ? `Finished ${formatDateTime(job.finishedAt)}` : ""}</span>
                    </div>
                  </div>
                  {chartData.length > 0 && (
                    <ChartContainer config={chartConfig} className="h-[260px] w-full">
                      <LineChart data={chartData}>
                        <CartesianGrid vertical={false} />
                        <XAxis dataKey="epoch" tickLine={false} />
                        <YAxis yAxisId="pct" domain={[0, 100]} tickLine={false} width={32} />
                        <YAxis yAxisId="loss" orientation="right" tickLine={false} width={36} />
                        <ChartTooltip content={<ChartTooltipContent />} />
                        <Line yAxisId="pct" dataKey="mAP50" stroke="var(--color-mAP50)" dot={false} strokeWidth={2} isAnimationActive={false} />
                        <Line yAxisId="pct" dataKey="mAP5095" stroke="var(--color-mAP5095)" dot={false} strokeWidth={2} isAnimationActive={false} />
                        <Line yAxisId="loss" dataKey="boxLoss" stroke="var(--color-boxLoss)" dot={false} strokeWidth={1.5} strokeDasharray="4 3" isAnimationActive={false} />
                      </LineChart>
                    </ChartContainer>
                  )}
                  {job.status === "failed" && <p className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive">{job.error}</p>}
                  {job.status === "done" && job.modelId && (
                    <div className="flex items-center justify-between rounded-md border border-emerald-500/40 bg-emerald-500/10 p-3 text-sm">
                      <span className="flex items-center gap-2 text-emerald-500">
                        <CheckCircle2 className="h-4 w-4" /> {job.message}
                      </span>
                      <Button size="sm" onClick={() => useModel(job.modelId!)}>
                        Use in Run Setup
                      </Button>
                    </div>
                  )}
                </>
              )}
            </CardContent>
          </Card>

          {history.length > 0 && (
            <Card>
              <CardHeader>
                <CardTitle className="text-base">Past trainings</CardTitle>
              </CardHeader>
              <CardContent className="space-y-2">
                {history.map((t) => (
                  <div key={t.id} className="flex items-center justify-between gap-3 rounded-md border p-2 text-sm">
                    <div className="min-w-0">
                      <p className="truncate font-medium">{t.params.modelName || t.id}</p>
                      <p className="text-xs text-muted-foreground">
                        {formatDateTime(t.startedAt)} · {t.history.length}/{t.params.epochs} epochs · best mAP50{" "}
                        {t.bestMAP50 != null ? `${(t.bestMAP50 * 100).toFixed(1)}%` : "–"} · {t.status}
                      </p>
                    </div>
                    {t.status === "done" && t.modelId ? (
                      <Button size="sm" variant="outline" onClick={() => useModel(t.modelId!)}>
                        Use
                      </Button>
                    ) : t.canResume && !active ? (
                      <Button size="sm" variant="outline" onClick={() => void resume(t)} disabled={inspecting}>
                        <RotateCcw className="mr-1.5 h-3.5 w-3.5" /> Resume
                      </Button>
                    ) : null}
                  </div>
                ))}
              </CardContent>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
