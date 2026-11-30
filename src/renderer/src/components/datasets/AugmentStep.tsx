import { useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { ArrowRight, Eye, Loader2, Wand2, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Progress } from "@/components/ui/progress";
import { Slider } from "@/components/ui/slider";
import type { AugmentationInfo, BuildInfo, BuildJob, DatasetSummary, SplitPreview } from "@/lib/engine";
import { useStation } from "@/lib/station";
import { errorMessage, formatDateTime } from "@/lib/utils";

const SETTINGS_KEY = (id: string) => `station.augment.${id}`;

/** Step ③ — split train/validation, pick which effects to use, and build the training set. */
export function AugmentStep({ dataset, onBuilt, onNext, onGoLabel }: { dataset: DatasetSummary; onBuilt(): void; onNext(): void; onGoLabel(): void }) {
  const { client } = useStation();
  const saved = (() => {
    try {
      return JSON.parse(localStorage.getItem(SETTINGS_KEY(dataset.id)) || "null");
    } catch {
      return null;
    }
  })();
  const [options, setOptions] = useState<AugmentationInfo[]>([]);
  const [enabled, setEnabled] = useState<Record<string, boolean>>(saved?.enabled ?? {});
  const [valPercent, setValPercent] = useState<number>(saved?.valPercent ?? 20);
  const [target, setTarget] = useState<number>(saved?.target ?? 1000);
  const [counts, setCounts] = useState<{ classes: string[]; boxes: number[] } | null>(null);
  const [split, setSplit] = useState<SplitPreview | null>(null);
  const [samples, setSamples] = useState<string[] | null>(null);
  const [previewing, setPreviewing] = useState(false);
  const [job, setJob] = useState<BuildJob | null>(null);
  const [builds, setBuilds] = useState<BuildInfo[]>([]);
  const poll = useRef<number | undefined>(undefined);

  const labelled = dataset.labelledCount;
  const unlabelled = dataset.imageCount - labelled;
  const nValEst = valPercent > 0 ? Math.min(labelled - 1, Math.max(1, Math.round((labelled * valPercent) / 100))) : 0;
  // The engine's real split (every class gets its share of validation photos); estimate until it arrives.
  const nVal = split?.valImages ?? nValEst;
  const nTrain = split?.trainImages ?? Math.max(0, labelled - nVal);
  const extra = Math.max(0, target - nTrain);

  useEffect(() => {
    if (!client) return;
    void client.augmentations().then((list) => {
      setOptions(list);
      setEnabled((cur) => Object.fromEntries(list.map((a) => [a.key, cur[a.key] ?? a.default])));
    });
    void client.dataset(dataset.id).then((r) => setCounts(r.classCounts));
    void client.builds(dataset.id).then(setBuilds);
    return () => window.clearInterval(poll.current);
  }, [client, dataset.id]);

  useEffect(() => {
    if (!client) return;
    let stale = false;
    void client
      .splitPreview(dataset.id, valPercent)
      .then((r) => !stale && setSplit(r))
      .catch(() => undefined);
    return () => {
      stale = true;
    };
  }, [client, dataset.id, valPercent, labelled]);

  useEffect(() => {
    localStorage.setItem(SETTINGS_KEY(dataset.id), JSON.stringify({ enabled, valPercent, target }));
  }, [enabled, valPercent, target, dataset.id]);

  const preview = async () => {
    if (!client) return;
    setPreviewing(true);
    try {
      setSamples(await client.augmentPreview(dataset.id, enabled));
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setPreviewing(false);
    }
  };

  const build = async () => {
    if (!client) return;
    try {
      const j = await client.startBuild(dataset.id, { valPercent, targetTrain: target, augmentations: enabled });
      setJob(j);
      window.clearInterval(poll.current);
      poll.current = window.setInterval(async () => {
        try {
          const s = await client.buildJob(j.id);
          setJob(s);
          if (s.status !== "running") {
            window.clearInterval(poll.current);
            if (s.status === "done") {
              toast.success(s.message);
              setBuilds(await client.builds(dataset.id));
              onBuilt();
            } else if (s.status === "failed") toast.error(s.error ?? "Build failed");
          }
        } catch {
          /* engine restarting */
        }
      }, 500);
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const running = job?.status === "running";
  const noneOn = options.length > 0 && !options.some((o) => enabled[o.key]);

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-6xl space-y-5 p-6">
        {unlabelled > 0 && (
          <div className="flex items-center justify-between rounded-md border border-amber-500/40 bg-amber-500/10 p-3 text-sm text-amber-500">
            {unlabelled} photo(s) are not labelled yet. Label every photo before building the training set.
            <Button size="sm" variant="outline" onClick={onGoLabel}>
              Go to Label
            </Button>
          </div>
        )}

        <div className="grid gap-5 lg:grid-cols-[1fr_380px]">
          <Card>
            <CardHeader>
              <CardTitle className="text-base">Augmentations to use</CardTitle>
              <CardDescription>Untick anything that doesn't make sense for your product (e.g. flips if orientation matters).</CardDescription>
            </CardHeader>
            <CardContent className="space-y-1">
              {options.map((o) => (
                <label key={o.key} className="flex cursor-pointer items-start gap-3 rounded-md p-2 hover:bg-muted/50">
                  <input
                    type="checkbox"
                    className="mt-0.5 h-4 w-4 accent-[hsl(var(--primary))]"
                    checked={!!enabled[o.key]}
                    disabled={running}
                    onChange={(e) => setEnabled((en) => ({ ...en, [o.key]: e.target.checked }))}
                  />
                  <span>
                    <span className="block text-sm font-medium">{o.label}</span>
                    <span className="block text-xs text-muted-foreground">{o.description}</span>
                  </span>
                </label>
              ))}
              {noneOn && <p className="px-2 pt-1 text-xs text-amber-500">No effects selected: extra images would be exact copies. Select at least one, or set the target to {nTrain}.</p>}
              <div className="flex justify-end pt-2">
                <Button variant="outline" onClick={() => void preview()} disabled={previewing || labelled === 0}>
                  {previewing ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : <Eye className="mr-2 h-4 w-4" />} Preview samples
                </Button>
              </div>
              {samples && (
                <div className="grid grid-cols-3 gap-2 pt-2">
                  {samples.map((s, i) => (
                    <img key={i} src={s} alt="Augmented sample" className="w-full rounded border" />
                  ))}
                </div>
              )}
            </CardContent>
          </Card>

          <div className="space-y-5">
            <Card>
              <CardHeader>
                <CardTitle className="text-base">Training set size</CardTitle>
              </CardHeader>
              <CardContent className="space-y-5">
                <div className="space-y-2">
                  <div className="flex justify-between">
                    <Label>Validation share</Label>
                    <span className="tabular text-sm text-muted-foreground">{valPercent}%</span>
                  </div>
                  <Slider min={10} max={30} step={5} value={[valPercent]} onValueChange={([v]) => setValPercent(v)} disabled={running} aria-label="Validation share" />
                  <p className="text-xs text-muted-foreground">
                    {nVal} original photos are kept aside, untouched, to measure accuracy honestly. Every class gets its share.
                  </p>
                </div>
                <div className="space-y-2">
                  <Label htmlFor="target">Training images (total)</Label>
                  <Input id="target" type="number" min={1} max={50000} value={target} disabled={running} onChange={(e) => setTarget(Math.max(1, Math.min(50000, Number(e.target.value) || 1)))} />
                  <p className="text-xs text-muted-foreground">
                    = {nTrain} original + <span className="font-medium text-foreground">{extra}</span> augmented
                    {target < nTrain ? ` (target is below the originals, so no augmentation)` : ""}
                  </p>
                </div>
                {counts && (
                  <div className="rounded-md border p-3 text-xs">
                    <div className="grid grid-cols-[1fr_auto_auto_auto] gap-x-3 gap-y-1">
                      <span className="font-medium">Class</span>
                      <span className="text-right font-medium">Boxes</span>
                      <span className="text-right font-medium" title="Original photos containing this class used for training">Train</span>
                      <span className="text-right font-medium" title="Original photos containing this class kept aside for validation">Val</span>
                      {counts.classes.map((c, i) => {
                        const tr = split?.trainPhotos[i];
                        const va = split?.valPhotos[i];
                        const fewBoxes = counts.boxes[i] < 10;
                        const fewVal = valPercent > 0 && va !== undefined && va < 2;
                        return (
                          <div key={c} className="contents">
                            <span className="truncate" title={c}>
                              {c}
                            </span>
                            <span className={fewBoxes ? "text-right text-amber-500" : "text-right text-muted-foreground"}>{counts.boxes[i]}</span>
                            <span className="text-right tabular text-muted-foreground">{tr ?? "–"}</span>
                            <span className={fewVal ? "text-right tabular text-amber-500" : "text-right tabular text-muted-foreground"}>{va ?? "–"}</span>
                          </div>
                        );
                      })}
                    </div>
                    {(() => {
                      const weak = counts.classes.filter((_, i) => counts.boxes[i] < 10 || (valPercent > 0 && split !== null && split.valPhotos[i] < 2));
                      return weak.length > 0 ? (
                        <p className="mt-2 text-amber-500">
                          Few examples of {weak.join(", ")}. Aim for 15–20+ photos of each class so it can be trained and checked properly.
                        </p>
                      ) : null;
                    })()}
                  </div>
                )}
                {running ? (
                  <div className="space-y-2">
                    <Progress value={(job?.progress ?? 0) * 100} />
                    <div className="flex items-center justify-between text-xs text-muted-foreground">
                      <span>
                        {job?.message} ({job?.done}/{job?.total})
                      </span>
                      <Button size="sm" variant="ghost" onClick={() => job && client?.cancelBuild(job.id)}>
                        <X className="mr-1 h-3 w-3" /> Cancel
                      </Button>
                    </div>
                  </div>
                ) : (
                  <Button className="w-full" onClick={() => void build()} disabled={unlabelled > 0 || labelled < 5}>
                    <Wand2 className="mr-2 h-4 w-4" /> Build training set
                  </Button>
                )}
                {labelled < 5 && <p className="text-xs text-amber-500">Label at least 5 photos first (50+ recommended).</p>}
                {job?.status === "failed" && <p className="text-xs text-destructive">{job.error}</p>}
              </CardContent>
            </Card>

            {builds.length > 0 && (
              <Card>
                <CardHeader>
                  <CardTitle className="text-base">Built training sets</CardTitle>
                </CardHeader>
                <CardContent className="space-y-2 text-xs">
                  {builds.slice(0, 5).map((b) => (
                    <div key={b.id} className="rounded-md border p-2">
                      <p className="font-medium">
                        {b.trainImages} train + {b.valImages} validation
                      </p>
                      <p className="text-muted-foreground">
                        {formatDateTime(b.createdAt)} · {Object.entries(b.augmentations).filter(([, v]) => v).length} effects
                      </p>
                    </div>
                  ))}
                  <Button className="mt-2 w-full" onClick={onNext}>
                    Next: Train <ArrowRight className="ml-2 h-4 w-4" />
                  </Button>
                </CardContent>
              </Card>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
