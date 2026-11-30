import { useCallback, useEffect, useState } from "react";
import { toast } from "sonner";
import { ArrowLeft, Camera, CheckCircle2, Database, FileArchive, FolderOpen, FolderInput, Loader2, Plus, Sparkles, Tag, Trash2, Wand2 } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Progress } from "@/components/ui/progress";
import { CaptureStep } from "@/components/datasets/CaptureStep";
import { LabelStep } from "@/components/datasets/LabelStep";
import { AugmentStep } from "@/components/datasets/AugmentStep";
import { TrainStep } from "@/components/datasets/TrainStep";
import type { DatasetSummary } from "@/lib/engine";
import { useStation } from "@/lib/station";
import { cn, errorMessage, formatDateTime } from "@/lib/utils";
import type { Page } from "@/App";

type Step = "capture" | "label" | "augment" | "train";
const STEPS: { id: Step; label: string; icon: typeof Camera }[] = [
  { id: "capture", label: "Capture", icon: Camera },
  { id: "label", label: "Label", icon: Tag },
  { id: "augment", label: "Augment", icon: Wand2 },
  { id: "train", label: "Train", icon: Sparkles },
];
const OPEN_KEY = "station.datasets.open";

export function DatasetsPage({ onNavigate }: { onNavigate: (p: Page) => void }) {
  const { client } = useStation();
  const [list, setList] = useState<DatasetSummary[]>([]);
  const [loading, setLoading] = useState(false);
  const [openId, setOpenId] = useState<string | null>(() => localStorage.getItem(OPEN_KEY));
  const [creating, setCreating] = useState(false);
  const [loadingDs, setLoadingDs] = useState(false);

  const refresh = useCallback(async () => {
    if (!client) return;
    setLoading(true);
    try {
      const ds = await client.datasets();
      setList(ds);
      if (openId && !ds.some((d) => d.id === openId)) open(null);
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, [client]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const open = (id: string | null) => {
    setOpenId(id);
    if (id) localStorage.setItem(OPEN_KEY, id);
    else localStorage.removeItem(OPEN_KEY);
  };

  const current = list.find((d) => d.id === openId);
  if (current) return <DatasetWorkspace key={current.id} dataset={current} onBack={() => { open(null); void refresh(); }} onChanged={refresh} onNavigate={onNavigate} />;

  return (
    <div className="mx-auto max-w-6xl space-y-6 p-6">
      <div className="flex items-end justify-between">
        <div>
          <h1 className="text-2xl font-semibold">Datasets</h1>
          <p className="text-sm text-muted-foreground">Capture photos with this station's camera, label them, augment and train your own model — all on this PC.</p>
        </div>
        <div className="flex gap-2">
          <Button variant="outline" onClick={() => setLoadingDs(true)} disabled={!client}>
            <FolderInput className="mr-2 h-4 w-4" /> Load dataset
          </Button>
          <Button onClick={() => setCreating(true)} disabled={!client}>
            <Plus className="mr-2 h-4 w-4" /> New dataset
          </Button>
        </div>
      </div>

      {loading && list.length === 0 ? (
        <div className="flex justify-center p-10">
          <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
        </div>
      ) : list.length === 0 ? (
        <Card>
          <CardContent className="flex flex-col items-center gap-3 p-10 text-center">
            <Database className="h-10 w-10 text-muted-foreground" />
            <p className="font-medium">No datasets yet</p>
            <p className="max-w-md text-sm text-muted-foreground">
              Create a dataset, capture 50–200 photos of your products (good and defective), label them and train a model.
            </p>
            <Button onClick={() => setCreating(true)}>
              <Plus className="mr-2 h-4 w-4" /> New dataset
            </Button>
          </CardContent>
        </Card>
      ) : (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {list.map((d) => {
            const pct = d.imageCount ? (d.labelledCount / d.imageCount) * 100 : 0;
            return (
              <button key={d.id} onClick={() => open(d.id)} className="text-left">
                <Card className="h-full transition-colors hover:border-primary">
                  <CardContent className="space-y-3 p-4">
                    <div className="flex items-start justify-between gap-2">
                      <p className="truncate font-semibold">{d.name}</p>
                      {d.imageCount > 0 && d.labelledCount === d.imageCount && <Badge className="bg-emerald-600">Labelled</Badge>}
                    </div>
                    <p className="text-xs text-muted-foreground">
                      {d.imageCount} images · {d.classes.length} classes{d.classes.length ? `: ${d.classes.slice(0, 4).join(", ")}${d.classes.length > 4 ? "…" : ""}` : ""}
                    </p>
                    <div className="space-y-1">
                      <Progress value={pct} className="h-1.5" />
                      <p className="text-xs text-muted-foreground">
                        {d.labelledCount}/{d.imageCount} labelled · updated {formatDateTime(d.updatedAt)}
                      </p>
                    </div>
                  </CardContent>
                </Card>
              </button>
            );
          })}
        </div>
      )}

      <LoadDatasetDialog
        open={loadingDs}
        onClose={() => setLoadingDs(false)}
        onLoaded={(id) => {
          setLoadingDs(false);
          open(id);
          void refresh();
        }}
      />

      <CreateDatasetDialog
        open={creating}
        onClose={() => setCreating(false)}
        onCreated={(d) => {
          setCreating(false);
          setList((l) => [d, ...l]);
          open(d.id);
        }}
      />
    </div>
  );
}

function LoadDatasetDialog({ open, onClose, onLoaded }: { open: boolean; onClose(): void; onLoaded(id: string): void }) {
  const [busy, setBusy] = useState<"folder" | "zip" | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (open) setError(null);
  }, [open]);

  const load = async (kind: "folder" | "zip") => {
    setBusy(kind);
    setError(null);
    try {
      const r = await window.station.datasets.load(kind);
      if (r.loaded && r.dataset) {
        toast.success(`Loaded "${r.dataset.name}": ${r.images} photo(s), ${r.labelled} labelled, ${r.boxes} box(es)`, {
          description: [`Classes: ${(r.classes ?? []).join(", ") || "none"}`, r.skipped?.length ? `Skipped ${r.skipped.length} unreadable file(s)` : ""].filter(Boolean).join(" · "),
        });
        onLoaded(r.dataset.id);
      } else if (r.error) {
        setError(r.error);
      }
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  };

  return (
    <Dialog open={open} onOpenChange={(o) => !o && !busy && onClose()}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>Load dataset</DialogTitle>
          <DialogDescription>
            Load photos and their labels from this PC, in YOLO format: an <b>images</b> folder and a <b>labels</b> folder (.txt per photo), with class
            names in <b>data.yaml</b> or <b>classes.txt</b>. Roboflow exports (train / valid / test) and datasets downloaded from this app work as they are.
          </DialogDescription>
        </DialogHeader>
        <div className="grid grid-cols-2 gap-3">
          <Button variant="outline" className="h-20 flex-col gap-1" onClick={() => void load("folder")} disabled={!!busy}>
            {busy === "folder" ? <Loader2 className="h-5 w-5 animate-spin" /> : <FolderOpen className="h-5 w-5" />}
            Choose folder
          </Button>
          <Button variant="outline" className="h-20 flex-col gap-1" onClick={() => void load("zip")} disabled={!!busy}>
            {busy === "zip" ? <Loader2 className="h-5 w-5 animate-spin" /> : <FileArchive className="h-5 w-5" />}
            Choose ZIP file
          </Button>
        </div>
        {busy && <p className="text-sm text-muted-foreground">Loading photos and labels… large datasets can take a minute.</p>}
        {error && <p className="text-sm text-destructive">{error}</p>}
        <DialogFooter>
          <Button variant="outline" onClick={onClose} disabled={!!busy}>
            Close
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function CreateDatasetDialog({ open, onClose, onCreated }: { open: boolean; onClose(): void; onCreated(d: DatasetSummary): void }) {
  const { client } = useStation();
  const [name, setName] = useState("");
  const [classes, setClasses] = useState("product, defect");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (open) {
      setName("");
      setError(null);
    }
  }, [open]);

  const create = async () => {
    if (!client) return;
    const cls = classes.split(",").map((c) => c.trim()).filter(Boolean);
    if (!name.trim()) return setError("Enter a dataset name.");
    if (new Set(cls.map((c) => c.toLowerCase())).size !== cls.length) return setError("Class names must be different.");
    setBusy(true);
    setError(null);
    try {
      onCreated(await client.createDataset(name.trim(), cls));
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={(o) => !o && !busy && onClose()}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>New dataset</DialogTitle>
          <DialogDescription>Classes can be added or renamed later while labelling.</DialogDescription>
        </DialogHeader>
        <div className="space-y-4">
          <div className="space-y-2">
            <Label htmlFor="ds-name">Name</Label>
            <Input id="ds-name" autoFocus maxLength={60} placeholder="e.g. Terminal blocks – Line 1" value={name} onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === "Enter" && void create()} />
          </div>
          <div className="space-y-2">
            <Label htmlFor="ds-classes">Classes (comma separated)</Label>
            <Input id="ds-classes" value={classes} onChange={(e) => setClasses(e.target.value)} placeholder="product, missing_screw, scratch" />
            <p className="text-xs text-muted-foreground">Include the good part (e.g. "product") and each defect type.</p>
          </div>
          {error && <p className="text-sm text-destructive">{error}</p>}
        </div>
        <DialogFooter>
          <Button variant="outline" onClick={onClose} disabled={busy}>
            Cancel
          </Button>
          <Button onClick={() => void create()} disabled={busy}>
            {busy && <Loader2 className="mr-2 h-4 w-4 animate-spin" />} Create
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function DatasetWorkspace({
  dataset,
  onBack,
  onChanged,
  onNavigate,
}: {
  dataset: DatasetSummary;
  onBack(): void;
  onChanged(): void;
  onNavigate(p: Page): void;
}) {
  const { client } = useStation();
  const [ds, setDs] = useState(dataset);
  const [step, setStep] = useState<Step>(() => (localStorage.getItem(`station.datasets.step.${dataset.id}`) as Step) || "capture");
  const [hasBuild, setHasBuild] = useState(false);
  const [hasModel, setHasModel] = useState(false);

  const reload = useCallback(async () => {
    if (!client) return;
    try {
      const r = await client.dataset(dataset.id);
      setDs(r.dataset);
      const [b, t] = await Promise.all([client.builds(dataset.id), client.trainings(dataset.id)]);
      setHasBuild(b.length > 0);
      setHasModel(t.some((x) => x.status === "done"));
    } catch {
      /* engine restarting */
    }
  }, [client, dataset.id]);

  useEffect(() => {
    void reload();
  }, [reload]);

  const go = (s: Step) => {
    setStep(s);
    localStorage.setItem(`station.datasets.step.${dataset.id}`, s);
    void reload();
  };

  const done: Record<Step, boolean> = {
    capture: ds.imageCount > 0,
    label: ds.imageCount > 0 && ds.labelledCount === ds.imageCount,
    augment: hasBuild,
    train: hasModel,
  };

  const remove = async () => {
    if (!client || !window.confirm(`Delete dataset "${ds.name}" with all ${ds.imageCount} photos and labels? Trained models stay in Models. This can't be undone.`)) return;
    try {
      await client.deleteDataset(ds.id);
      toast.success("Dataset deleted");
      onBack();
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const rename = async () => {
    const name = window.prompt("Dataset name", ds.name);
    if (!client || !name || name === ds.name) return;
    try {
      setDs(await client.renameDataset(ds.id, name));
      onChanged();
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b px-6 py-3">
        <div className="flex min-w-0 items-center gap-3">
          <Button variant="ghost" size="sm" onClick={onBack}>
            <ArrowLeft className="mr-1.5 h-4 w-4" /> Datasets
          </Button>
          <button className="truncate text-lg font-semibold hover:underline" onClick={() => void rename()} title="Rename">
            {ds.name}
          </button>
          <span className="text-xs text-muted-foreground">
            {ds.imageCount} images · {ds.labelledCount} labelled
          </span>
        </div>
        <div className="flex items-center gap-1">
          {STEPS.map((s, i) => (
            <button
              key={s.id}
              onClick={() => go(s.id)}
              className={cn(
                "flex items-center gap-2 rounded-md px-3 py-1.5 text-sm transition-colors",
                step === s.id ? "bg-primary/15 text-primary" : "text-muted-foreground hover:bg-muted hover:text-foreground",
              )}
            >
              {done[s.id] ? (
                <CheckCircle2 className="h-4 w-4 text-emerald-500" />
              ) : (
                <span className="flex h-4 w-4 items-center justify-center rounded-full border text-[10px]">{i + 1}</span>
              )}
              {s.label}
            </button>
          ))}
          <Button variant="ghost" size="icon" onClick={() => void remove()} title="Delete dataset">
            <Trash2 className="h-4 w-4" />
          </Button>
        </div>
      </div>

      <div className="min-h-0 flex-1">
        {step === "capture" && <CaptureStep dataset={ds} onChanged={reload} onNext={() => go("label")} />}
        {step === "label" && <LabelStep dataset={ds} onChanged={reload} onNext={() => go("augment")} />}
        {step === "augment" && <AugmentStep dataset={ds} onBuilt={reload} onNext={() => go("train")} onGoLabel={() => go("label")} />}
        {step === "train" && <TrainStep dataset={ds} onTrained={reload} onNavigate={onNavigate} onGoAugment={() => go("augment")} />}
      </div>
    </div>
  );
}
