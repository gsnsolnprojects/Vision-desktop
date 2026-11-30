import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { toast } from "sonner";
import { ArrowRight, Ban, ChevronLeft, ChevronRight, Copy, Pencil, Plus, Trash2, Undo2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Progress } from "@/components/ui/progress";
import type { DatasetImage, DatasetSummary, LabelBox } from "@/lib/engine";
import { useStation } from "@/lib/station";
import { DownloadDatasetButton } from "./DownloadDatasetButton";
import { cn, errorMessage } from "@/lib/utils";

const COLORS = ["#22c55e", "#ef4444", "#3b82f6", "#f59e0b", "#a855f7", "#14b8a6", "#ec4899", "#84cc16", "#f97316", "#06b6d4"];
export const classColor = (i: number) => COLORS[i % COLORS.length];
const MIN_SIZE = 0.004;
const SAVE_DEBOUNCE_MS = 300;

type Drag =
  // `pick` = the box under the pointer when the drag started; a plain click (no drag) selects it.
  | { mode: "draw"; x0: number; y0: number; pick: number | null }
  | { mode: "move"; index: number; x0: number; y0: number; orig: LabelBox }
  | { mode: "resize"; index: number; corner: "nw" | "ne" | "sw" | "se"; orig: LabelBox };

const clamp = (v: number) => Math.min(1, Math.max(0, v));
const toXYXY = (b: LabelBox) => [b.cx - b.w / 2, b.cy - b.h / 2, b.cx + b.w / 2, b.cy + b.h / 2];
const fromXYXY = (cls: number, x1: number, y1: number, x2: number, y2: number): LabelBox => {
  const a = clamp(Math.min(x1, x2)), b = clamp(Math.min(y1, y2)), c = clamp(Math.max(x1, x2)), d = clamp(Math.max(y1, y2));
  return { cls, cx: (a + c) / 2, cy: (b + d) / 2, w: c - a, h: d - b };
};

/** Step ② — draw boxes on every photo. Saves automatically; keyboard-first for speed. */
export function LabelStep({ dataset, onChanged, onNext }: { dataset: DatasetSummary; onChanged(): void; onNext(): void }) {
  const { client } = useStation();
  const [classes, setClasses] = useState(dataset.classes);
  const [images, setImages] = useState<DatasetImage[]>([]);
  const [idx, setIdx] = useState(0);
  const [filter, setFilter] = useState<"all" | "unlabelled">("all");
  const [boxes, setBoxes] = useState<LabelBox[]>([]);
  const [labelled, setLabelled] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);
  const [cls, setCls] = useState(0);
  const [newClass, setNewClass] = useState("");
  const [imgSize, setImgSize] = useState<{ w: number; h: number } | null>(null);
  const [view, setView] = useState({ left: 0, top: 0, width: 0, height: 0 });
  const [drawPreview, setDrawPreview] = useState<LabelBox | null>(null);

  const stageRef = useRef<HTMLDivElement>(null);
  const layerRef = useRef<HTMLDivElement>(null);
  const crossX = useRef<HTMLDivElement>(null);
  const crossY = useRef<HTMLDivElement>(null);
  const drag = useRef<Drag | null>(null);
  const undo = useRef<LabelBox[][]>([]);
  const saveTimer = useRef<number | undefined>(undefined);
  const pending = useRef<{ imgId: string; boxes: LabelBox[] | null } | null>(null);
  const loadSeq = useRef(0);

  const image = images[idx] ?? null;
  const labelledCount = images.filter((i) => i.labelled).length;

  useEffect(() => {
    if (!client) return;
    void client.datasetImages(dataset.id).then((imgs) => {
      setImages(imgs);
      const first = imgs.findIndex((i) => !i.labelled);
      setIdx(first >= 0 ? first : 0);
    });
  }, [client, dataset.id]);

  // ---------- saving ----------

  const flush = useCallback(async () => {
    window.clearTimeout(saveTimer.current);
    const p = pending.current;
    pending.current = null;
    if (!p || !client) return;
    try {
      const r = await client.putLabels(dataset.id, p.imgId, p.boxes);
      setImages((list) => list.map((i) => (i.id === p.imgId ? { ...i, labelled: r.labelled, boxCount: r.boxes.length } : i)));
    } catch (err) {
      toast.error(`Could not save labels: ${errorMessage(err)}`);
    }
  }, [client, dataset.id]);

  const commit = useCallback(
    (next: LabelBox[] | null, opts: { record?: boolean } = {}) => {
      if (!image) return;
      if (opts.record !== false) undo.current.push(boxes);
      if (undo.current.length > 100) undo.current.shift();
      setBoxes(next ?? []);
      setLabelled(next !== null);
      setImages((list) => list.map((i) => (i.id === image.id ? { ...i, labelled: next !== null, boxCount: next?.length ?? 0 } : i)));
      pending.current = { imgId: image.id, boxes: next };
      window.clearTimeout(saveTimer.current);
      saveTimer.current = window.setTimeout(() => void flush(), SAVE_DEBOUNCE_MS);
    },
    [image, boxes, flush],
  );

  useEffect(() => () => {
    void flush();
    onChanged();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // ---------- loading an image ----------

  useEffect(() => {
    if (!client || !image) return;
    const seq = ++loadSeq.current;
    undo.current = [];
    setSelected(null);
    setImgSize(null);
    void client.getLabels(dataset.id, image.id).then((r) => {
      if (seq !== loadSeq.current) return;
      setBoxes(r.boxes);
      setLabelled(r.labelled);
    });
    // Warm the cache for the next photo so stepping through is instant.
    const next = images[idx + 1];
    if (next) new Image().src = client.datasetImageUrl(dataset.id, next.id);
  }, [client, image?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const goTo = useCallback(
    async (i: number) => {
      if (i < 0 || i >= images.length || i === idx) return;
      await flush();
      setIdx(i);
    },
    [images.length, idx, flush],
  );

  const visible = useMemo(() => images.map((img, i) => ({ img, i })).filter(({ img }) => filter === "all" || !img.labelled), [images, filter]);

  const nextUnlabelled = useCallback(() => {
    const after = images.findIndex((im, i) => i > idx && !im.labelled);
    const any = after >= 0 ? after : images.findIndex((im) => !im.labelled);
    if (any >= 0) void goTo(any);
    else toast.success("Every photo is labelled");
  }, [images, idx, goTo]);

  // ---------- layout: fit the photo in the stage ----------

  useLayoutEffect(() => {
    const el = stageRef.current;
    if (!el || !imgSize) return;
    const fit = () => {
      const cw = el.clientWidth, ch = el.clientHeight;
      const s = Math.min(cw / imgSize.w, ch / imgSize.h);
      const width = imgSize.w * s, height = imgSize.h * s;
      setView({ left: (cw - width) / 2, top: (ch - height) / 2, width, height });
    };
    fit();
    const ro = new ResizeObserver(fit);
    ro.observe(el);
    return () => ro.disconnect();
  }, [imgSize]);

  // ---------- pointer interaction (normalised coordinates) ----------

  const norm = (e: { clientX: number; clientY: number }) => {
    const r = layerRef.current!.getBoundingClientRect();
    return { x: clamp((e.clientX - r.left) / r.width), y: clamp((e.clientY - r.top) / r.height) };
  };

  const onLayerDown = (e: ReactPointerEvent) => {
    if (e.button !== 0 || classes.length === 0) return;
    const { x, y } = norm(e);
    drag.current = { mode: "draw", x0: x, y0: y, pick: null };
    setSelected(null);
    layerRef.current!.setPointerCapture(e.pointerId);
  };

  /** Only the selected box moves when dragged. On any other box a drag draws a new box (so defects can be
   * drawn inside a product box), and a plain click selects it. */
  const onBoxDown = (e: ReactPointerEvent, index: number) => {
    if (e.button !== 0) return;
    e.stopPropagation();
    const { x, y } = norm(e);
    if (index === selected) {
      drag.current = { mode: "move", index, x0: x, y0: y, orig: boxes[index] };
    } else {
      drag.current = { mode: "draw", x0: x, y0: y, pick: index };
      setSelected(null);
    }
    layerRef.current!.setPointerCapture(e.pointerId);
  };

  const onHandleDown = (e: ReactPointerEvent, index: number, corner: "nw" | "ne" | "sw" | "se") => {
    e.stopPropagation();
    setSelected(index);
    drag.current = { mode: "resize", index, corner, orig: boxes[index] };
    layerRef.current!.setPointerCapture(e.pointerId);
  };

  const onMove = (e: ReactPointerEvent) => {
    const { x, y } = norm(e);
    if (crossX.current && crossY.current) {
      crossX.current.style.left = `${x * 100}%`;
      crossY.current.style.top = `${y * 100}%`;
    }
    const d = drag.current;
    if (!d) return;
    if (d.mode === "draw") {
      setDrawPreview(fromXYXY(cls, d.x0, d.y0, x, y));
    } else if (d.mode === "move") {
      const o = d.orig;
      const cx = Math.min(1 - o.w / 2, Math.max(o.w / 2, o.cx + x - d.x0));
      const cy = Math.min(1 - o.h / 2, Math.max(o.h / 2, o.cy + y - d.y0));
      setBoxes((bs) => bs.map((b, i) => (i === d.index ? { ...b, cx, cy } : b)));
    } else {
      const [x1, y1, x2, y2] = toXYXY(d.orig);
      const nb = fromXYXY(
        d.orig.cls,
        d.corner.includes("w") ? x : x1,
        d.corner.includes("n") ? y : y1,
        d.corner.includes("e") ? x : x2,
        d.corner.includes("s") ? y : y2,
      );
      setBoxes((bs) => bs.map((b, i) => (i === d.index ? nb : b)));
    }
  };

  const onUp = () => {
    const d = drag.current;
    drag.current = null;
    if (!d) return;
    if (d.mode === "draw") {
      const nb = drawPreview;
      setDrawPreview(null);
      if (nb && nb.w > MIN_SIZE && nb.h > MIN_SIZE) {
        // Not auto-selected, so the next box can be drawn right inside this one.
        commit([...boxes, nb]);
      } else if (d.pick !== null) {
        setSelected(d.pick); // a click on a box selects it for moving / resizing
      }
    } else {
      // move/resize already updated `boxes` live; record the original for undo and save (skip plain clicks).
      const now = boxes[d.index];
      if (now && now.cx === d.orig.cx && now.cy === d.orig.cy && now.w === d.orig.w && now.h === d.orig.h) return;
      const before = boxes.map((b, i) => (i === d.index ? d.orig : b));
      undo.current.push(before);
      commit(boxes, { record: false });
    }
  };

  // ---------- actions ----------

  const deleteSelected = useCallback(() => {
    if (selected === null) return;
    commit(boxes.filter((_, i) => i !== selected));
    setSelected(null);
  }, [selected, boxes, commit]);

  /** Picks the class for the NEXT box drawn. Never changes boxes already on the photo. */
  const pickDrawClass = useCallback(
    (c: number) => {
      if (c < classes.length) setCls(c);
    },
    [classes.length],
  );

  /** Explicitly change one existing box's class (box list dropdown, or Shift+1-9 on the selected box). */
  const changeBoxClass = useCallback(
    (index: number, c: number) => {
      if (c >= classes.length || !boxes[index] || boxes[index].cls === c) return;
      commit(boxes.map((b, i) => (i === index ? { ...b, cls: c } : b)));
    },
    [classes.length, boxes, commit],
  );

  const copyPrevious = useCallback(async () => {
    if (!client) return;
    for (let i = idx - 1; i >= 0; i--) {
      if (!images[i].labelled) continue;
      const r = await client.getLabels(dataset.id, images[i].id);
      commit(r.boxes);
      toast(`Copied ${r.boxes.length} box(es) from the previous labelled photo`);
      return;
    }
    toast.error("No earlier labelled photo to copy from");
  }, [client, idx, images, dataset.id, commit]);

  const doUndo = useCallback(() => {
    const prev = undo.current.pop();
    if (prev) commit(prev, { record: false });
  }, [commit]);

  const deleteImage = async () => {
    if (!client || !image || !window.confirm("Delete this photo from the dataset?")) return;
    pending.current = null;
    await client.deleteImage(dataset.id, image.id);
    setImages((list) => list.filter((i) => i.id !== image.id));
    setIdx((i) => Math.max(0, Math.min(i, images.length - 2)));
  };

  // ---------- keyboard ----------

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (["INPUT", "TEXTAREA"].includes(t.tagName) || t.isContentEditable) return;
      const k = e.key.toLowerCase();
      if ((e.ctrlKey || e.metaKey) && k === "z") return e.preventDefault(), doUndo();
      const digit = /^Digit([1-9])$/.exec(e.code)?.[1];
      if (digit) {
        const c = Number(digit) - 1;
        if (e.shiftKey) return selected !== null ? changeBoxClass(selected, c) : undefined;
        return pickDrawClass(c);
      }
      if (k === "delete" || k === "backspace") return e.preventDefault(), deleteSelected();
      if (k === "arrowright" || k === "d") return e.preventDefault(), void goTo(idx + 1);
      if (k === "arrowleft" || k === "a") return e.preventDefault(), void goTo(idx - 1);
      if (k === "n") return commit([]);
      if (k === "c") return void copyPrevious();
      if (k === "u") return nextUnlabelled();
      if (k === "escape") {
        drag.current = null;
        setDrawPreview(null);
        setSelected(null);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [doUndo, pickDrawClass, changeBoxClass, selected, deleteSelected, goTo, idx, commit, copyPrevious, nextUnlabelled]);

  // ---------- classes ----------

  const addClass = async () => {
    if (!client || !newClass.trim()) return;
    try {
      const d = await client.addClass(dataset.id, newClass.trim());
      setClasses(d.classes);
      setCls(d.classes.length - 1);
      setNewClass("");
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const renameClass = async (i: number) => {
    const name = window.prompt("Class name", classes[i]);
    if (!client || !name || name === classes[i]) return;
    try {
      setClasses((await client.renameClass(dataset.id, i, name)).classes);
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const deleteClass = async (i: number) => {
    if (!client || !window.confirm(`Delete class "${classes[i]}"? All its boxes in every photo are removed. This can't be undone.`)) return;
    try {
      await flush();
      const d = await client.deleteClass(dataset.id, i);
      setClasses(d.classes);
      setCls((c) => Math.min(c, Math.max(0, d.classes.length - 1)));
      if (image) {
        const r = await client.getLabels(dataset.id, image.id);
        setBoxes(r.boxes);
      }
      setImages(await client.datasetImages(dataset.id));
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const shown = drawPreview ? [...boxes, drawPreview] : boxes;
  const allDone = images.length > 0 && labelledCount === images.length;

  return (
    <div className="flex h-full min-h-0">
      {/* Photos */}
      <aside className="flex w-56 shrink-0 flex-col border-r">
        <div className="space-y-2 border-b p-3">
          <div className="flex justify-between text-xs">
            <span>
              {labelledCount}/{images.length} labelled
            </span>
            <span className="tabular text-muted-foreground">{images.length ? Math.round((labelledCount / images.length) * 100) : 0}%</span>
          </div>
          <Progress value={images.length ? (labelledCount / images.length) * 100 : 0} className="h-1.5" />
          <div className="flex gap-1">
            {(["all", "unlabelled"] as const).map((f) => (
              <button key={f} onClick={() => setFilter(f)} className={cn("flex-1 rounded px-2 py-1 text-xs", filter === f ? "bg-primary/15 text-primary" : "text-muted-foreground hover:bg-muted")}>
                {f === "all" ? "All" : `Unlabelled (${images.length - labelledCount})`}
              </button>
            ))}
          </div>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto p-2">
          <div className="grid grid-cols-2 gap-1.5">
            {visible.map(({ img, i }) => (
              <button
                key={img.id}
                onClick={() => void goTo(i)}
                className={cn("relative overflow-hidden rounded border-2 [content-visibility:auto]", i === idx ? "border-primary" : "border-transparent")}
              >
                {client && <img src={client.datasetImageUrl(dataset.id, img.id, true)} alt="" loading="lazy" className="aspect-[4/3] w-full object-cover" />}
                <span className={cn("absolute bottom-0.5 right-0.5 rounded px-1 text-[10px] font-medium", img.labelled ? "bg-emerald-600 text-white" : "bg-black/70 text-slate-300")}>
                  {img.labelled ? (img.boxCount || "∅") : i + 1}
                </span>
              </button>
            ))}
          </div>
        </div>
      </aside>

      {/* Stage */}
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex items-center justify-between gap-2 border-b px-3 py-2 text-sm">
          <div className="flex items-center gap-1">
            <Button size="icon" variant="ghost" onClick={() => void goTo(idx - 1)} disabled={idx === 0} title="Previous (←)">
              <ChevronLeft className="h-4 w-4" />
            </Button>
            <span className="tabular w-20 text-center text-xs text-muted-foreground">
              {images.length ? idx + 1 : 0} / {images.length}
            </span>
            <Button size="icon" variant="ghost" onClick={() => void goTo(idx + 1)} disabled={idx >= images.length - 1} title="Next (→)">
              <ChevronRight className="h-4 w-4" />
            </Button>
            <span className={cn("ml-2 text-xs", labelled ? "text-emerald-500" : "text-amber-500")}>
              {labelled ? (boxes.length ? `${boxes.length} box(es)` : "No objects") : "Not labelled"}
            </span>
          </div>
          <div className="flex items-center gap-1">
            <Button size="sm" variant="ghost" onClick={doUndo} title="Undo (Ctrl+Z)">
              <Undo2 className="mr-1 h-3.5 w-3.5" /> Undo
            </Button>
            <Button size="sm" variant="ghost" onClick={() => void copyPrevious()} title="Copy boxes from the previous labelled photo (C)">
              <Copy className="mr-1 h-3.5 w-3.5" /> Copy previous
            </Button>
            <Button size="sm" variant="ghost" onClick={() => commit([])} title="This photo has nothing to label (N)">
              <Ban className="mr-1 h-3.5 w-3.5" /> No objects
            </Button>
            <Button size="sm" variant="ghost" onClick={() => void deleteImage()} title="Delete photo">
              <Trash2 className="h-3.5 w-3.5" />
            </Button>
          </div>
        </div>

        <div ref={stageRef} className="relative min-h-0 flex-1 overflow-hidden bg-black select-none">
          {image && client && (
            <div
              ref={layerRef}
              className="absolute cursor-crosshair"
              style={{ left: view.left, top: view.top, width: view.width, height: view.height }}
              onPointerDown={onLayerDown}
              onPointerMove={onMove}
              onPointerUp={onUp}
              onPointerCancel={onUp}
            >
              <img
                src={client.datasetImageUrl(dataset.id, image.id)}
                alt=""
                draggable={false}
                className="pointer-events-none h-full w-full"
                onLoad={(e) => setImgSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
              />
              <div ref={crossX} className="pointer-events-none absolute top-0 h-full w-px bg-black/80 shadow-[0_0_0_1px_rgba(255,255,255,0.85)]" />
              <div ref={crossY} className="pointer-events-none absolute left-0 h-px w-full bg-black/80 shadow-[0_0_0_1px_rgba(255,255,255,0.85)]" />
              {shown.map((b, i) => {
                const color = classColor(b.cls);
                const isSel = i === selected;
                const isPreview = drawPreview !== null && i === shown.length - 1;
                return (
                  <div
                    key={i}
                    onPointerDown={isPreview ? undefined : (e) => onBoxDown(e, i)}
                    className={cn("absolute", isSel ? "cursor-move" : "cursor-crosshair")}
                    style={{
                      left: `${(b.cx - b.w / 2) * 100}%`,
                      top: `${(b.cy - b.h / 2) * 100}%`,
                      width: `${b.w * 100}%`,
                      height: `${b.h * 100}%`,
                      border: `2px ${isPreview ? "dashed" : "solid"} ${color}`,
                      background: isSel ? `${color}26` : "transparent",
                    }}
                  >
                    <span className="pointer-events-none absolute -top-5 left-[-2px] whitespace-nowrap rounded-t px-1 text-[11px] font-medium text-white" style={{ background: color }}>
                      {classes[b.cls] ?? b.cls}
                    </span>
                    {isSel &&
                      (["nw", "ne", "sw", "se"] as const).map((c) => (
                        <span
                          key={c}
                          onPointerDown={(e) => onHandleDown(e, i, c)}
                          className="absolute h-3 w-3 border-2 border-white"
                          style={{
                            background: color,
                            left: c.includes("w") ? -7 : undefined,
                            right: c.includes("e") ? -7 : undefined,
                            top: c.includes("n") ? -7 : undefined,
                            bottom: c.includes("s") ? -7 : undefined,
                            cursor: c === "nw" || c === "se" ? "nwse-resize" : "nesw-resize",
                          }}
                        />
                      ))}
                  </div>
                );
              })}
            </div>
          )}
          {images.length === 0 && <div className="absolute inset-0 flex items-center justify-center text-slate-400">No photos yet — capture or import some first.</div>}
          {classes.length === 0 && images.length > 0 && (
            <div className="absolute inset-x-0 top-3 mx-auto w-fit rounded bg-amber-500/90 px-3 py-1.5 text-xs text-black">Add a class on the right to start drawing boxes.</div>
          )}
        </div>
        <p className="border-t px-3 py-1.5 text-[11px] text-muted-foreground">
          Drag to draw (also inside other boxes) · click a box to select, then drag it or its corners · 1–9 class for new boxes · Shift+1–9 change selected box · Del delete · ←/→ photos · N no objects · C copy previous · U next unlabelled · Ctrl+Z undo
        </p>
      </div>

      {/* Classes */}
      <aside className="flex w-64 shrink-0 flex-col border-l">
        <div className="min-h-0 flex-1 space-y-1 overflow-y-auto p-3">
          <p className="mb-2 text-xs font-medium uppercase tracking-wide text-muted-foreground">Class for new boxes</p>
          {classes.map((c, i) => (
            <div key={`${c}-${i}`} className={cn("group flex items-center gap-2 rounded-md px-2 py-1.5", i === cls ? "bg-muted" : "hover:bg-muted/60")}>
              <button className="flex min-w-0 flex-1 items-center gap-2 text-left" onClick={() => pickDrawClass(i)} title="Class for new boxes">
                <span className="h-3 w-3 shrink-0 rounded-sm" style={{ background: classColor(i) }} />
                <span className="truncate text-sm">{c}</span>
                {i < 9 && <span className="ml-auto text-[10px] text-muted-foreground">{i + 1}</span>}
              </button>
              <button className="hidden text-muted-foreground hover:text-foreground group-hover:block" onClick={() => void renameClass(i)} title="Rename">
                <Pencil className="h-3 w-3" />
              </button>
              <button className="hidden text-muted-foreground hover:text-destructive group-hover:block" onClick={() => void deleteClass(i)} title="Delete class">
                <Trash2 className="h-3 w-3" />
              </button>
            </div>
          ))}
          <div className="flex gap-1 pt-2">
            <Input className="h-8" placeholder="New class" maxLength={60} value={newClass} onChange={(e) => setNewClass(e.target.value)} onKeyDown={(e) => e.key === "Enter" && void addClass()} />
            <Button size="icon" variant="outline" className="h-8 w-8 shrink-0" onClick={() => void addClass()} title="Add class">
              <Plus className="h-4 w-4" />
            </Button>
          </div>

          {boxes.length > 0 && (
            <div className="pt-4">
              <p className="mb-2 text-xs font-medium uppercase tracking-wide text-muted-foreground">Boxes on this photo</p>
              {boxes.map((b, i) => (
                <div
                  key={i}
                  onClick={() => setSelected(i)}
                  className={cn("flex w-full cursor-pointer items-center gap-2 rounded px-2 py-1 text-xs", i === selected ? "bg-muted" : "hover:bg-muted/60")}
                >
                  <span className="h-2.5 w-2.5 shrink-0 rounded-sm" style={{ background: classColor(b.cls) }} />
                  <select
                    value={b.cls}
                    onClick={(e) => e.stopPropagation()}
                    onChange={(e) => changeBoxClass(i, Number(e.target.value))}
                    className="min-w-0 flex-1 rounded border border-input bg-background px-1 py-0.5 text-xs"
                    aria-label={`Class of box ${i + 1}`}
                  >
                    {classes.map((c, ci) => (
                      <option key={ci} value={ci}>
                        {c}
                      </option>
                    ))}
                  </select>
                </div>
              ))}
              <p className="pt-1 text-[10px] text-muted-foreground">Change a box's class here, or select it and press Shift+1–9.</p>
            </div>
          )}
        </div>
        <div className="space-y-2 border-t p-3">
          {!allDone && images.length > 0 && (
            <Button variant="outline" className="w-full" onClick={nextUnlabelled}>
              Next unlabelled (U)
            </Button>
          )}
          <DownloadDatasetButton dataset={dataset} labelledOnly count={labelledCount} beforeExport={flush} />
          <Button className="w-full" onClick={() => void flush().then(onNext)} disabled={!allDone} title={allDone ? undefined : "Label every photo first"}>
            Next: Augment <ArrowRight className="ml-2 h-4 w-4" />
          </Button>
        </div>
      </aside>
    </div>
  );
}
