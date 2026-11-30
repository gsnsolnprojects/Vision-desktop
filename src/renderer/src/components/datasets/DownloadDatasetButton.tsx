import { useState } from "react";
import { toast } from "sonner";
import { Download, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { DatasetSummary } from "@/lib/engine";
import { errorMessage } from "@/lib/utils";

/**
 * Saves the dataset as a ZIP in standard YOLO layout (images/, labels/, data.yaml, classes.txt),
 * usable in Vision-M Studio, Roboflow or any Ultralytics training.
 * labelledOnly: only photos that have been labelled (so unlabelled ones aren't read as "no objects").
 */
export function DownloadDatasetButton({
  dataset,
  labelledOnly,
  count,
  beforeExport,
  className,
}: {
  dataset: DatasetSummary;
  labelledOnly: boolean;
  count: number;
  beforeExport?: () => Promise<unknown>;
  className?: string;
}) {
  const [busy, setBusy] = useState(false);
  const download = async () => {
    setBusy(true);
    try {
      await beforeExport?.();
      const r = await window.station.datasets.exportZip(dataset.id, dataset.name, labelledOnly);
      if (r.saved) {
        toast.success(`Dataset saved: ${r.images} photo(s), ${r.labelled} labelled`, { description: r.path });
      } else if (r.error) {
        toast.error(`Download failed: ${r.error}`);
      }
    } catch (err) {
      toast.error(`Download failed: ${errorMessage(err)}`);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Button
      variant="outline"
      className={className ?? "w-full"}
      onClick={() => void download()}
      disabled={busy || count === 0}
      title={count === 0 ? (labelledOnly ? "Label some photos first" : "Capture or import some photos first") : "Save as a ZIP (YOLO format)"}
    >
      {busy ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : <Download className="mr-2 h-4 w-4" />}
      {labelledOnly ? `Download labelled dataset (${count})` : `Download dataset (${count})`}
    </Button>
  );
}
