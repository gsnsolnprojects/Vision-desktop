import { GUIDE_COLORS } from "@/lib/presets";
import { cn } from "@/lib/utils";

/** Swatches for the centre guide colour — pick one that stands out against the part/background. */
export function GuideColorPicker({ value, onChange, disabled }: { value: string; onChange(color: string): void; disabled?: boolean }) {
  return (
    <div className="flex items-center gap-1.5" role="radiogroup" aria-label="Centre guide colour">
      {GUIDE_COLORS.map((c) => (
        <button
          key={c.value}
          type="button"
          role="radio"
          aria-checked={value === c.value}
          aria-label={c.label}
          title={c.label}
          disabled={disabled}
          onClick={() => onChange(c.value)}
          className={cn(
            "h-6 w-6 rounded-full border border-white/30 shadow-[0_0_0_1px_rgba(0,0,0,0.6)] transition disabled:opacity-50",
            value === c.value ? "ring-2 ring-primary ring-offset-2 ring-offset-background" : "hover:scale-110",
          )}
          style={{ backgroundColor: c.value }}
        />
      ))}
    </div>
  );
}
