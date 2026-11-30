// Downloads the starting models shipped inside the installer (build/base_models), so the first
// training on a station works without internet:
//   yolov8s.pt - the model training starts from
//   yolo26n.pt - used by Ultralytics' mixed-precision (AMP) check at the start of every training
// Already-downloaded files are kept.
import { existsSync, mkdirSync, renameSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.4.0";
const FILES = ["yolov8s.pt", "yolo26n.pt"];
const out = join(process.cwd(), "build", "base_models");
mkdirSync(out, { recursive: true });

for (const f of FILES) {
  const dest = join(out, f);
  if (existsSync(dest) && statSync(dest).size > 1_000_000) {
    console.log(`${f} already present`);
    continue;
  }
  const res = await fetch(`${RELEASE}/${f}`);
  if (!res.ok) throw new Error(`Download of ${f} failed: HTTP ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  if (buf.length < 1_000_000) throw new Error(`${f} looks too small (${buf.length} bytes)`);
  writeFileSync(`${dest}.tmp`, buf);
  renameSync(`${dest}.tmp`, dest);
  console.log(`${f} downloaded (${(buf.length / 2 ** 20).toFixed(1)} MB)`);
}
