import { linkSync, mkdtempSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

// Updating a prior qualification must not truncate it on a failed write.
// The temporary file and destination are always on the same filesystem.
function staged(path, data, publish) {
  const tmp = mkdtempSync(join(dirname(path), ".report-"));
  try {
    const file = join(tmp, "record");
    writeFileSync(file, data, { flag: "wx", flush: true });
    publish(file, path);
  } finally { rmSync(tmp, { recursive: true, force: true }); }
}

export function saveJson(path, report) {
  staged(path, JSON.stringify(report, null, 2) + "\n", renameSync);
}

// Publish only complete, verified records. A hard link gives atomic
// visibility and exclusive creation, including against a concurrent writer.
export function saveNew(path, data, verify) {
  staged(path, data, file => {
    verify?.(file);
    linkSync(file, path);
  });
}
