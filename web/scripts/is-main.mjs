import { existsSync, realpathSync } from "node:fs";
import { pathToFileURL } from "node:url";

// Node can resolve symlinks in the module URL but preserve them in argv.
// Early Node 22 releases do not yet supply import.meta.main.
export function isMain(meta) {
  const file = process.argv[1];
  return meta.main ?? (!!file && existsSync(file) && pathToFileURL(realpathSync(file)).href === meta.url);
}
