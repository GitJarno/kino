import assert from "node:assert/strict";
import { digest } from "../receipts.mjs";

export const seed = "kino-tcp-1";
export const labels = ["avif", "copy", "tiled", "webp", "jxl", "cached", "again"];
export const arm = label => label === "copy" ? "avif" : label === "again" ? "cached" : label;

export function order(scenes) {
  assert(scenes.length > 0 && scenes.length === new Set(scenes).size);
  const shuffle = (a, salt) => a.map(x => [digest(seed + "/" + salt + "/" + x), x])
    .sort(([x], [y]) => x < y ? -1 : x > y ? 1 : 0).map(v => v[1]);
  return shuffle(scenes, "scenes").flatMap((scene, index) =>
    shuffle(labels, scene).map(label => ({ scene, index, label })));
}
