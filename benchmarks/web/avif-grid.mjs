// Additional AV1 settings shared by both lossless photo studies.
// Each tuple gives the family, reversible color, speed, screen tuning
// and optional 2 x 2 grid.
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { promisify } from "node:util";

export const extra = [
  ["aom0", false, 0, false],
  ["ycgco0", true, 0, false],
  ["ycgco1", true, 1, false],
  ["ycgco1-screen", true, 1, true],
  ["aom0-tiles", false, 0, true, true],
  ["ycgco0-tiles", true, 0, true, true],
];

// Read the actual AV1 frame header. Encoder options by themselves do
// not prove how many independent tiles made it into the bitstream.
export async function tiles(file) {
  const { stderr } = await promisify(execFile)("ffmpeg", ["-nostdin", "-nostats", "-v", "info",
    "-threads", "1", "-i", file, "-map", "0:v:0", "-c:v", "copy", "-bsf:v", "trace_headers", "-f", "null", "-"]);
  const fields = {};
  for (const [, k, v] of stderr.matchAll(/\[trace_headers @ [^\]]+\]\s+\d+\s+([a-z0-9_]+)\s+[01]+\s+=\s+(\d+)/g)) {
    if (k in fields) assert.equal(fields[k], Number(v), "conflicting header " + k);
    if (["uniform_tile_spacing_flag", "tile_cols_log2", "tile_rows_log2", "base_q_idx"].includes(k))
      fields[k] = Number(v);
  }
  assert.equal(fields.uniform_tile_spacing_flag, 1);
  assert.equal(fields.base_q_idx, 0);
  const grid = [2 ** fields.tile_cols_log2, 2 ** fields.tile_rows_log2];
  assert(grid.every(v => v === 1 || v === 2));
  return grid;
}
