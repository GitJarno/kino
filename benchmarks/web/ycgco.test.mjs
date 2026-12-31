import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { promisify } from "node:util";
import { checkYCgCo, reversiblePlanes, ycgcoRe } from "./ycgco.mjs";

const run = promisify(execFile);
const sharp = createRequire(import.meta.url)("sharp");

function colors(row, alpha) {
  const size = row.width * row.height, rgba = Buffer.alloc(4 * size);
  for (let i = 0; i < size; i++) {
    rgba[4 * i] = i & 255;
    rgba[4 * i + 1] = (i * 193 + 17) & 255;
    rgba[4 * i + 2] = ((i >> 8) + i * 7) & 255;
    rgba[4 * i + 3] = alpha ? (i * 37) & 255 : 255;
  }
  return rgba;
}

test("reversible integer lifting retains all red/blue pairs and 256 alpha levels", () => {
  const row = { width: 256, height: 256 }, size = row.width * row.height;
  const rgba = colors(row, true);
  const { color, matte } = reversiblePlanes(rgba, row, true);
  for (let i = 0; i < size; i++) {
    const y = color.readUInt16LE(i * 2), cg = color.readUInt16LE(2 * (size + i)) - 512;
    const co = color.readUInt16LE(2 * (2 * size + i)) - 512;
    const t = y - Math.floor(cg / 2), b = t - Math.floor(co / 2);
    assert.equal(b + co, rgba[4 * i]);
    assert.equal(t + cg, rgba[4 * i + 1]);
    assert.equal(b, rgba[4 * i + 2]);
    assert.equal(Math.round(matte.readUInt16LE(2 * i) * 255 / 1023), rgba[4 * i + 3]);
  }
  assert.throws(() => reversiblePlanes(rgba, row, false));
  assert.throws(() => reversiblePlanes(rgba.subarray(4), row, true));
});

for (const alpha of [false, true]) {
  test("YCgCo-Re AVIF keeps raw planes and RGB8 exact, alpha=" + alpha, async () => {
    const row = { width: 37, height: 33 }, rgba = colors(row, alpha);
    const dir = await mkdtemp(join(tmpdir(), "ycgco-test-"));
    try {
      const file = join(dir, "test.avif");
      assert.match(await ycgcoRe(rgba, row, alpha, file), /^\d+\.\d+/);
      const data = await readFile(file), at = data.indexOf("colrnclx");
      assert(at > 0);
      assert.equal(data.toString("hex", at + 8, at + 15), "0001000d001080");
      const { stdout } = await run("ffprobe", ["-v", "error", "-show_entries",
        "stream=codec_name,pix_fmt,width,height,color_range,color_space,color_transfer,color_primaries", "-of", "json", file]);
      const { streams } = JSON.parse(stdout);
      assert.equal(streams.length, alpha ? 2 : 1);
      for (const stream of streams) {
        assert.deepEqual([stream.codec_name, stream.width, stream.height], ["av1", row.width, row.height]);
      }
      await checkYCgCo(file, streams);
      await assert.rejects(checkYCgCo(file, [{ ...streams[0], color_space: "bt709" }]));
      const { color, matte } = reversiblePlanes(rgba, row, alpha);
      for (const [i, stream] of streams.entries()) {
        const { stdout: raw } = await run("ffmpeg", ["-nostdin", "-v", "error", "-threads", "1",
          "-i", file, "-map", "0:v:" + i, "-pix_fmt", stream.pix_fmt, "-threads", "1", "-f", "rawvideo", "-"],
        { encoding: "buffer" });
        assert(raw.equals(i ? matte : color), "raw AV1 plane mismatch");
      }
      const decoded = await sharp(data).ensureAlpha().raw().toBuffer();
      assert(decoded.equals(rgba), "straight RGBA differs after decoding");
    } finally { await rm(dir, { recursive: true, force: true }); }
  });
}
