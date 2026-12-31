// Lossless RGB8 competitor. H.273 (07/2024), equations 24, 58–61.
// https://www.itu.int/rec/T-REC-H.273-202407-I/en
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { promisify } from "node:util";

const run = promisify(execFile);

// The primary and auxiliary AV1 items must use equal bit depth (AVIF §4.1).
// Bit replication retains every alpha level after 10-to-8-bit conversion.
export function reversiblePlanes(rgba, { width, height }, alpha) {
  const size = width * height;
  assert(Number.isSafeInteger(width) && width > 0 && Number.isSafeInteger(height) && height > 0);
  assert.equal(rgba.length, 4 * size);
  const color = Buffer.alloc(6 * size);
  const matte = alpha ? Buffer.alloc(2 * size) : null;
  for (let i = 0; i < size; i++) {
    const j = 4 * i, r = rgba[j], g = rgba[j + 1], b = rgba[j + 2], a = rgba[j + 3];
    const co = r - b, t = b + (co >> 1), cg = g - t, y = t + (cg >> 1);
    color.writeUInt16LE(y, 2 * i);
    color.writeUInt16LE(cg + 512, 2 * (size + i));
    color.writeUInt16LE(co + 512, 2 * (2 * size + i));
    if (matte) matte.writeUInt16LE((a << 2) | (a >> 6), 2 * i);
    else assert.equal(a, 255);
  }
  return { color, matte };
}

// FFmpeg 7.1 does not accept matrix 16 in the libaom filter graph. We feed
// the precomputed planes directly, set matrix 16 in the AV1 sequence header
// with av1_metadata and synchronize the muxer's single nclx color property.
// Only touch the known layout of a fresh local FFmpeg output.
function alignContainer(data) {
  const end = data.indexOf("mdat");
  assert(end > 0 && data.toString("ascii", 4, 12) === "ftypavif");
  const header = data.subarray(0, end);
  const pos = header.indexOf("colrnclx"), config = header.indexOf("av1C");
  assert(pos >= 4 && pos === header.lastIndexOf("colrnclx") && header.readUInt32BE(pos - 4) === 19);
  assert(config >= 4 && header.readUInt32BE(config - 4) === 12);
  assert.deepEqual([header[config + 4], header[config + 5] >> 5, header[config + 6]], [129, 1, 64]);
  assert.deepEqual([header.readUInt16BE(pos + 8), header.readUInt16BE(pos + 10), header[pos + 14]], [1, 13, 128]);
  assert([1, 16].includes(header.readUInt16BE(pos + 12)));
  header.writeUInt16BE(16, pos + 12);
}

export async function ycgcoRe(rgba, row, alpha, path, speed = 0, screen = true, tiled = false) {
  assert(speed === 0 || speed === 1);
  assert.equal(typeof screen, "boolean");
  assert.equal(typeof tiled, "boolean");
  const { color, matte } = reversiblePlanes(rgba, row, alpha);
  const tmp = await mkdtemp(join(dirname(path), ".ycgco-"));
  try {
    const args = ["-nostdin", "-nostats", "-v", "info", "-filter_threads", "1", "-filter_complex_threads", "1"];
    async function input(type, bytes) {
      const file = join(tmp, type);
      await writeFile(file, bytes);
      args.push("-threads", "1", "-f", "rawvideo", "-video_size", row.width + "x" + row.height,
        "-pixel_format", type, "-i", file);
    }
    await input("yuv444p10le", color);
    if (matte) await input("gray10le", matte);
    const file = join(tmp, "image.avif");
    const { stderr } = await run("ffmpeg", [...args, "-map", "0:v:0", ...(matte ? ["-map", "1:v:0"] : []),
      "-filter:v:0", "setparams=range=full:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=1",
      ...(matte ? ["-filter:v:1", "setparams=range=full"] : []),
      "-frames:v", "1", "-c:v", "libaom-av1", "-cpu-used", String(speed), "-threads", "1", "-usage", "allintra",
      "-still-picture", "1", "-crf", "0", "-b:v", "0", "-color_range", "pc", "-colorspace:v:0", "1",
      "-color_primaries:v:0", "bt709", "-color_trc:v:0", "iec61966-2-1",
      ...(tiled ? ["-tiles", "2x2"] : []),
      ...(screen ? ["-aom-params", "tune-content=screen"] : []),
      "-bsf:v:0", "av1_metadata=matrix_coefficients=16", file]);
    const diagnostics = stderr.split("\n").filter(line => line.startsWith("[")).join("\n");
    assert(!/invalid|failed|not supported|ignored|unrecognized/i.test(diagnostics), diagnostics);
    const version = stderr.match(/\[libaom-av1 @ [^\]]+\] ([0-9.]+)/)?.[1];
    assert(version, "missing libaom version");
    const data = await readFile(file);
    alignContainer(data);
    await writeFile(path, data, { flag: "wx" });
    return version;
  } finally { await rm(tmp, { recursive: true, force: true }); }
}

// A muxer can label the container correctly while retaining the wrong AV1 matrix.
export async function checkYCgCo(path, streams) {
  const [image, alpha] = streams;
  assert.deepEqual([image.pix_fmt, image.color_space, image.color_primaries, image.color_transfer, image.color_range],
    ["yuv444p10le", "ycgco-re", "bt709", "iec61966-2-1", "pc"]);
  if (alpha) assert.deepEqual([alpha.pix_fmt, alpha.color_range], ["gray10le", "pc"]);
  const { stderr } = await run("ffmpeg", ["-nostdin", "-nostats", "-v", "info", "-threads", "1", "-i", path,
    "-map", "0:v:0", "-c:v", "copy", "-bsf:v", "trace_headers", "-f", "null", "-"]);
  const tags = {};
  for (const [, k, v] of stderr.matchAll(/\[trace_headers @ [^\]]+\]\s+\d+\s+([a-z0-9_]+)\s+[01]+\s+=\s+(\d+)/g)) {
    tags[k] = Number(v);
  }
  assert.deepEqual([tags.color_primaries, tags.transfer_characteristics, tags.matrix_coefficients, tags.color_range,
    tags.high_bitdepth, tags.still_picture, tags.base_q_idx], [1, 13, 16, 1, 1, 1, 0]);
}
