// Sharp's output depth and hasProfile alone cannot distinguish APNG,
// coded HDR, limited range, or non-ICC source color signaling. This is a
// deliberately narrow admission policy for already-normalized assets.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { closeSync, mkdtempSync, openSync, rmSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

function png(data, meta) {
  let end = false;
  for (let i = 8; i < data.length;) {
    assert(!end && i + 12 <= data.length, "invalid PNG structure");
    const type = data.toString("latin1", i + 4, i + 8);
    const size = data.readUInt32BE(i);
    assert(i + size + 12 <= data.length, "truncated PNG");
    if (i === 8) {
      assert(type === "IHDR" && size === 13, "expected PNG header");
      const depth = data[i + 16], color = data[i + 17];
      // Only grayscale samples and palette indices can be packed below
      // eight bits. Palette entries still have full eight-bit precision.
      const packed = [0, 3].includes(color) && [1, 2, 4].includes(depth);
      assert(packed || (depth === 8 && [0, 2, 3, 4, 6].includes(color)), "unsupported PNG depth or color type");
      assert([8, depth].includes(meta.bitsPerSample ?? 8), "inconsistent PNG depth");
    }
    assert(!["acTL", "fcTL", "fdAT", "iCCP", "cICP", "cHRM", "gAMA", "mDCV", "cLLI"].includes(type),
      "unsupported PNG chunk " + type);
    end = type === "IEND";
    i += size + 12;
  }
  assert(end, "incomplete PNG");
}

function webp(data) {
  assert(data.length >= 20 && data.readUInt32LE(4) + 8 === data.length, "invalid WebP length");
  for (let i = 12; i < data.length;) {
    assert(i + 8 <= data.length, "truncated WebP");
    const type = data.toString("latin1", i, i + 4);
    const size = data.readUInt32LE(i + 4);
    assert(!["ANIM", "ANMF", "ICCP"].includes(type), "unsupported WebP chunk " + type);
    if (type === "VP8X") assert(size === 10 && !(data[i + 8] & 0x22), "unsupported WebP flags");
    i += 8 + size + (size & 1);
    assert(i <= data.length, "truncated WebP chunk");
  }
}

// Only ordinary, length-delimited still-image boxes. Check the property
// table independently of the effective stream metadata reported by FFmpeg.
function* boxes(data, start = 0) {
  for (let i = start; i < data.length;) {
    assert(i + 8 <= data.length, "truncated AVIF");
    const size = data.readUInt32BE(i);
    assert(size >= 8 && i + size <= data.length, "unsupported AVIF box length");
    yield [data.toString("latin1", i + 4, i + 8), data.subarray(i + 8, i + size)];
    i += size;
  }
}

// MOV can seek back to the AV1 item after reading the property table.
// On a large still a pipe can lose that item and omit the pixel format.
// Pass only a read-only, seekable stdin. Keep path and network protocols
// disabled and remove our private temporary file even on a failed probe.
function avifStreams(data) {
  const dir = mkdtempSync(join(tmpdir(), "kino-avif-"));
  const file = join(dir, "input");
  try {
    writeFileSync(file, data, { mode: 0o600, flag: "wx" });
    const fd = openSync(file, "r");
    try {
      if (process.platform !== "win32") unlinkSync(file);
      return JSON.parse(execFileSync("ffprobe", [
        "-v", "error", "-protocol_whitelist", "fd", "-f", "mov", "-show_entries",
        "stream=codec_name,pix_fmt,color_range,color_space,color_transfer,color_primaries,width,height",
        "-of", "json", "-i", "fd:",
      ], { stdio: [fd, "pipe", "pipe"], timeout: 30000 })).streams;
    } finally { closeSync(fd); }
  } finally { rmSync(dir, { recursive: true, force: true }); }
}

function avif(data, meta) {
  let configs = 0, depths = 0, tables = 0;
  let unspecified = false, mono = true;
  for (const [type, box] of boxes(data)) {
    assert(type !== "moov", "AVIF sequences are unsupported");
    if (type !== "meta") continue;
    for (const [kind, properties] of boxes(box, 4)) {
      if (kind !== "iprp") continue;
      for (const [id, table] of boxes(properties)) {
        if (id !== "ipco") continue;
        tables++;
        for (const [key, value] of boxes(table)) {
          if (key === "pixi") {
            assert(value.length >= 6 && value.length === 5 + value[4] && value.subarray(5).every(n => n === 8),
              "expected 8-bit AVIF pixi");
            depths++;
            mono &&= value[4] === 1;
          } else if (key === "av1C") {
            assert(value.length >= 4 && !(value[2] & 0x60), "expected 8-bit AV1");
            configs++;
            mono &&= (value[2] & 0x10) !== 0;
          } else if (key === "colr") {
            assert(value.length === 11 && value.toString("latin1", 0, 4) === "nclx" &&
              value.readUInt16BE(4) === 1 && value.readUInt16BE(6) === 13 &&
              [0, 1, 2, 5, 6].includes(value.readUInt16BE(8)) && value[10] === 128,
            "expected full-range sRGB AVIF nclx");
            unspecified ||= value.readUInt16BE(8) === 2;
          } else assert(!["mdcv", "clli", "irot", "imir"].includes(key), "unsupported AVIF property " + key);
        }
      }
    }
  }
  assert(tables === 1 && configs && depths, "expected AVIF image properties");
  // The AV1 identity matrix cannot describe a monochrome stream. Accept
  // MC_UNSPECIFIED only where all properties and the stream agree on gray.
  assert(!unspecified || mono, "unspecified matrix requires monochrome AVIF properties");
  // colr is optional. The AV1 sequence header can supply the color tags.
  const streams = avifStreams(data);
  assert(streams.length === (meta.hasAlpha ? 2 : 1), "expected one AVIF image and optional alpha");
  for (const [i, s] of streams.entries()) {
    assert(!unspecified || s.pix_fmt === "gray", "unspecified matrix requires monochrome AV1");
    assert(s.codec_name === "av1" && s.width === meta.width && s.height === meta.height &&
      s.color_range === "pc", "expected full-range AV1 image");
    if (i) assert(s.pix_fmt === "gray", "expected 8-bit AVIF alpha");
    else assert(["gbrp", "yuv420p", "yuv422p", "yuv444p", "gray"].includes(s.pix_fmt) &&
      s.color_primaries === "bt709" && s.color_transfer === "iec61966-2-1" &&
      (s.pix_fmt === "gray" || ["gbr", "bt709", "bt470bg", "smpte170m"].includes(s.color_space)),
    "expected full-range 8-bit sRGB AV1");
  }
}

export function staticInput(bytes, meta, { allowJpeg = false } = {}) {
  const ext = meta.format === "heif" && meta.compression === "av1" ? "avif" : meta.format;
  assert(meta.depth === "uchar" && (ext === "png" || (meta.bitsPerSample ?? 8) === 8) && (meta.pages ?? 1) === 1 &&
    (meta.orientation ?? 1) === 1 && !meta.hasProfile && ["srgb", "b-w"].includes(meta.space),
  "expected a single oriented 8-bit sRGB or grayscale frame without an ICC profile");
  const data = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (ext === "png") png(data, meta);
  else if (ext === "webp") webp(data);
  else if (ext === "avif") avif(data, meta);
  else assert(allowJpeg && ext === "jpeg", "unsupported image container");
  return ext;
}
