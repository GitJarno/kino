// Independent framing reader for the experiment. No import of the
// splitter, WebAssembly or encoder. Read each stripe in a separate pass.
import assert from "node:assert/strict";
import { oracle } from "../../../web/scripts/knl3/oracle.mjs";

export function scalar(bytes) {
  assert(bytes instanceof Uint8Array && bytes.length >= 5072);
  const b = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const width = b.readUInt16LE(4), height = b.readUInt16LE(6);
  assert(width > 0 && height >= 4 && width <= 8192 && height <= 8192 && width * height <= 2097152);
  assert.equal(b.readUInt32BE(0), 0x4b4e4c34);
  assert.equal(b.readUInt16LE(8), 0x0401);
  assert.equal(b.readUInt16LE(10), 5072);
  assert.equal(b.readUInt32LE(12), b.length);
  let a = 1, s = 0;
  for (let i = 0; i < 5072; i++) if (i < 16 || i >= 20) {
    a = (a + b[i]) % 65521;
    s = (s + a) % 65521;
  }
  assert.equal(65536 * s + a, b.readUInt32LE(16));
  const parts = [20, 40, 60, 80].map(p => {
    const n = b.readUInt16LE(p + 6), len = b.readUInt32LE(p + 12);
    assert(n > 0 && n <= height && b.readUInt16LE(p + 4) === width && b[p + 8] === 1);
    const groups = Math.ceil(n / Math.floor(8192 / width));
    assert(len > 4992 && len <= 32768 + groups * 8 + n * width * 12);
    return { start: b.subarray(p, p + 20), n, length: len - 4992 };
  });
  assert.equal(parts.reduce((v, r) => v + r.n, 0), height);
  assert.equal(parts.reduce((v, r) => v + r.length, 5072), b.length);
  const turns = Math.max(...parts.map(p => Math.ceil(p.length / 8192)));
  const decoded = parts.map(wanted => {
    const data = [wanted.start, b.subarray(100, 5072)];
    let cursor = 5072;
    for (let turn = 1; turn <= turns; turn++) for (const part of parts) {
      const stop = Math.trunc(turn * part.length / turns);
      const amount = stop - Math.trunc((turn - 1) * part.length / turns);
      if (part === wanted) data.push(b.subarray(cursor, cursor + amount));
      cursor += amount;
    }
    assert.equal(cursor, b.length);
    const band = oracle(Buffer.concat(data));
    assert.deepEqual([band.width, band.height], [width, wanted.n]);
    return Buffer.from(band.rgba);
  });
  return { width, height, rgba: Buffer.concat(decoded) };
}
