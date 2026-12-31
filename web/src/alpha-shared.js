// KNA1 envelope checks used by both the writer and the reader.
export const check = valid => { if (!valid) throw Error("Invalid KNA1 image"); };
export const view = bytes => new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
export const maskLimit = n => Math.min(2 * n + 65536, 12 * n + 2422);

// Verify the key frame, display flag, first compressed partition, signature,
// unscaled dimensions and declared bounds before passing it to a native codec.
export function checkFrame(frame, width, height) {
  check(frame.length >= 11 && frame.length <= width * height * 2 + 65536);
  const data = view(frame), tag = data.getUint32(0, true) & 0xffffff;
  check((tag & 25) === 16 && (tag >>> 5) > 0 && (tag >>> 5) <= frame.length - 10 &&
    (data.getUint32(2) & 0xffffff) === 0x9d012a &&
    data.getUint16(6, true) === width && data.getUint16(8, true) === height);
}
