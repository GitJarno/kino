import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
const read = (name) => readFileSync(new URL(name, import.meta.url));
const digest = (data) => createHash("sha256").update(data).digest("hex");
import kernel from "../../src/knl3-kernel.js";
import opaque from "../../src/knl4-kernel.js";
const binary = Buffer.from(kernel, "hex"), parallel = Buffer.from(opaque, "hex");
assert.equal(parallel.toString("hex"), opaque);
assert.equal(binary.toString("hex"), kernel);
for (const [name, data] of [
  ["decode", binary],
  ["opaque", parallel],
  ["encode", read("encode.wasm")],
]) {
  const module = new WebAssembly.Module(data);
  assert.deepEqual(WebAssembly.Module.imports(module), []);
  const wasm = new WebAssembly.Instance(module).exports;
  const size = wasm.memory.buffer.byteLength;
  const input = wasm.buf(),
    output = wasm.out();
  // The decoder reserves a two-byte lookahead word after the largest group.
  const packed = 131080 + (name !== "encode" ? 2 : 0),
    decoded = name !== "encode" ? 32768 : 65536;
  assert(input >= 0 && input + packed <= size && output >= 0 && output + decoded <= size);
  assert(input + packed <= output || output + decoded <= input);
  assert.equal(typeof wasm.init, "function");
  assert.equal(typeof wasm.group, "function");
  console.log(name, data.length, size, digest(data));
}
