import kernel from "./knl4-kernel.js";
import { reader } from "./knl3-core.js";

const binary = () => Uint8Array.fromHex ? Uint8Array.fromHex(kernel) :
  Uint8Array.from(kernel.match(/../g), byte => parseInt(byte, 16));
// Shared by the synchronous SDK and dedicated workers. Compilation is
// local to this module. Every band receives a new instance and checksum.
let module;

export function bandReader(expected) {
  module ??= new WebAssembly.Module(binary());
  return reader(module, expected);
}
