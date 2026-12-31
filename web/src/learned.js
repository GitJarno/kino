import kernel from "./knl3-kernel.js";
import { reader } from "./knl3-core.js";

const binary = () => Uint8Array.fromHex ? Uint8Array.fromHex(kernel) :
  Uint8Array.from(kernel.match(/../g), byte => parseInt(byte, 16));
let module, compiling;

export function decodeLossless(bytes, expected) {
  module ??= new WebAssembly.Module(binary());
  const sink = reader(module, expected);
  sink.write(bytes);
  return sink.finish();
}

export async function decodeLosslessStream(stream, expected) {
  const input = stream.getReader();
  try {
    // Share compilation across concurrent streams, but never decoder state.
    module ??= await (compiling ??= WebAssembly.compile(binary()).catch(error => {
      compiling = undefined;
      throw error;
    }));
    const sink = reader(module, expected);
    for (;;) {
      const { done, value } = await input.read();
      if (done) return sink.finish();
      sink.write(value);
    }
  } catch (error) {
    await input.cancel(error).catch(() => {});
    throw error;
  } finally {
    input.releaseLock();
  }
}
