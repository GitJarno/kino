import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { test } from "node:test";
import { compare, fill } from "../scripts/compare-photo.mjs";
import { decodeParallel } from "../src/parallel.js";

test("the viewer never expands a placeholder twice or accepts an unknown token", () => {
  assert.equal(fill("@@ALT@@", { ALT: "@@JS@@ $&", JS: "js" }), "@@JS@@ $&");
  assert.throws(() => fill("@@MISSING@@", {}));
});

const require = createRequire(import.meta.url);
let packages = true;
for (const name of ["sharp", "esbuild"]) {
  try { require.resolve(name); } catch { packages = false; }
}
test("a standalone viewer binds both real files, the reference, captions and code hashes", {
  skip: !packages && "optional photo build needs sharp and esbuild",
}, async () => {
  const kino = await readFile(new URL("../../tests/vectors/web/knl4_257x129.kino", import.meta.url));
  const sharp = require("sharp"), raw = { width: 257, height: 129, channels: 4 };
  const rgba = Buffer.from(decodeParallel(kino, raw).rgba);
  const png = await sharp(rgba, { raw }).png().toBuffer();
  const native = await sharp(rgba, { raw }).webp({ lossless: true }).toBuffer();
  const html = await compare(kino, native, png, '"><img src="x">', "A & B </script> @@JS@@");
  assert(!html.includes("<img "));
  assert(html.includes('aria-label="&quot;&gt;&lt;img src=&quot;x&quot;&gt;"'));
  assert(html.includes("A &amp; B &lt;/script&gt; @@JS@@"));
  assert(html.includes("larger"));
  const sha = (data, format = "hex") => createHash("sha256").update(data).digest(format);
  for (const tag of ["script", "style"]) {
    const start = "<" + tag + ">", end = "</" + tag + ">";
    const segments = html.split(start);
    assert.equal(segments.length, 2);
    const code = segments[1].split(end)[0];
    assert(html.includes("'sha256-" + sha(code, "base64") + "'"));
  }
  const proof = JSON.parse(html.split('id="proof">')[1].split("</script>")[0]);
  assert.deepEqual(Buffer.from(proof.kino, "base64"), kino);
  assert.deepEqual(Buffer.from(proof.native, "base64"), native);
  assert.equal(proof.expected, sha(rgba));
  const witness = sharp(Buffer.from(proof.reference, "base64"));
  assert.deepEqual(await witness.ensureAlpha().raw().toBuffer(), rgba);
  const changed = Buffer.from(rgba);
  changed[82]++;
  const other = await sharp(changed, { raw }).png().toBuffer();
  await assert.rejects(() => compare(kino, other, png, "test"), /native pixels/);
  await assert.rejects(() => compare(kino, native, other, "test"), /Kino pixels/);
});
