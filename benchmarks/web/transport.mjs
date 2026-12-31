// A loopback origin for timed navigations. All response bodies are prepared
// before navigation. Chromium throttles the connection, including the HTML.
import { createSecureServer } from "node:http2";
import { X509Certificate, createHash } from "node:crypto";
import { once } from "node:events";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { brotliCompressSync } from "node:zlib";
import { digest } from "./receipts.mjs";

export function resource(type, source, cache = true) {
  const br = type.startsWith("text/") || type === "application/javascript" || type === "image/svg+xml";
  const body = br ? brotliCompressSync(source) : Buffer.from(source);
  return { body, sha256: digest(body), headers: {
    "content-type": type, "content-length": body.length,
    "cache-control": cache ? "public,max-age=31536000,immutable" : "no-store",
    ...(br ? { "content-encoding": "br" } : {}),
  } };
}

export async function origin({ sendBody } = {}) {
  const dir = mkdtempSync(join(tmpdir(), "kino-origin-"));
  const key = join(dir, "key"), cert = join(dir, "cert");
  let server, spki;
  try {
    execFileSync("openssl", ["req", "-newkey", "rsa:2048", "-nodes", "-x509", "-days", "1",
      "-subj", "/CN=localhost", "-keyout", key, "-out", cert], { stdio: "pipe" });
    const keyInfo = new X509Certificate(readFileSync(cert)).publicKey.export({type: "spki", format: "der"});
    spki = createHash("sha256").update(keyInfo).digest("base64");
    server = createSecureServer({ key: readFileSync(key), cert: readFileSync(cert) });
  } finally { rmSync(dir, { recursive: true, force: true }); }
  const routes = new Map(), requests = [], sessions = new Set();
  server.on("session", s => {
    sessions.add(s);
    s.once("close", () => sessions.delete(s));
    s.on("error", () => s.destroy());
  });
  server.on("stream", (stream, headers) => {
    const path = headers[":path"];
    stream.on("error", () => stream.close());
    const r = routes.get(path);
    requests.push({ path, bytes: r?.body.length ?? 0, hash: r?.sha256 ?? null });
    stream.respond(r ? { ":status": 200, ...r.headers } : { ":status": 404 });
    // Only untimed conformance uses a split response. With some AVIFs
    // Chromium presents different pixels when the header arrives early.
    if (r?.holdProbe) {
      // Untimed only. Keep the final bytes unavailable through the
      // diagnostic screenshots. A second request is a failed control.
      const gate = r.holdProbe;
      if (++gate.requests !== 1 || r.splitProbe ||
          !Number.isSafeInteger(gate.prefix) || gate.prefix < 1 || gate.prefix >= r.body.length) {
        gate.failed = true;
        stream.close();
        return;
      }
      stream.write(r.body.subarray(0, gate.prefix), () => { gate.written = true; });
      gate.release.then(() => {
        if (stream.closed || stream.destroyed) gate.failed = true;
        else stream.end(r.body.subarray(gate.prefix), () => { gate.ended = true; });
      });
    } else if (r?.splitProbe) {
      const event = { prefix: 1024, start: performance.now() };
      r.witness?.push(event);
      stream.write(r.body.subarray(0, 1024));
      setTimeout(() => {
        if (stream.closed || stream.destroyed) return;
        event.end = performance.now();
        stream.end(r.body.subarray(1024));
      }, 100);
    } else if (sendBody && r) sendBody(stream, r.body);
    else stream.end(r?.body);
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  return { spki, url: "https://127.0.0.1:" + server.address().port, routes, requests,
    close() { for (const s of sessions) s.destroy(); server.close(); } };
}

export const links = {
  constrained: { mbps: 1.6, rtt: 150 },
  regular: { mbps: 12, rtt: 50 },
  fast: { mbps: 80, rtt: 20 },
};

export async function shape(session, link) {
  await session.send("Network.enable");
  await session.send("Network.emulateNetworkConditions", {
    offline: false, latency: link.rtt,
    downloadThroughput: link.mbps * 125000,
    uploadThroughput: link.mbps * 125000,
  });
}
