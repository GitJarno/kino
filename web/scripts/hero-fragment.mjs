// Static, one decorative backdrop per document. Emit the script in the
// head, before blocking stylesheets. The canvas goes in the normal slot.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { createRequire } from "node:module";
import { heroMetadata } from "./build-hero.mjs";

const sri = bytes => "sha384-" + createHash("sha384").update(bytes).digest("base64");

function start(m, module, integrity, preview) {
  const owner = document.currentScript;
  const native = m.fallback;
  const state = owner.kino = { status: "pending" };
  let release, timer, request, closed = false;
  function end() {
    clearTimeout(timer);
    request?.abort();
  }
  function target(f) {
    const apply = () => {
      const el = document.getElementById("backdrop");
      if (!closed && el?.tagName === "CANVAS") f(el);
    };
    if (document.getElementById("backdrop") || document.readyState !== "loading") apply();
    else document.addEventListener("DOMContentLoaded", apply, { once: true });
  }
  function fallback() {
    if (closed || state.status !== "pending") return;
    state.status = "fallback";
    end();
    target(el => {
      const img = new Image(m.width, m.height);
      img.id = el.id;
      img.className = el.className;
      img.alt = "";
      img.setAttribute("aria-hidden", "true");
      img.setAttribute("elementtiming", el.id);
      img.fetchPriority = "high";
      img.src = native;
      el.replaceWith(img);
    });
  }
  addEventListener("pagehide", e => {
    if (!e.persisted) {
      closed = true;
      end();
      release?.();
    }
  });
  try {
    if (!navigator.gpu || !globalThis.crypto?.subtle || !globalThis.AbortController ||
        !globalThis.ReadableStream || !globalThis.GPUCanvasContext) return fallback();
    request = new AbortController();
    const signal = request.signal;
    timer = setTimeout(fallback, 12000);
    // A preload with different CORS credentials can download the photo
    // twice. One fetch owns the entire stream and shares the abort path.
    m.response = fetch(m.src, { mode: "same-origin", priority: "high", redirect: "error", signal });
    m.response.catch(fallback);
    const script = document.createElement("script");
    script.id = "kino-module";
    script.type = "module";
    script.integrity = integrity;
    script.fetchPriority = "high";
    script.onerror = fallback;
    script.ready = show => target(el => {
      if (signal.aborted) return;
      show(el, m, { preview, signal }).then(result => {
        if (closed || signal.aborted) return result.release?.();
        clearTimeout(timer);
        state.status = result.native ? "fallback" : "final";
        state.diagnostics = result.diagnostics;
        release = result.release;
        if (result.native) end();
      }, fallback);
    });
    script.src = module;
    document.head.append(script);
  } catch { fallback(); }
}

function path(url, extension) {
  assert(typeof url === "string" && /^\/[a-zA-Z0-9_-]+(?:\/[a-zA-Z0-9_-]+)*\.[a-z]+$/.test(url) &&
    url.endsWith("." + extension), "expected an absolute, same-origin asset path");
  return url;
}

export function heroFragment({ image, decoder, src, module, fallback, preview = true }) {
  assert(decoder instanceof Uint8Array && decoder.length && typeof preview === "boolean");
  const metadata = { ...heroMetadata(image), src: path(src, "kino"), fallback: path(fallback, "avif") };
  const integrity = sri(decoder);
  const input = [metadata, path(module, "js"), integrity, preview].map(x => JSON.stringify(x)).join(",");
  const { transformSync } = createRequire(import.meta.url)("esbuild");
  const code = transformSync("(" + start.toString() + ")(" + input + ")", {
    target: "es2020", minify: true, legalComments: "none"
  }).code.trim();
  assert(!/<\/script/i.test(code));
  const size = ' width="' + metadata.width + '" height="' + metadata.height + '"';
  return { metadata, integrity, hash: sri(code),
    head: '<script id="kino-start">' + code + '</script>',
    element: '<noscript><img alt="" aria-hidden="true" fetchpriority="high" src="' +
      fallback + '"' + size + '></noscript><canvas id="backdrop" aria-hidden="true"' + size + '></canvas>' };
}
