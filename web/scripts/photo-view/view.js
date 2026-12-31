// The generated file contains two real encoded images and a freshly
// generated reference PNG. No requests, cache or server are involved.
import { decodeParallel } from "../../src/parallel.js";

const get = id => document.getElementById(id);
const { width, height, expected, mime, native, kino, reference, label } = JSON.parse(get("proof").textContent);
const area = width * height;
const display = get("photo");
const ctx = display.getContext("2d", { colorSpace: "srgb" });
const number = n => n.toLocaleString("en-US");
const digest = async data => Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", data)),
  x => x.toString(16).padStart(2, "0")).join("");

async function browserPixels(kind, base64) {
  const img = new Image();
  img.src = "data:" + kind + ";base64," + base64;
  await img.decode();
  if (img.naturalWidth !== width || img.naturalHeight !== height) throw Error("geometry changed");
  const scratch = document.createElement("canvas");
  scratch.width = width;
  scratch.height = height;
  const reader = scratch.getContext("2d", { colorSpace: "srgb", willReadFrequently: true });
  reader.drawImage(img, 0, 0);
  return reader.getImageData(0, 0, width, height);
}

async function start() {
  const bytes = Uint8Array.from(atob(kino), c => c.charCodeAt(0));
  const decoded = decodeParallel(bytes, { width, height }).rgba;
  const right = new ImageData(new Uint8ClampedArray(decoded), width, height);
  if (await digest(right.data) !== expected) throw Error("incorrect Kino decode");
  const png = async () => {
    const data = await browserPixels("image/png", reference);
    if (await digest(data.data) !== expected) throw Error("incorrect reference");
    return data;
  };
  let left, source = label;
  try { left = await browserPixels(mime, native); }
  catch {
    left = await png();
    source = "Reference PNG";
    get("left").textContent = source;
    get("note").textContent = "This browser could not decode " + label +
      ". The viewer is comparing the reference PNG with Kino. The file sizes still refer to " + label + " and Kino.";
  }
  const diff = new ImageData(width, height);
  let changed = 0, peak = 0;
  for (let i = 0; i < left.data.length; i += 4) {
    let pixel = 0;
    for (let c = 0; c < 4; c++) {
      const d = Math.abs(left.data[i + c] - right.data[i + c]);
      pixel = Math.max(pixel, d);
      if (c < 3) diff.data[i + c] = Math.min(255, 16 * d);
      else if (d) diff.data[i] = Math.min(255, 16 * d);
    }
    diff.data[i + 3] = 255;
    peak = Math.max(peak, pixel);
    if (pixel) changed++;
  }
  if ((await digest(left.data) === expected) !== (changed === 0)) throw Error("inconsistent comparison");
  get("count").textContent = number(changed) + " of " + number(area) + " pixels differ";
  get("prooftext").textContent = changed ?
    "Kino matches the source. " + source + " differs in this browser. Largest channel error " + peak + " of 255." :
    source + " and Kino match the reference in all four channels. The difference view is black.";
  // Preserve the actual mismatch. Show the source separately only
  // after verifying a second in-browser decode against the same hash.
  let referencePixels;
  if (changed) {
    get("count").classList.add("warn");
    try {
      referencePixels = await png();
      get("reference").hidden = false;
      get("note").textContent = "This browser rendered " + label +
        " differently. Choose Reference PNG to see the verified source.";
    } catch {
      get("note").textContent = "The reference PNG could not be verified in this browser.";
    }
  }

  const slider = get("split"), frame = get("frame"), divider = get("divider"), zoom = get("zoom");
  const modes = [...document.querySelectorAll("[data-mode]")].filter(b => !b.hidden);
  function paint(mode) {
    const mix = mode === "mix";
    const split = Math.round(width * Number(slider.value) / 100);
    const first = mode === "diff" ? diff : mode === "right" ? right :
      mode === "reference" ? referencePixels : left;
    ctx.putImageData(first, 0, 0);
    if (mix && split < width) ctx.putImageData(right, 0, 0, split, 0, width - split, height);
    divider.hidden = !mix || split === 0 || split === width;
    divider.style.left = (100 * split / width) + "%";
    for (const b of modes) b.setAttribute("aria-pressed", String(b.dataset.mode === mode));
    slider.setAttribute("aria-valuetext", slider.value + "% " + source + " on the left");
    get("view").textContent = mix ? source + " on the left · Kino on the right" :
      mode === "diff" ? "Absolute channel difference ×16" : mode === "right" ? "Kino" :
        mode === "reference" ? "Verified source · identical to Kino" : source;
    get("figure").dataset.view = mode;
  }
  for (const b of modes) b.addEventListener("click", () => paint(b.dataset.mode));
  slider.addEventListener("input", () => paint("mix"));
  zoom.addEventListener("click", () => {
    const full = frame.classList.toggle("actual");
    zoom.textContent = full ? "Fit" : "100%";
    zoom.setAttribute("aria-pressed", String(full));
    if (full) {
      frame.scrollLeft = (frame.scrollWidth - frame.clientWidth) / 2;
      frame.scrollTop = (frame.scrollHeight - frame.clientHeight) / 2;
    }
  });
  paint("mix");
  get("tools").disabled = false;
  get("figure").hidden = false;
  get("native-file").href = "data:" + mime + ";base64," + native;
  get("png-file").href = "data:image/png;base64," + reference;
  get("kino-file").href = "data:application/octet-stream;base64," + kino;
  document.documentElement.dataset.result = changed ? "different" : source === label ? "exact" : "reference";
}

start().catch(() => {
  get("count").textContent = "Could not verify the images";
  get("prooftext").textContent = "Open this file in a browser with WebAssembly, SIMD and Web Crypto enabled.";
  document.documentElement.dataset.result = "error";
});
