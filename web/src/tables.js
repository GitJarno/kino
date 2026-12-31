// Normative KNP3 v1 probability, geometric tail, compact GPU, and flat-mode tables.
export const M_PROB = 4096, LBMIN = -26, LBN = 59, WLBN = 96, DN = 32;
export const FTN = LBN * 17, GTN = LBN * 8, FGN = LBN * 16;

let _ent, _gpu, _flat;
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

export function buildEntropyTables() {
  const FN = new Uint16Array(LBN * DN), FP = new Uint16Array(LBN * DN);
  const WFN = new Uint16Array(WLBN), QR = new Uint16Array(WLBN);
  const GF = new Uint16Array(4081 * 15), GC = new Uint16Array(4081 * 16);
  for (let i = 0; i < WLBN; i++) {
    const ib = Math.exp(-(LBMIN + i) / 8);
    if (i < LBN) {
      for (let j = 0; j < DN; j++) {
        const d = (j - 16) / 32;
        const fn = clamp(Math.floor(2048 * Math.exp(-(0.5 + d) * ib) + 0.5), 1, 4094);
        FN[i * DN + j] = fn;
        FP[i * DN + j] = Math.min(Math.max(Math.floor(2048 * Math.exp(-(0.5 - d) * ib) + 0.5), 1), 4095 - fn);
      }
    }
    WFN[i] = clamp(Math.floor(2048 * Math.exp(-0.5 * ib) + 0.5), 1, 2047);
    QR[i] = clamp(Math.floor(Math.min(Math.exp(-ib), 0.996) * 4096 + 0.5), 0, 4080);
  }
  for (let qr = 0; qr <= 4080; qr++) {
    const pn = Math.max(4096 - qr, 1), fo = qr * 15, co = qr * 16;
    let rem = 4081, acc = 0;
    for (let s = 0; s < 14; s++) { const t = Math.min((rem * pn + 2048) >> 12, rem); rem -= t; GF[fo + s] = t + 1; }
    GF[fo + 14] = rem + 1;
    GC[co] = 0;
    for (let s = 0; s < 15; s++) GC[co + s + 1] = (acc += GF[fo + s]);
  }
  return { FN, FP, WFN, QR, GF, GC };
}

export const getEntropyTables = () => (_ent ??= buildEntropyTables());

export function buildGpuTables() {
  const { FN, FP, QR, GF, GC } = getEntropyTables();
  const out = new Uint32Array(FTN + GTN + FGN);
  for (let l = 0; l < LBN; l++) {
    const row = l * DN;
    for (let d = 1; d < 16; d++) {
      if (FN[row + 16 - d] !== FP[row + 16 + d] || FP[row + 16 - d] !== FN[row + 16 + d]) throw new Error("asymmetric table");
    }
    for (let d = 0; d < 17; d++) {
      out[l * 17 + d] = d === 16 ? FP[row] | (FN[row] << 12) : FN[row + 16 + d] | (FP[row + 16 + d] << 12);
    }
    const qr = QR[l], co = qr * 16, fo = qr * 15;
    for (let k = 0; k < 16; k++) out[FTN + l * 8 + (k >> 1)] |= GC[co + k] << (16 * (k & 1));
    for (let k = 0; k < 15; k++) out[FTN + GTN + l * 16 + k] = GC[co + k] | (GF[fo + k] << 16);
  }
  return out;
}

export const getGpuTables = () => (_gpu ??= buildGpuTables());

export function buildFlatTables() {
  const STRETCH = new Int16Array(4096), SQUASH = new Uint16Array(2817);
  for (let k = 0; k < 4096; k++) { const p = (k + 0.5) / 4096; STRETCH[k] = Math.round(256 * Math.log(p / (1 - p))); }
  for (let k = 0; k <= 2816; k++) SQUASH[k] = clamp(Math.round(65536 / (1 + Math.exp(-(k - 1408) / 128))), 1, 65535);
  return { STRETCH, SQUASH };
}

export const getFlatTables = () => (_flat ??= buildFlatTables());
