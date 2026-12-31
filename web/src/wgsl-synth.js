// WebGPU WGSL generators and weight packers for KNP3 v1 synthesis (U2+, U3+, U3+ Max).
import { toFloat16Array } from "./wgsl-entropy.js";

const R = (n) => [...Array(n).keys()];
const bg = (n, q, d) => `@group(0) @binding(${n}) var${q ? `<${q}>` : ""} ${d};`;

// Keep CPU packing, texture formats and shader arithmetic in lockstep.
// Entropy still uses its original, exact f16 representation of integer weights.
const F16 = Object.freeze({ scalar: "f16", vec: "vec4<f16>", mat: "mat4x4<f16>", enable: "enable f16;", suffix: "h", texture: "rgba16float", stride: 8 });
const F32 = Object.freeze({ scalar: "f32", vec: "vec4<f32>", mat: "mat4x4<f32>", enable: "", suffix: "f", texture: "rgba32float", stride: 16 });

export function synthesisFormat(precision = "f16") {
  if (precision === "f16") return F16;
  if (precision === "f32") return F32;
  throw new RangeError("Kino synthesis precision must be f16 or f32");
}

export function stageSpec(role, h) {
  const nv2 = Math.ceil((h.scales - 2) / 4);
  if (role === "q") return { role, nl: nv2, nf: 0, c: h.qCh, k: 5, glu: true, gate: "all", out: "feat", fuseDya: false, tc: false, dyn: false, QX: 2, QY: 2 };
  if (role === "h") return { role, nl: h.halfOwnOnly ? 1 : 1 + nv2, nf: h.qCh > 0 ? 2 : 0, c: h.hCh, k: 5, glu: true, gate: "all", out: "feat", fuseDya: true, tc: false, dyn: false, QX: 2, QY: 2 };
  return { role: "f", nl: 1, nf: 2, c: h.fCh, k: 3, glu: h.fullCrossGate, gate: "feat", out: "rgb", fuseDya: false, tc: true, dyn: true, QX: 2, QY: 2 };
}

export function stageLayout(sp) {
  const ni = sp.nl + sp.nf, no = 2, K = sp.k * sp.k;
  const gi = sp.glu ? R(ni).filter((i) => sp.gate !== "feat" || i >= sp.nl) : [];
  const g = { A: 0, V: 4 * ni, D: 4 * (ni + no), bd: 4 * (ni + no) + K, ba: 4 * (ni + no) + K + 1 };
  let n = 4 * (ni + no) + K + 2;
  if (sp.glu) { g.bg = n; g.B = Math.ceil((n + 1) / 4) * 4; n = g.B + 4 * gi.length; }
  const SG = Math.ceil(n / 4) * 4, G = sp.c / 4, t = { bn: SG * G };
  let p = Math.ceil((t.bn + no) / 4) * 4;
  if (sp.fuseDya) { t.dya = p; p += 8; t.dyab = p++; }
  if (sp.out === "rgb") { t.w3 = p; p += 8; t.ws = p; p += 4 * ni; t.b3 = p++; t.dy = p; p += 9; t.atom = p; p += 36; }
  return { ni, no, K, gi, G, SG, g, t, vec4s: Math.ceil(p / 4) * 4 };
}

export function packStageWeights(sp, S, h, precision) {
  const L = stageLayout(sp), out = new Float32Array(L.vec4s * 4), n2 = h.scales - 2;
  const sv = (i, a, b, c, d) => { out[i * 4] = a; out[i * 4 + 1] = b; out[i * 4 + 2] = c; out[i * 4 + 3] = d; };
  const s4 = (i, a, s, k) => sv(i, a[k], a[s + k], a[2 * s + k], a[3 * s + k]);
  const sm = (i, M, R_, C_, r0, c0, cM = C_) => {
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) out[(i + c) * 4 + r] = r0 + r < R_ && c0 + c < cM ? M[(r0 + r) * C_ + c0 + c] : 0;
  };
  const slices = sp.role === "q" ? R(sp.nl).map((i) => [i * 4, Math.min(i * 4 + 4, n2)])
    : sp.role === "f" ? [[0, 4], [4, 8], [8, 12]]
      : (() => {
        const s = [[0, 4]], lc = h.halfOwnOnly ? 4 : 4 + n2;
        if (!h.halfOwnOnly) { s.push([4, Math.min(8, lc)]); if (n2 > 4) s.push([8, lc]); }
        if (h.qCh > 0) s.push([lc, lc + 4], [lc + 4, lc + 8]);
        return s;
      })();

  const id = sp.role === "q" ? "2" : sp.role === "h" ? "1" : "0";
  const A = S["a" + id], ab = S["a" + id + "b"], Bm = S["g" + id], bb = S["g" + id + "b"];
  const D = S["d" + id], db = S["d" + id + "b"], V = id === "0" ? S.w2 : S["v" + id], vb = id === "0" ? S.w2b : S["v" + id + "b"];
  const inCh = id === "2" ? n2 : id === "1" ? (h.halfOwnOnly ? 4 : 4 + n2) + (h.qCh > 0 ? 8 : 0) : 12, gIn = id === "0" ? 8 : inCh;

  for (let g = 0; g < L.G; g++) {
    const b = g * L.SG, r0 = g * 4;
    for (let i = 0; i < L.ni; i++) sm(b + L.g.A + 4 * i, A, sp.c, inCh, r0, slices[i][0], slices[i][1]);
    for (let j = 0; j < L.no; j++) sm(b + L.g.V + 4 * j, V, 8, sp.c, j * 4, r0, sp.c);
    for (let k = 0; k < L.K; k++) s4(b + L.g.D + k, D, L.K, r0 * L.K + k);
    sv(b + L.g.bd, db[r0], db[r0 + 1], db[r0 + 2], db[r0 + 3]);
    sv(b + L.g.ba, ab[r0], ab[r0 + 1], ab[r0 + 2], ab[r0 + 3]);
    if (sp.glu) {
      sv(b + L.g.bg, bb[r0], bb[r0 + 1], bb[r0 + 2], bb[r0 + 3]);
      L.gi.forEach((i, idx) => { const [c0, cM] = sp.gate === "feat" ? [idx * 4, idx * 4 + 4] : slices[i]; sm(b + L.g.B + 4 * idx, Bm, sp.c, gIn, r0, c0, cM); });
    }
  }
  for (let j = 0; j < L.no; j++) sv(L.t.bn + j, vb[j * 4], vb[j * 4 + 1], vb[j * 4 + 2], vb[j * 4 + 3]);
  if (sp.fuseDya) { sm(L.t.dya, S.dya, 4, 8, 0, 0, 4); sm(L.t.dya + 4, S.dya, 4, 8, 0, 4, 8); sv(L.t.dyab, S.dyab[0], S.dyab[1], S.dyab[2], S.dyab[3]); }
  if (sp.out === "rgb") {
    sm(L.t.w3, S.w3, 3, 8, 0, 0, 4); sm(L.t.w3 + 4, S.w3, 3, 8, 0, 4, 8);
    for (let i = 0; i < 3; i++) sm(L.t.ws + 4 * i, S.ws, 3, 12, 0, i * 4, i * 4 + 4);
    sv(L.t.b3, S.b3[0], S.b3[1], S.b3[2], 0);
    for (let k = 0; k < 9; k++) s4(L.t.dy + k, S.dy, 9, k);
    for (let k = 0; k < 36; k++) s4(L.t.atom + k, S.atom, 36, k);
  }
  return synthesisFormat(precision) === F32 ? out : toFloat16Array(out);
}

const DITH = `fn dith(p:vec2<u32>)->vec3<f32>{let u=p.x*3242174889u+p.y*2447445414u;let f=vec3<f32>(vec3<u32>(u,u+1431655765u,u+2863311530u))*2.3283064365386963e-10;return select(1.0-sqrt(max(2.0-2.0*f,vec3<f32>(0.0))),sqrt(2.0*f)-1.0,f<vec3<f32>(0.5))*0.00392156862745098;}`;

export function stageWGSL(sp, precision) {
  const { enable, vec, mat, suffix, texture } = synthesisFormat(precision);
  const { QX, QY } = sp, TW = 16 * QX, TH = 16 * QY, L = stageLayout(sp), { ni, no, G, SG, g, t, gi } = L;
  const r = (sp.k - 1) >> 1, R_ = r + (sp.dyn ? 1 : 0), UW = TW - 2 * R_, UH = TH - 2 * R_;
  const Q = R(QX * QY).map((q) => ({ q, x: q % QX, y: Math.floor(q / QX) }));
  const v = (i) => `W[${i >> 2}][${i & 3}]`, m = (i) => `W[${i >> 2}]`, gv = (i) => `W[b+${i >> 2}u][${i & 3}]`, gm = (i) => `W[b+${i >> 2}u]`;
  const nb = sp.tc ? 1 : sp.nl, nt = sp.nf + (sp.dyn ? 1 : 0), nOut = sp.out === "feat" ? (sp.fuseDya ? 3 : 2) : 0;

  const s = [`${enable}struct U{w:u32,h:u32,iw:f32,ih:f32,hw:u32,hh:u32,oy:u32,dither:u32}
${bg(0, "uniform", "u:U")}${bg(1, "uniform", `W:array<${mat},${L.vec4s / 4}>`)}
${R(nb).map((i) => bg(2 + i, "storage,read", `L${i}:array<${vec}>`)).join("")}
${R(nt).map((i) => bg(5 + i, "", `F${i}:texture_2d<f32>`)).join("")}${nt ? bg(8, "", "sm:sampler") : ""}
${sp.out === "feat" ? R(nOut).map((i) => bg(9 + i, "", `O${i}:texture_storage_2d<${texture},write>`)).join("") : bg(9, "storage,read_write", "O:array<u32>") + DITH}
var<workgroup> T:array<${vec},${TW * TH}>;${sp.dyn ? `var<workgroup> YL:array<f32,${TW * TH}>;` : ""}
fn hs(x:${vec})->${vec}{return x*clamp(x+${vec}(3.0${suffix}),${vec}(0.0${suffix}),${vec}(6.0${suffix}))*0.16666667${suffix};}
@compute @workgroup_size(16,16) fn main(@builtin(workgroup_id) wid:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>){
let wg=vec2<u32>(wid.x,wid.y+u.oy);let x0=lid.x*${QX}u;let y0=lid.y*${QY}u;let o=y0*${TW}u+x0;
let ix=i32(wg.x*${UW}u+x0)-${R_};let iy=i32(wg.y*${UH}u+y0)-${R_};let mx=i32(u.w)-1;let my=i32(u.h)-1;`];

  if (sp.tc) {
    s.push(`let hx=i32(u.hw)-1;let hy=i32(u.hh)-1;let qx=ix>>1u;let qy=iy>>1u;`);
    for (const i of R(3)) s.push(`let mx${i}=u32(clamp(qx+${i - 1},0,hx));let my${i}=u32(clamp(qy+${i - 1},0,hy))*u.hw;`);
    for (const j of R(3)) for (const i of R(3)) s.push(`let z${i}_${j}=L0[my${j}+mx${i}];`);
  }
  for (const { q, x, y } of Q) {
    s.push(sp.tc ? `let cx${q}=ix+${x};let cy${q}=iy+${y};` : `let cx${q}=clamp(ix+${x},0,mx);let cy${q}=clamp(iy+${y},0,my);`);
    if (sp.tc) {
      const ts = [];
      for (let ty = -3; ty <= 2; ty++) if (!((y + ty) & 1)) for (let tx = -3; tx <= 2; tx++) if (!((x + tx) & 1)) ts.push(`${v(t.atom + (ty + 3) * 6 + tx + 3)}*z${((x + tx) >> 1) + 1}_${((y + ty) >> 1) + 1}`);
      s.push(`let i0_${q}=${ts.join("+")};`);
    } else s.push(`let p${q}=u32(cy${q})*u.w+u32(cx${q});` + R(sp.nl).map((i) => `let i${i}_${q}=L${i}[p${q}];`).join(""));
    if (nt) s.push(`let uv${q}=(vec2<f32>(f32(cx${q}),f32(cy${q}))+0.5)*vec2<f32>(u.iw,u.ih);`);
    for (const i of R(sp.nf)) s.push(`let i${sp.nl + i}_${q}=${vec}(textureSampleLevel(F${i},sm,uv${q},0.0));`);
    for (const j of R(no)) s.push(`var a${j}_${q}=${v(t.bn + j)};`);
  }
  if (r === 1) for (const d of R(4)) s.push(`let tx${d}=u32(clamp(i32(x0)+${d - 1},0,${TW - 1}));let ty${d}=u32(clamp(i32(y0)+${d - 1},0,${TH - 1}))*${TW}u;`);
  else s.push(`let inner=lid.x>=1u&&lid.x<=14u&&lid.y>=1u&&lid.y<=14u;`);

  s.push(`for(var b=0u;b<${(G * SG) / 4}u;b+=${SG / 4}u){{
${R(ni).map((i) => `let A${i}=${gm(g.A + 4 * i)};`).join("")}let ba=${gv(g.ba)};
${sp.glu ? gi.map((i, idx) => `let B${i}=${gm(g.B + 4 * idx)};`).join("") + `let bg=${gv(g.bg)};` : ""}
${Q.map(({ q, x, y }) => `T[o+${y * TW + x}u]=hs(${R(ni).map((i) => `A${i}*i${i}_${q}`).join("+")}+ba)${sp.glu ? `*(${gi.map((i) => `B${i}*i${i}_${q}`).join("+")}+bg)` : ""};`).join("\n")}
}workgroupBarrier();${r === 2 ? "if(inner){" : ""}`);

  if (r === 1) for (const y of R(4)) for (const x of R(4)) s.push(`let t${x}_${y}=T[ty${y}+tx${x}];`);
  else for (let y = -r; y < QY + r; y++) for (let x = -r; x < QX + r; x++) { const d = y * TW + x; s.push(`let t${x + r}_${y + r}=T[o${d < 0 ? "-" : "+"}${Math.abs(d)}u];`); }
  s.push(R(L.K).map((i) => `let k${i}=${gv(g.D + i)};`).join("") + `let bd=${gv(g.bd)};` + R(no).map((j) => `let V${j}=${gm(g.V + 4 * j)};`).join(""));
  for (const { q, x, y } of Q) s.push(`let h${q}=t${x + r}_${y + r}+hs(bd+${R(L.K).map((i) => `k${i}*t${x + (i % sp.k)}_${y + Math.floor(i / sp.k)}`).join("+")});` + R(no).map((j) => `a${j}_${q}+=V${j}*h${q};`).join(""));
  s.push(`${r === 2 ? "}" : ""}workgroupBarrier();}`);

  const reg = ({ x, y }) => `x0+${x}u>=${R_}u&&x0+${x}u<${TW - R_}u&&y0+${y}u>=${R_}u&&y0+${y}u<${TH - R_}u&&ix+${x}<=mx&&iy+${y}<=my`;
  if (sp.out === "feat") {
    if (sp.fuseDya) s.push(`let DA0=${m(t.dya)};let DA1=${m(t.dya + 4)};let dab=${v(t.dyab)};`);
    for (const z of Q) {
      const p = `vec2<i32>(ix+${z.x},iy+${z.y})`;
      s.push(`if(${reg(z)}){textureStore(O0,${p},vec4<f32>(a0_${z.q}));textureStore(O1,${p},vec4<f32>(a1_${z.q}));${sp.fuseDya ? `textureStore(O2,${p},vec4<f32>(dab+DA0*a0_${z.q}+DA1*a1_${z.q}));` : ""}}`);
    }
  } else {
    for (const { q, x, y } of Q) {
      s.push(`let e0_${q}=vec4<f32>(hs(a0_${q}));let e1_${q}=vec4<f32>(hs(a1_${q}));
let c${q}=vec4<f32>(${v(t.b3)})+mat4x4<f32>(${m(t.w3)})*e0_${q}+mat4x4<f32>(${m(t.w3 + 4)})*e1_${q}+mat4x4<f32>(${m(t.ws)})*vec4<f32>(i0_${q})+mat4x4<f32>(${m(t.ws + 4)})*vec4<f32>(i1_${q})+mat4x4<f32>(${m(t.ws + 8)})*vec4<f32>(i2_${q});
YL[o+${y * TW + x}u]=dot(c${q}.xyz,vec3<f32>(0.299,0.587,0.114));`);
    }
    s.push(`workgroupBarrier();`);
    for (const z of Q) {
      const { q, x, y } = z;
      const yl = (i) => { const d = (y + Math.floor(i / 3) - 1) * TW + x + (i % 3) - 1; return `YL[o${d < 0 ? "-" : "+"}${Math.abs(d)}u]`; };
      s.push(`if(${reg(z)}){let flt=${R(9).map((i) => `vec4<f32>(${v(t.dy + i)})*${yl(i)}`).join("+")};var rgb=c${q}.xyz+dot(flt,textureSampleLevel(F2,sm,uv${q},0.0));let px=u32(ix+${x});let py=u32(iy+${y});if(u.dither!=0u){rgb+=dith(vec2<u32>(px,py));}O[py*u.w+px]=pack4x8unorm(vec4<f32>(rgb,1.0));}`);
    }
  }
  s.push("}");
  return s.join("\n");
}

const packWGSL = (own4, precision) => {
  const { enable, scalar, vec, suffix } = synthesisFormat(precision);
  const own = `${vec}(vec4<f32>(f32(Z[o]),f32(Z[o+n]),f32(Z[o+2u*n]),f32(Z[o+3u*n]))*u.norm)`;
  const coarse = `${vec}(${scalar}(f32(Z[u.zoff+o])*u.norm),0.0${suffix},0.0${suffix},0.0${suffix})`;
  return `${enable}struct U{w:u32,h:u32,zoff:u32,norm:f32,oy:u32,p0:u32,p1:u32,p2:u32}
${bg(0, "uniform", "u:U")}${bg(1, "storage,read", "Z:array<i32>")}${bg(2, "storage,read_write", `D:array<${vec}>`)}
@compute @workgroup_size(16,16) fn main(@builtin(global_invocation_id) g:vec3<u32>){
let id=vec2<u32>(g.x,g.y+16u*u.oy);if(id.x>=u.w||id.y>=u.h){return;}let o=id.y*u.w+id.x;
${own4 ? "let n=u.w*u.h;" : ""}D[o]=${own4 ? own : coarse};}`;
};
export const packCoarseWGSL = (precision) => packWGSL(false, precision);
export const packOwnWGSL = (precision) => packWGSL(true, precision);

const upTaps = (ax, lim, vec) => `let odd=(id.${ax}&1u)!=0u;let b=i32(id.${ax}>>1u)+select(-4,-3,odd);let last=i32(${lim})-1;let wa=${vec}(select(u.k0,u.k1.wzyx,odd));let wb=${vec}(select(u.k1,u.k0.wzyx,odd));`;
const sum8 = (i) => R(8).map((j) => `${j < 4 ? "wa" : "wb"}[${j & 3}]*S${i}[s${j}]`).join("+");

export const upHWGSL = (nv, precision) => {
  const { enable, vec } = synthesisFormat(precision);
  return `${enable}struct U{wi:u32,wo:u32,h:u32,oy:u32,k0:vec4<f32>,k1:vec4<f32>}
${bg(0, "uniform", "u:U")}${R(nv).map((i) => bg(1 + i, "storage,read", `S${i}:array<${vec}>`) + bg(3 + i, "storage,read_write", `D${i}:array<${vec}>`)).join("")}
@compute @workgroup_size(16,16) fn main(@builtin(global_invocation_id) g:vec3<u32>){
let id=vec2<u32>(g.x,g.y+16u*u.oy);if(id.x>=u.wo||id.y>=u.h){return;}${upTaps("x", "u.wi", vec)}let row=id.y*u.wi;
${R(8).map((j) => `let s${j}=row+u32(clamp(b+${j},0,last));`).join("")}let o=id.y*u.wo+id.x;
${R(nv).map((i) => `D${i}[o]=${sum8(i)};`).join("")}}`;
};

export const upVWGSL = (nv, no, own = 1, precision) => {
  const { enable, scalar, vec, suffix } = synthesisFormat(precision);
  const out = own === 4 ? [`${vec}(vec4<f32>(f32(Z[o]),f32(Z[o+n]),f32(Z[o+2u*n]),f32(Z[o+3u*n]))*u.norm)`, ...R(nv).map((i) => `a${i}`)]
    : [`${vec}(p,a0.xyz)`, nv > 1 ? `${vec}(a0.w,a1.xyz)` : `${vec}(a0.w,0.0${suffix},0.0${suffix},0.0${suffix})`];
  return `${enable}struct U{w:u32,hi:u32,ho:u32,norm:f32,k0:vec4<f32>,k1:vec4<f32>,zoff:u32,oy:u32,p0:u32,p1:u32}
${bg(0, "uniform", "u:U")}${bg(6, "storage,read", "Z:array<i32>")}${R(nv).map((i) => bg(1 + i, "storage,read", `S${i}:array<${vec}>`)).join("")}${R(no).map((i) => bg(3 + i, "storage,read_write", `D${i}:array<${vec}>`)).join("")}
@compute @workgroup_size(16,16) fn main(@builtin(global_invocation_id) g:vec3<u32>){
let id=vec2<u32>(g.x,g.y+16u*u.oy);if(id.x>=u.w||id.y>=u.ho){return;}${upTaps("y", "u.hi", vec)}
${R(8).map((j) => `let s${j}=u32(clamp(b+${j},0,last))*u.w+id.x;`).join("")}let o=id.y*u.w+id.x;
${own === 4 ? "let n=u.w*u.ho;" : `let p=${scalar}(f32(Z[u.zoff+o])*u.norm);`}
${R(nv).map((i) => `let a${i}=${sum8(i)};`).join("")}${R(no).map((i) => `D${i}[o]=${out[i]};`).join("")}}`;
};

export function packPreviewWeights(S, h) {
  const n2 = h.scales - 2, nl = Math.ceil(n2 / 4), nf = h.qCh > 0 ? 2 : 0, inCh = n2 + (h.qCh > 0 ? 8 : 0), mats = nl + nf;
  const out = new Float32Array((mats * 4 + 1) * 4);
  const sm = (mi, c0, cM) => { for (let c = 0; c < 4; c++) for (let r = 0; r < 3; r++) out[(mi * 4 + c) * 4 + r] = c0 + c < cM ? S.r4[r * inCh + c0 + c] : 0; };
  for (let i = 0; i < nl; i++) sm(i, i * 4, Math.min(i * 4 + 4, n2));
  for (let j = 0; j < nf; j++) sm(nl + j, n2 + j * 4, n2 + j * 4 + 4);
  out.set([S.r4b[0], S.r4b[1], S.r4b[2], 1], mats * 16);
  return out;
}

export const previewQWGSL = (nl, nf, precision) => {
  const { enable, vec, texture } = synthesisFormat(precision);
  return `${enable}struct U{w:u32,h:u32,p0:u32,p1:u32}struct PW{M:array<mat4x4<f32>,${nl + nf}>,b:vec4<f32>}
${bg(0, "uniform", "u:U")}${bg(1, "uniform", "W:PW")}${R(nl).map((i) => bg(2 + i, "storage,read", `L${i}:array<${vec}>`)).join("")}
${R(nf).map((j) => bg(4 + j, "", `F${j}:texture_2d<f32>`)).join("")}${bg(6, "", `OUT:texture_storage_2d<${texture},write>`)}
@compute @workgroup_size(16,16) fn main(@builtin(global_invocation_id) id:vec3<u32>){
if(id.x>=u.w||id.y>=u.h){return;}let o=id.y*u.w+id.x;let pos=vec2<i32>(id.xy);var rgb=W.b;
${R(nl).map((i) => `rgb+=W.M[${i}]*vec4<f32>(L${i}[o]);`).join("")}${R(nf).map((j) => `rgb+=W.M[${nl + j}]*textureLoad(F${j},pos,0);`).join("")}
textureStore(OUT,pos,vec4<f32>(rgb.xyz,1.0));}`;
};

export const previewUpWGSL = () => `struct U{w:u32,h:u32,iw:f32,ih:f32,oy:u32,dither:u32,p0:u32,p1:u32}
${bg(0, "uniform", "u:U")}${bg(1, "", "SRC:texture_2d<f32>")}${bg(2, "", "sm:sampler")}${bg(3, "storage,read_write", "O:array<u32>")}${DITH}
@compute @workgroup_size(16,16) fn main(@builtin(global_invocation_id) g:vec3<u32>){
let id=vec2<u32>(g.x,g.y+16u*u.oy);if(id.x>=u.w||id.y>=u.h){return;}
var rgb=textureSampleLevel(SRC,sm,(vec2<f32>(id)+0.5)*vec2<f32>(u.iw,u.ih),0.0).xyz;
if(u.dither!=0u){rgb+=dith(id);}O[id.y*u.w+id.x]=pack4x8unorm(vec4<f32>(rgb,1.0));}`;

export const alphaCompositeWGSL = () => `struct U{w:u32,h:u32,p0:u32,p1:u32}
${bg(0, "uniform", "u:U")}${bg(1, "storage,read", "A:array<u32>")}${bg(2, "storage,read_write", "O:array<u32>")}
@compute @workgroup_size(16,16) fn main(@builtin(global_invocation_id) id:vec3<u32>){
if(id.x>=u.w||id.y>=u.h){return;}let i=id.y*u.w+id.x;O[i]=(O[i]&0x00ffffffu)|(((A[i>>2u]>>((i&3u)*8u))&0xffu)<<24u);}`;

export const blitCanvasWGSL = () => `struct U{w:u32,h:u32,premul:u32,p1:u32}
${bg(0, "uniform", "u:U")}${bg(1, "storage,read", "O:array<u32>")}
@vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32>{return vec4<f32>(f32((i&1u)<<2u)-1.0,f32((i&2u)<<1u)-1.0,0.0,1.0);}
@fragment fn fs(@builtin(position) p:vec4<f32>)->@location(0) vec4<f32>{
let c=unpack4x8unorm(O[min(u32(p.y),u.h-1u)*u.w+min(u32(p.x),u.w-1u)]);return select(c,vec4<f32>(c.rgb*c.a,c.a),u.premul!=0u);}`;
