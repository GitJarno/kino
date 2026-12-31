// WebGPU WGSL generators for normative KNP3 v1 integer-in-f32 entropy decoding.
import { FTN, GTN, FGN } from "./tables.js";
import { TILE_H } from "./parser.js";

const R = (n) => [...Array(n).keys()];
const _f = new Float32Array(1), _u = new Uint32Array(_f.buffer);

export function toFloat16Array(vals) {
  if (typeof Float16Array !== "undefined") return new Float16Array(vals);
  const out = new Uint16Array(vals.length);
  for (let i = 0; i < vals.length; i++) {
    _f[0] = vals[i];
    const x = _u[0], s = (x >>> 16) & 0x8000, e = ((x >>> 23) & 255) - 112;
    let m = x & 0x7fffff;
    out[i] = e <= 0 ? (e < -10 ? s : s | ((((m | 0x800000) >>> (1 - e)) + 0x1000) >>> 13)) : e >= 31 ? s | 0x7c00 : s | (e << 10) | ((m + 0x1000) >>> 13);
  }
  return out;
}

// Pack ARM integer weights (in [-2047, 2047], exact in f16) unscaled; exact power-of-2 shifts happen in f32.
export function packArmWeights({ w1, b1, sm, sl, w2, b2, wm, wl, bo }, ni, ah) {
  const gi = Math.ceil(ni / 4), go = ah / 4, v = [];
  for (const a of [w1, w2, b1, b2, sm, sl, wm, wl]) for (const x of a) if (x < -2047 || x > 2047) throw new Error("ARM range");
  const L = { gi, go, A: 0 };
  for (const g of R(go)) for (const i of R(gi)) for (const c of R(4)) for (const k of R(4)) v.push(4 * i + c < ni ? w1[(4 * i + c) * ah + 4 * g + k] : 0);
  L.B = v.length / 16;
  for (const g of R(go)) for (const i of R(go)) for (const c of R(4)) for (const k of R(4)) v.push(w2[(4 * i + c) * ah + 4 * g + k]);
  const pv = (a) => { const o = v.length / 4; for (let i = 0; i < a.length; i += 4) for (const k of R(4)) v.push(i + k < a.length ? a[i + k] : 0); return o; };
  L.b1 = pv(b1); L.b2 = pv(b2); L.sm = pv(sm); L.sl = pv(sl); L.wm = pv(wm); L.wl = pv(wl);
  while (v.length % 16) v.push(0);
  return { data: toFloat16Array(v), L, mats: v.length / 16, bo };
}

const UNI = `struct U{w:i32,h:i32,off:u32,ksh:u32,gain:i32,bias:f32,fl:u32,n:u32,nc:u32,M:u32,S:u32,oy:u32,bom:f32,bol:f32,q0:u32,q1:u32,a:vec4<u32>,b:vec4<u32>,c:vec4<i32>}`;
const bg = (n, q, d) => `@group(0) @binding(${n}) var<${q}> ${d};`;

export function makeEntropyUniform(o) {
  const b = new ArrayBuffer(112), i = new Int32Array(b), u = new Uint32Array(b), f = new Float32Array(b);
  i[0] = o.w || 0; i[1] = o.h || 0; u[2] = o.off || 0; u[3] = o.ksh || 0;
  i[4] = o.gain || 0; f[5] = (o.bias || 0) * 1024 + 2048; u[6] = o.fl || 0; u[7] = o.n || 0;
  u[8] = o.nc || 0; u[9] = o.M || 0; u[10] = o.S || 0; u[11] = o.oy || 0;
  if (o.bo) { f[12] = o.bo[0]; f[13] = o.bo[1]; }
  if (o.a) u.set(o.a, 16);
  if (o.b) u.set(o.b, 20);
  if (o.c) i.set(o.c, 24);
  return new Uint8Array(b);
}

const V = (i) => `vec4<f32>(W[${i >> 2}][${i & 3}])`, MM = (i) => `mat4x4<f32>(W[${i}])`;
const LIB = `fn hsw(z:vec4<f32>)->vec4<f32>{return floor((z*clamp(z+384.0,vec4<f32>(0.0),vec4<f32>(768.0))+384.5)*0.0013020833333333333);}
fn soft(x:f32)->f32{let r=min(x,8191.0);return floor((256.0*r+0.5)/(2048.0+r));}`;

function armBody(L, inp, out) {
  const s = [], { gi, go } = L;
  for (const i of R(gi)) s.push(`let v${i}=vec4<f32>(${[0, 1, 2, 3].map((k) => inp[4 * i + k] ?? "0.0").join(",")});`);
  for (const g of R(go)) {
    const t = R(gi).map((i) => {
      const n = Math.min(4, inp.length - 4 * i), M = L.A + g * gi + i;
      return n <= 2 ? R(n).map((c) => `vec4<f32>(W[${M}][${c}])*v${i}.${"xy"[c]}`).join("+") : `${MM(M)}*v${i}`;
    }).join("+");
    s.push(`let h${g}=hsw(floor((${V(L.b1 + g)}*32.0+${t})*0.015625+0.5));`);
  }
  for (const g of R(go)) s.push(`let k${g}=h${g}+hsw(floor((${V(L.b2 + g)}*64.0+${R(go).map((i) => `${MM(L.B + g * go + i)}*h${i}`).join("+")})*0.0078125+0.5));`);
  const hd = (a, b, c) => `u.bo${c}+2.0*(${R(gi).map((i) => `dot(${V(a + i)},v${i})`).join("+")})+${R(go).map((i) => `dot(${V(b + i)},k${i})`).join("+")}`;
  s.push(`let mr=i32(${hd(L.sm, L.wm, "m")});let lr=${hd(L.sl, L.wl, "l")};let mu=(mr*u.gain+(1<<(u.ksh-1u)))>>u.ksh;${out}=(u32(mu+16)<<7u)|u32(clamp(floor((lr+u.bias)*0.000244140625)+26.0,0.0,58.0));`);
  return s.join("\n");
}

const LOOK = `let lb=p&127u;let dd=i32((p>>7u)&31u)-16;let e=FT[lb*17u+u32(abs(dd))];let ea=e&4095u;let eb=e>>12u;let fn_=select(ea,eb,dd<0);`;
const SYM = (fl, pk) => `${pk ? LOOK : ""}let f0=4096u-ea-eb;var c=st&4095u;var q=${pk ? "i32(p)>>12u" : "i32(p.y)"};
if(c<f0){st=f0*(st>>12u)+c;if(st<65536u&&pos<pe){st=(st<<16u)|word(pos);pos++;}}else{
let neg=c<f0+fn_;st=select((ea+eb-fn_)*(st>>12u)+c-f0-fn_,fn_*(st>>12u)+c-f0,neg);if(st<65536u&&pos<pe){st=(st<<16u)|word(pos);pos++;}
let o=${pk ? `max(lb,${fl})` : "p.x>>24u"};var mag=0;
for(var guard=0;guard<512;guard++){c=st&4095u;let cc=vec4<u32>(c*65537u+0x80008000u);
let b0=countOneBits((cc-GT[2u*o])&vec4<u32>(0x80008000u));let b1=countOneBits((cc-GT[2u*o+1u])&vec4<u32>(0x80008000u));
let k=b0.x+b0.y+b0.z+b0.w+b1.x+b1.y+b1.z+b1.w-1u;let g=FG[o*16u+k];
st=(g>>16u)*(st>>12u)+c-(g&0xffffu);if(st<65536u&&pos<pe){st=(st<<16u)|word(pos);pos++;}
if(k<14u){mag+=i32(k)+1;break;}mag+=14;}q+=select(mag,-mag,neg);}`;

const WORD = `var<private> win:array<vec4<u32>,2>;var<private> wb:u32;
fn word(p:u32)->u32{let i=(p>>1u)-wb;if(i<8u){return(win[i>>2u][i&3u]>>(16u*(p&1u)))&0xffffu;}return(BS[p>>3u][(p>>1u)&3u]>>(16u*(p&1u)))&0xffffu;}`;
const TB_DECL = `var<workgroup> FT:array<u32,${FTN}>;var<workgroup> GT:array<vec4<u32>,${GTN / 4}>;var<workgroup> FG:array<u32,${FGN}>;`;
const TB_LD = (s) => `for(var i=li;i<${FTN}u;i+=${s}u){FT[i]=TB[i];}for(var i=li;i<${GTN / 4}u;i+=${s}u){let j=${FTN}u+4u*i;GT[i]=vec4<u32>(TB[j],TB[j+1u],TB[j+2u],TB[j+3u]);}for(var i=li;i<${FGN}u;i+=${s}u){FG[i]=TB[${FTN + GTN}u+i];}`;

export const extWGSL = () => `${UNI}
${bg(0, "uniform", "u:U")}${bg(1, "uniform", "F:array<vec4<f32>,12>")}${bg(2, "uniform", "D:array<vec4<u32>,12>")}
${bg(3, "storage,read", "Q:array<i32>")}${bg(4, "storage,read_write", "E:array<vec4<f32>>")}
@compute @workgroup_size(16,8) fn main(@builtin(global_invocation_id) id:vec3<u32>){
let w=u.w;let h=u.h;let x=i32(id.x);let y=i32(id.y);if(x>=w||y>=h){return;}
let r=u32(y*w);let i=2u*(r+id.x);let lo=vec4<f32>(-4096.0);let hi=vec4<f32>(4096.0);
if(u.n==0u){E[i]=vec4<f32>(0.0,floor(F[0].xyz*0.0078125+0.5));E[i+1u]=vec4<f32>(0.0);return;}
let s=F[1].w;let o=D[1].x;let c=clamp(f32(Q[o+r+id.x])*s,-4096.0,4096.0);
let d=clamp(clamp(vec4<f32>(f32(Q[o+r+u32(max(x-1,0))]),f32(Q[o+r+u32(min(x+1,w-1))]),f32(Q[o+u32(max(y-1,0)*w)+id.x]),f32(Q[o+u32(min(y+1,h-1)*w)+id.x]))*s,lo,hi)-c,lo,hi);
var g=F[0].xyz+c*F[1].xyz;
for(var k=2u;k<=u.n;k++){let p=D[k];g+=clamp(f32(Q[p.x+min(id.y>>p.w,p.z-1u)*p.y+min(id.x>>p.w,p.y-1u)])*F[k].w,-4096.0,4096.0)*F[k].xyz;}
let a=min(dot(abs(d),vec4<f32>(2.0)),8191.0);E[i]=vec4<f32>(c*256.0+floor((256.0*a+0.5)/(2048.0+a)),floor(g*0.0078125+0.5));E[i+1u]=d;}`;

const C12 = [[-1, 0], [0, -1], [-1, -1], [1, -1], [-2, 0], [0, -2], [-2, -1], [2, -1], [-1, -2], [1, -2], [-3, 0], [0, -3]];

export function waveWGSL(L, mats, TW) {
  const TH = TILE_H, RS = TH + 3;
  const own = C12.map(([dx, dy], i) => `let o${i}=f32(RG[((t+${16 + dx + 3 * dy}u)&15u)*${RS}u+r+${3 + dy}u])*sc;`).join("");
  const act = "2.0*abs(o0-o1)+2.0*abs(o0-o2)+2.0*abs(o1-o2)+2.0*abs(o1-o3)+abs(o0-o4)+abs(o1-o5)+abs(o0)+abs(o1)";
  const inp = [...R(12).map((i) => `o${i}`), "pc", "pn.x", "pn.y", "pn.z", "pn.w", "e0.y", "e0.z", "e0.w", `soft(${act})`, "e0.x-256.0*pc"];
  return `enable f16;${UNI}
${bg(0, "uniform", "u:U")}${bg(1, "uniform", `W:array<mat4x4<f16>,${mats}>`)}${bg(2, "storage,read", "TB:array<u32>")}
${bg(3, "storage,read", "E:array<vec4<f32>>")}${bg(4, "storage,read", "BS:array<vec4<u32>>")}
${bg(5, "storage,read_write", "ST:array<vec4<u32>>")}${bg(6, "storage,read_write", "Q:array<i32>")}
${TB_DECL}var<workgroup> RG:array<f16,${16 * RS}>;var<workgroup> PR:array<vec2<u32>,${TH}>;${WORD}${LIB}
@compute @workgroup_size(${TH}) fn main(@builtin(workgroup_id) wg:vec3<u32>,@builtin(local_invocation_index) r:u32){
let li=r;${TB_LD(TH)}
let tb=wg.y+u.oy;let ti=tb*u.nc+wg.x;let y=i32(tb*${TH}u+r);let x0=i32(wg.x*${TW}u)-3*i32(r);
let rows=min(${TH},u.h-i32(tb*${TH}u));let tn=u32(clamp(u.w+3*(rows-1)-i32(wg.x*${TW}u),0,${TW}));
let S=u.S;let mine=r<S;let pw=(u.w+1)>>1u;let ph=(u.h+1)>>1u;let pr=u32(min(y>>1u,ph-1)*pw);let my=(y&1)!=0;let sc=f32(u.c.x);
var st=0u;var pos=0u;var pe=0u;if(mine){let z=ST[ti*S+r];st=z.x;pos=z.y;pe=z.z;}
workgroupBarrier();
let eb0=2u*pr;let em=u32(pw)-1u;var n0=E[eb0+2u*min(u32(max(x0,0)>>1u),em)];var n1=E[eb0+2u*min(u32(max(x0,0)>>1u),em)+1u];
for(var t=0u;t<tn;t++){let x=x0+i32(t);let live=x>=0&&x<u.w&&y<u.h;
if(mine){let b=pos>>3u;win[0]=BS[b];win[1]=BS[b+1u];wb=b<<2u;}
var pv=vec2<u32>(0u);
if(live){let e0=n0;let e1=n1;let pc=floor(e0.x*0.00390625);let pn=vec4<f32>(select(e1.yx,e1.xy,(x&1)!=0),select(e1.wz,e1.zw,my));${own}
var pk=0u;${armBody(L, inp, "pk")}
let p=pk;${LOOK}pv=vec2<u32>(fn_|((ea+eb-fn_)<<12u)|(max(lb,u.fl)<<24u),u32(i32(p)>>12u));}
PR[r]=pv;{let en=eb0+2u*min(u32(max(x+1,0)>>1u),em);n0=E[en];n1=E[en+1u];}
workgroupBarrier();
if(mine){for(var k=r;k<${TH}u;k+=S){let p=PR[k];let ri=(t&15u)*${RS}u+k+3u;let xk=i32(wg.x*${TW}u+t)-3*i32(k);
if(p.x==0u){let v=select(RG[((t+15u)&15u)*${RS}u+k+3u],0.0h,xk<0);RG[ri]=v;if(k==0u){RG[ri-1u]=v;RG[ri-2u]=v;RG[ri-3u]=v;}continue;}
let fn_=p.x&4095u;let ea=fn_;let eb=(p.x>>12u)&4095u;${SYM("u.fl", false)}
let v=f16(clamp(q,-u.c.y,u.c.y));RG[ri]=v;Q[u.off+(tb*${TH}u+k)*u32(u.w)+u32(xk)]=q;
if(k==0u){RG[ri-1u]=v;RG[ri-2u]=v;RG[ri-3u]=v;}
if(t==0u||xk==0){for(var j=1u;j<10u;j++){let b=((t+16u-j)&15u)*${RS}u+k+3u;RG[b]=v;if(k==0u){RG[b-1u]=v;RG[b-2u]=v;RG[b-3u]=v;}}}}}
workgroupBarrier();}
if(mine){ST[ti*S+r]=vec4<u32>(st,pos,pe,0u);}}`;
}

export const coarseWGSL = () => `${UNI}
${bg(0, "uniform", "u:U")}${bg(1, "uniform", "F:array<vec4<f32>,36>")}${bg(2, "uniform", "D:array<vec4<u32>,12>")}
${bg(3, "storage,read", "Q:array<i32>")}${bg(4, "storage,read_write", "E:array<vec4<f32>>")}
@compute @workgroup_size(16,8) fn main(@builtin(global_invocation_id) id:vec3<u32>){
if(i32(id.x)>=u.w||i32(id.y)>=u.h){return;}
var g0=F[0].xyz;var g1=F[12].xyz;var g2=F[24].xyz;
for(var k=1u;k<=u.n;k++){let p=D[k];let s=clamp(f32(Q[p.x+min(id.y>>p.w,p.z-1u)*p.y+min(id.x>>p.w,p.y-1u)])*F[k].w,-4096.0,4096.0);g0+=s*F[k].xyz;g1+=s*F[12u+k].xyz;g2+=s*F[24u+k].xyz;}
let i=id.y*u32(u.w)+id.x;let n=u32(u.w*u.h);E[i]=vec4<f32>(g0,0.0);E[n+i]=vec4<f32>(g1,0.0);E[2u*n+i]=vec4<f32>(g2,0.0);}`;

export function detailWGSL(L, mats) {
  const actD = (c) => `soft(4.0*(abs(tW.${c})+abs(tE.${c})+abs(tN.${c})+abs(tS.${c}))+3.0*(abs(tNW.${c})+abs(tNE.${c})+abs(tSW.${c})+abs(tSE.${c})))`;
  const inp = [
    "g.x", "g.y", "g.z",
    "soft(4.0*abs(tW.x-tE.x))", "soft(4.0*abs(tN.x-tS.x))",
    "soft(2.0*(abs(m.x-tW.x)+abs(m.x-tE.x)+abs(m.x-tN.x)+abs(m.x-tS.x)))",
    "soft(8.0*abs(m.y))", actD("y"), "soft(8.0*abs(m.z))", actD("z"),
  ];
  return `enable f16;${UNI}
${bg(0, "uniform", "u:U")}${bg(1, "uniform", `W:array<mat4x4<f16>,${mats}>`)}${bg(2, "uniform", "F:array<vec4<f32>,4>")}
${bg(3, "storage,read", "Q:array<i32>")}${bg(4, "storage,read", "C:array<vec4<f32>>")}${bg(5, "storage,read_write", "PAR:array<u32>")}
var<workgroup> T:array<vec3<f32>,324>;${LIB}
fn ld(o:u32,i:u32)->f32{return select(clamp(f32(Q[o+i])*32.0,-4096.0,4096.0),0.0,o==0xffffffffu);}
@compute @workgroup_size(16,16) fn main(@builtin(workgroup_id) wg:vec3<u32>,@builtin(local_invocation_id) l:vec3<u32>,@builtin(local_invocation_index) li:u32){
let ox=i32(wg.x*16u)-1;let oy=i32((wg.y+u.oy)*16u)-1;
for(var k=li;k<324u;k+=256u){let i=u32(clamp(oy+i32(k/18u),0,u.h-1)*u.w+clamp(ox+i32(k%18u),0,u.w-1));T[k]=vec3<f32>(ld(u.a.x,i),ld(u.a.y,i),ld(u.a.z,i));}
workgroupBarrier();
let x=wg.x*16u+l.x;let y=(wg.y+u.oy)*16u+l.y;if(i32(x)>=u.w||i32(y)>=u.h){return;}
let c=l.y*18u+l.x;let tNW=T[c];let tN=T[c+1u];let tNE=T[c+2u];let tW=T[c+18u];let m=T[c+19u];let tE=T[c+20u];let tSW=T[c+36u];let tS=T[c+37u];let tSE=T[c+38u];
let g=floor((C[u.b.x+(y>>1u)*u.nc+(x>>1u)].xyz+m.x*F[0].xyz+m.y*F[1].xyz+m.z*F[2].xyz)*0.0078125+0.5);
var pk=0u;${armBody(L, inp, "pk")}PAR[y*u32(u.w)+x]=pk;}`;
}

export const ransWGSL = (B = 4) => `${UNI}
${bg(0, "uniform", "u:U")}${bg(1, "storage,read", "TB:array<u32>")}${bg(2, "storage,read", "PAR:array<u32>")}
${bg(3, "storage,read", "BS:array<vec4<u32>>")}${bg(4, "storage,read_write", "ST:array<vec4<u32>>")}${bg(5, "storage,read_write", "Q:array<i32>")}
${TB_DECL}${WORD}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(local_invocation_index) li:u32){
${TB_LD(64)}workgroupBarrier();
let m=id.x;if(m>=u.M){return;}let z=ST[m];var st=z.x;var pos=z.y;let pe=z.z;let M=u.M;let n=u.n;
for(var k=m;k<n;k+=${B}u*M){let b=pos>>3u;${R(B).map((i) => `let p${i}=PAR[min(k+${i}u*M,n-1u)];`).join("")}win[0]=BS[b];win[1]=BS[b+1u];wb=b<<2u;
${R(B).map((i) => `${i ? `if(k+${i}u*M<n)` : ""}{let p=p${i};${SYM("u.fl", true)}Q[u.off+k+${i}u*M]=q;}`).join("\n")}}
ST[m]=vec4<u32>(st,pos,pe,0u);}`;
