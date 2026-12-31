// Portions adapted from the JPEG XL project's SSIMULACRA2 implementation.
// Copyright (c) the JPEG XL Project Authors. All rights reserved.
// See LICENSES/libjxl-BSD-3-Clause.txt for terms and NOTICE for sources.

#include <metal_stdlib>
using namespace metal;

// KNP3 v4 trainer, float32 NCHW. A single threadgroup owns a 32 x 8 tile.
// Keep both the halo and horizontal pass local. Each lane loads at most
// three pixels. Padding is zero, including on the odd-sized pyramid levels.
kernel void gaussian(device const float *x, device const float *tap, device float *out,
                     constant uint &w, constant uint &h,
                     uint3 block [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float src[16*40], mid[16*32];
    int x0 = int(block.x)*32, y0 = int(block.y)*8;
    uint base = block.z*w*h;
    for (uint j=lane; j<640; j+=256) {
        int col=x0+int(j%40)-4, row=y0+int(j/40)-4;
        src[j] = uint(col)<w && uint(row)<h ? x[base+uint(row)*w+uint(col)] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j=lane;j<512;j+=256) {
        float v=0;
        for(uint k=0;k<9;k++) v+=src[(j/32)*40+j%32+k]*tap[k];
        mid[j]=v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint col=x0+lane%32, row=y0+lane/32;
    if(col>=w || row>=h) return;
    float v=0;
    for(uint k=0;k<9;k++) v+=mid[lane+k*32]*tap[k];
    out[base+row*w+col]=v;
}

// Per-channel structural error, ringing, blur and contrast masking. Each SIMD
// group writes just eight sums. Recompute the maps in reverse instead of
// retaining a full-size autograd tape for every octave.
struct Local {
    float diff, ref, gain, denom, num, shape, ratio, inv, residual, added;
    float4 errors;
};
inline Local maps(float x,float ref,float mean,float var,float4 b) {
    Local m;
    m.diff=b.x-mean;
    m.ref=abs(ref-mean);
    m.gain=abs(x-b.x);
    m.denom=var+(b.y-b.x*b.x)+0.0009f;
    m.num=2.0f*(b.z-mean*b.x)+0.0009f;
    m.shape=1.0f-(1.0f-m.diff*m.diff)*m.num/m.denom;
    m.ratio=(1.0f+m.gain)/(1.0f+m.ref)-1.0f;
    m.inv=1.0f/(2.0f*max(var,0.0f)+0.0009f);
    m.residual=b.w-m.diff*m.diff;
    m.added=max(m.gain-m.ref,0.0f);
    float d=4*m.diff*m.diff+(max(m.residual,0.0f)+0.5f*m.added*m.added)*m.inv;
    m.errors=float4(max(m.shape,0.0f),max(m.ratio,0.0f),max(-m.ratio,0.0f),d);
    return m;
}
inline float4 moments(device const float *b,uint i,uint n){
    return float4(b[i],b[n+i],b[2*n+i],b[3*n+i]);
}
kernel void reduce_maps(device const float *x,device const float *ref,device const float *mean,
                        device const float *var,device const float *b,device float4 *partial,
                        constant uint &pixels,uint2 pos [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint i=pos.y*pixels+pos.x;
    float4 e=0;
    if(pos.x<pixels) e=maps(x[i],ref[i],mean[i],var[i],moments(b,i,3*pixels)).errors;
    float4 sum=simd_sum(e);
    e.w=min(e.w,25.0f);
    float4 fourth=simd_sum((e*e)*(e*e));
    if(!lane) {
        uint j=(pos.y*((pixels+31)/32)+pos.x/32)*2;
        partial[j]=sum; partial[j+1]=fourth;
    }
}
// The materialized and tiled paths use the same local derivative.
inline float4 map_gradient(Local m, float4 t, float x, float mean, float4 average,
                           float4 fourth, thread float &dx) {
    float4 e=m.errors;
    if(e.w>25.0f) e.w=0;
    float4 g=average+4*fourth*e*e*e;
    float ds=m.shape>=0 ? g.x : 0;
    float dr=(m.ratio>=0 ? g.y : 0)-(m.ratio<=0 ? g.z : 0);
    float dg=(dr/(1+m.ref)+g.w*m.inv*m.added)*sign(x-t.x);
    float dn=-ds*(1-m.diff*m.diff)/m.denom;
    float dv=-dn*m.num/m.denom;
    float de=m.residual>=0 ? g.w*m.inv : 0;
    dx=dg;
    return float4(2*m.diff*(ds*m.num/m.denom+4*g.w-de)-dg-2*(mean*dn+t.x*dv),
                  dv,2*dn,de);
}
kernel void backward_maps(device const float *x,device const float *ref,device const float *mean,
                          device const float *var,device const float *b,device const float4 *weights,
                          device float *gx,device float *gb,constant uint &pixels,
                          uint i [[thread_position_in_grid]]) {
    uint n=pixels*3, c=i/pixels;
    float4 t=moments(b,i,n);
    Local m=maps(x[i],ref[i],mean[i],var[i],t);
    float direct;
    float4 z=map_gradient(m,t,x[i],mean[i],weights[2*c],weights[2*c+1],direct);
    gx[i]=direct;
    gb[i]=z.x; gb[n+i]=z.y; gb[2*n+i]=z.z; gb[3*n+i]=z.w;
}

// One SIMD group per 32-pixel row. The 4-pixel halo is zero outside the
// image. Recompute the four statistics on the reverse pass, so no full
// blurred feature stack has to survive between forward and backward.
template<bool adjoint>
inline float4 tile_blur(device const float *x, device const float *ref,
                        device const float4 *gradient, device const float *tap,
                        uint w, uint h, uint3 block, uint lane,
                        threadgroup float4 *src, threadgroup float4 *mid) {
    for(uint j=lane; j<640; j+=256) {
        int col=int(block.x)*32+int(j%40)-4, row=int(block.y)*8+int(j/40)-4;
        float4 v=0;
        if(uint(col)<w && uint(row)<h) {
            uint i=(block.z*h+uint(row))*w+uint(col);
            if(adjoint) v=gradient[i];
            else {
                float a=x[i], b=ref[i];
                v=float4(a,a*a,b*a,(a-b)*(a-b));
            }
        }
        src[j]=v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=lane; j<512; j+=256) {
        float4 v=0;
        for(uint k=0;k<9;k++) v+=src[(j/32)*40+j%32+k]*tap[k];
        mid[j]=v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 v=0;
    for(uint k=0;k<9;k++) v+=mid[lane+k*32]*tap[k];
    return v;
}

kernel void tile_reduce(device const float *x, device const float *ref,
                        device const float *mean, device const float *var,
                        device const float *tap, device float4 *partial,
                        constant uint &w, constant uint &h,
                        uint3 block [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float4 src[640], mid[512];
    float4 t=tile_blur<false>(x,ref,nullptr,tap,w,h,block,lane,src,mid);
    uint col=block.x*32+lane%32, row=block.y*8+lane/32;
    uint i=(block.z*h+row)*w+col;
    float4 e=0;
    if(col<w && row<h) e=maps(x[i],ref[i],mean[i],var[i],t).errors;
    float4 sum=simd_sum(e);
    e.w=min(e.w,25.0f);
    float4 fourth=simd_sum((e*e)*(e*e));
    if(lane%32==0 && row<h) {
        uint j=((block.z*h+row)*((w+31)/32)+block.x)*2;
        partial[j]=sum; partial[j+1]=fourth;
    }
}

kernel void tile_gradient(device const float *x, device const float *ref,
                          device const float *mean, device const float *var,
                          device const float *tap, device const float4 *weights,
                          device float *dx, device float4 *db,
                          constant uint &w, constant uint &h,
                          uint3 block [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float4 src[640], mid[512];
    float4 t=tile_blur<false>(x,ref,nullptr,tap,w,h,block,lane,src,mid);
    uint col=block.x*32+lane%32, row=block.y*8+lane/32, c=block.z;
    if(col>=w || row>=h) return;
    uint i=(c*h+row)*w+col;
    float direct;
    db[i]=map_gradient(maps(x[i],ref[i],mean[i],var[i],t),t,x[i],mean[i],
                       weights[2*c],weights[2*c+1],direct);
    dx[i]=direct;
}

// The symmetric Gaussian is its own adjoint. Apply the chain rule while
// the four blurred gradients are still in registers.
kernel void tile_adjoint(device const float *x, device const float *ref,
                         device const float *tap, device const float4 *db,
                         device float *dx, constant uint &w, constant uint &h,
                         uint3 block [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float4 src[640], mid[512];
    float4 g=tile_blur<true>(x,ref,db,tap,w,h,block,lane,src,mid);
    uint col=block.x*32+lane%32, row=block.y*8+lane/32;
    if(col>=w || row>=h) return;
    uint i=(block.z*h+row)*w+col;
    dx[i]+=g.x+2*x[i]*g.y+ref[i]*g.z+2*(x[i]-ref[i])*g.w;
}

// Integrated Laplace mass. Recompute the three cheap exponentials in the
// adjoint rather than store nine plane-sized forward tensors.
struct Mass {
    float beta, step, edge, a, nearMass, rest;
};
inline Mass mass(float diff,float lb,float lo) {
    Mass m;
    m.beta=precise::exp(-clamp(lb,lo,4.0f));
    m.step=precise::exp(-m.beta);
    m.edge=0.69314718056f-precise::log(1-m.step);
    m.a=abs(diff);
    m.nearMass=precise::exp((min(0.5f,m.a)-0.5f)*m.beta);
    m.rest=0.5f*(m.nearMass+m.step/m.nearMass);
    return m;
}
kernel void bits(device const float *y,device const float *mu,device const float *lb,
                 device float *out,constant float &lo,uint i [[thread_position_in_grid]]){
    Mass m=mass(y[i]-mu[i],lb[i],lo);
    out[i]=1.44269504089f*(m.a<0.5f ? -precise::log(max(1-m.rest,1e-7f)) : m.edge+(m.a-0.5f)*m.beta);
}
kernel void backward_bits(device const float *y,device const float *mu,device const float *lb,
                          device const float *lat,device const float *g,device float *dm,
                          device float *dl,device float *dt,constant float &lo,
                          uint i [[thread_position_in_grid]]){
    float d=y[i]-mu[i];
    Mass m=mass(d,lb[i],lo);
    float slope=m.beta*1.44269504089f,ratio=0.5f*slope/max(1-m.rest,1e-7f);
    float pull=2*ratio*(m.nearMass-m.rest);
    float grad=m.a<0.5f ? ratio*m.rest-m.a*pull : slope*(m.step/(1-m.step)+0.5f-m.a);
    dm[i]=-g[i]*sign(d)*(m.a<0.5f ? pull : slope);
    dl[i]=((lb[i]<=lo && grad>0) || (lb[i]>=4 && grad<0)) ? 0 : g[i]*grad;
    float v=lat[i]-mu[i],u=min(abs(v),1.0f)*m.beta,z=precise::exp(-u);
    dt[i]=g[i]*1.44269504089f*sign(v)*(m.edge+u+precise::log(max(1-0.5f*(z+m.step/z),1e-7f)));
}

// Exact detail-plane RDOQ for the v1 10 -> 8 -> 8 -> 2 probability network.
// One lane goes from the replicated neighbourhood to the coded bit cost.
// No feature maps, hidden units or rounded network outputs go to device memory.
inline float soft6(float r) {
    float q=min(r*512,8191.0f);
    return floor((256*q+0.5f)/(2048+q))/64;
}
inline float act7(float z) {
    float q=floor(128*z+0.5f);
    return floor((q*clamp(q+384,0.0f,768.0f)+384.5f)*(1.0f/768))/128;
}
kernel void detail(device const float *s, device const float *f, device const float *q,
                   constant float *a, device const float *signs, device const float *tails,
                   device int *symbols, device float *bits,
                   constant uint &w, constant uint &h, constant uint &p,
                   constant int &gain, constant int &bias, constant int &minScale,
                   uint i [[thread_position_in_grid]]) {
    uint n=w*h, x=i%w, y=i/w;
    uint l=i-uint(x>0), r=i+uint(x+1<w), u=uint(y>0)*w, d=uint(y+1<h)*w;
    device const float *ll=s+3*n;
    float c[10]={};
    for(uint j=0;j<3;j++) c[j]=floor(f[j*n+i]*64+0.5f)/64;
    c[3]=soft6(0.5f*abs(ll[l]-ll[r]));
    c[4]=soft6(0.5f*abs(ll[i-u]-ll[i+d]));
    c[5]=soft6(0.25f*(abs(ll[i]-ll[l])+abs(ll[i]-ll[r])+abs(ll[i]-ll[i-u])+abs(ll[i]-ll[i+d])));
    for(uint j=0;j+p+1<3;j++) {
        device const float *v=s+(p+j+1)*n;
        float diag=abs(v[l-u])+abs(v[l+d])+abs(v[r-u])+abs(v[r+d]);
        float axis=abs(v[l])+abs(v[r])+abs(v[i-u])+abs(v[i+d]);
        c[6+2*j]=soft6(abs(v[i]));
        c[7+2*j]=soft6(0.375f*diag+0.5f*axis);
    }
    // Packed row-major weights: W1[10,10], b1[10], W2[8,8], b2[8], out[8,2].
    float z[10];
    for(uint j=0;j<10;j++) {
        float v=a[100+j];
        for(uint k=0;k<10;k++) v+=c[k]*a[k*10+j];
        z[j]=j<8 ? act7(v) : v;
    }
    float2 raw=float2(z[8],z[9]);
    for(uint j=0;j<8;j++) {
        float v=a[174+j];
        for(uint k=0;k<8;k++) v+=z[k]*a[110+k*8+j];
        raw+=(z[j]+act7(v))*float2(a[182+2*j],a[183+2*j]);
    }
    int mu=(int(raw.x*32768)*gain+32768)>>16;
    int mi=(mu+16)>>5, offset=mu-mi*32+16;
    int scale=clamp(((int(raw.y*32768)+bias*1024+2048)>>12)+26,0,58);
    symbols[i]=mi; symbols[i+n]=offset; symbols[i+2*n]=scale;
    int e=int(q[i])-mi;
    bits[i]=signs[(scale*32+offset)*3+clamp(e,-1,1)+1]+tails[max(scale,minScale)*32768+min(abs(e),32767)];
}
