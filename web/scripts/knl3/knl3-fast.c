// KNL3 fixed-memory SIMD predictor and integer entropy kernel. Instantiate
// once per image. The loader owns framing, Adler-32 and final RGBA storage.
#include <wasm_simd128.h>
#include <stdint.h>
#define H1 16
#define H2 16
#define A (H1/8)
#define B (H2/8)
#define IN (8+16*8192)
#ifdef KNL4_OPAQUE
#define CHANNELS 3
#define BLUE 0
#define OUT (4*8192)
#else
#define CHANNELS 4
#define BLUE 3
#define OUT (8*8192)
#endif
#define WIDTH 8192
#define M 96
#define CONTEXTS 160
#define SLOTS 96
#define G 4096
#define FN 50
typedef uint8_t u8;
typedef int8_t i8;
typedef uint32_t u32;
typedef v128_t V;
// Group reads may speculatively fetch the next little-endian word.
// group() clears it when it lies exactly beyond the declared input.
static u8 input[IN+2];
static union { u32 rgba[OUT/4]; u8 bytes[OUT]; } output;
struct Track {u8 pixel; i8 error; u8 magnitude;};
// Opaque streams have no alpha. Reuse its slot for blue so both
// existing guide planes keep their original indices (green 1, red 2).
static inline int slot(int ch) {return ch==3?BLUE:ch;}
static struct Track row[CHANNELS][4][WIDTH+6];
static u8 quant[1025];
static const uint16_t log64[48]={0,21,37,52,64,75,85,93,102,109,115,122,128,134,139,144,151,159,167,174,181,188,193,199,207,216,224,233,239,246,253,258,266,276,285,293,301,308,313,319,328,338,347,355,362,370,376,382};
typedef struct {
    V middle[H1/2][H2/4], middleBias[H2/4], last[2][B];
    int lastBias[2];
    V firstBias[A], phase[2][32][A];
    V rough[513][A], near[256][A], guide[256][A];
#ifndef KNL4_OPAQUE
    V alpha[256][A];
#endif
    _Alignas(128) V table[FN][SLOTS+4][A];
} Model;
typedef u32 Estimate;
static Estimate estimates[2][6145];
static Model net[CHANNELS];
// KNL4 admits only opaque RGB bands. Its dedicated reader can
// discard alpha and grayscale paths without narrowing general KNL3.
#ifdef KNL4_OPAQUE
static int w,h,y,dx,dy;
static const int flags=1;
#else
static int w,h,flags,y,dx,dy;
#endif
static u32 *map[CONTEXTS];
// The high eight bits select a page. A table with at most
// 28 symbols can have at most 27 pages containing an interior boundary.
static u32 ans[M][256+27*16];

u8 *buf(void) {return input;}
u8 *out(void) {return output.bytes;}

static inline unsigned half(unsigned p) {
    return input[p]|(input[p+1]<<8);
}
static inline u32 word(unsigned p) {
    return half(p)|((u32)half(p+2)<<16);
}
static inline int min(int a,int b) {return a<b?a:b;}
static inline int max(int a,int b) {return a>b?a:b;}
static inline int mag(int x) {return x<0?-x:x;}
static inline int centered(int x) {return (int)(u8)(x+128)-128;}
static inline int first(void) {return flags&1;}
static inline int end(void) {return flags&2?2:4;}
static inline int ns(int ch) {
    return 25+8*max(0,ch-1)+2*(ch>1);
}
static inline int ne(int ch) {
    return 3+2*(ch>1)+2*(ch>0 && !(flags&1));
}

__attribute__((minsize)) int init(int width,int height,int mode,unsigned size,unsigned count) {
    if(w||width<1||width>WIDTH||height<1||height>WIDTH||width*height>8388608||
       mode<0||mode>=8||(mode&5)==5||size>IN||size<20||count<1||count>M)return 0;
#ifdef KNL4_OPAQUE
    if(mode!=flags)return 0;
    w=width; h=height;
#else
    w=width; h=height; flags=mode;
#endif
    // The low bit in a slot selects the sign. XOR with the current
    // orientation implements reflection without recomputing magnitudes.
    for(int i=-512;i<=512;i++){
        int n=min(255,mag(i));
        int b=31-__builtin_clz(n|1);
        quant[i+512]=2*(n<16?n:8*b-24+((n<<3)>>b))+(i<0);
    }
    // Fuse center rounding, residual reflection and orientation. Low byte
    // is the five-way context suffix. Bits 8..15 hold an offset modulo
    // 256. The sign bit expands to the mask for conditional negation.
    for(int v=-3072;v<=3072;v++) {
        int k=mag(v),q=min(1016,(k*(k+256)+4096)>>13);
        if(v<0)q=-q;
        int p=(q+4)>>3,frac=q-8*p;
        for(int r=0;r<2;r++) {
            int mask=-((frac<0)^r);
            estimates[r][v+3072]=((u32)mask<<31)|((u8)((1-2*r)*p-mask)<<8)|mag(frac);
        }
    }
    if(size<24)return 0;
    dx=half(20);dy=half(22);
    unsigned p=24;
    for(int c=first();c<end();c++){
        Model *m=&net[slot(c)];
        int s=ns(c),n=s+ne(c);
        unsigned len=(s+n+6)*H1+H2*(H1+8)+8;
        if(p+len>size)return 0;
        const i8 *q=(const i8*)input+p;
        // Expand each signed feature into 48 two-sign bins. First-layer
        // vector additions wrap identically in every accumulation order.
        // Reserve 25..32 for the green guide, 33..40 for red minus
        // green, and 41..42 for the two bounds in either chroma plane.
        for(int i=0;i<n;i++){
            for(int j=0;j<SLOTS;j++){
                int u=j;
                int level=log64[u>>1],dir=1-2*(u&1);
                int16_t v[H1];
                for(int k=0;k<H1;k++){
                    int a=q[(s+i)*H1+k]+(i<s?q[i*H1+k]*dir:0);
                    v[k]=(a*level+8)>>4;
                }
                int feature=c==3&&i>=25&&i<41 ? (i<33?i+8:i-8) : (c==2&&i>=33?i+8:i);
                for(int k=0;k<A;k++)m->table[feature][j][k]=wasm_v128_load(v+8*k);
            }
        }
        int ms=c==2?s+8:s;
#ifndef KNL4_OPAQUE
        int mn=c==2?n+8:n;
#endif
        // Magnitude-only terms need no current-pixel orientation.
        // Precompute paired terms once and cache the roughness curve.
#define LOOK(index,raw,rev) m->table[index][quant[(raw)+512]^(rev)][j]
        for(int x=0;x<256;x++)for(int j=0;j<A;j++) {
            int k=mag(x-128),l=min(x,255-x);
            m->near[x][j]=wasm_i16x8_add(LOOK(ms,k,0),LOOK(ms+1,l,0));
            if(c>1)m->guide[x][j]=wasm_i16x8_add(LOOK(ms+3,k,0),LOOK(ms+4,l,0));
#ifndef KNL4_OPAQUE
            if(c&&!(flags&1))m->alpha[x][j]=wasm_i16x8_add(LOOK(mn-2,x,0),LOOK(mn-1,255-x,0));
#endif
        }
        for(int x=0;x<=512;x++)for(int j=0;j<A;j++)m->rough[x][j]=LOOK(ms+2,x,0);
#undef LOOK
        // Each phase has two basis functions. Fold them into one SIMD
        // lookup per axis without changing the model or rounding rules.
        for(int axis=0;axis<2;axis++)for(int i=0;i<32;i++) {
            int16_t v[H1];
            for(int j=0;j<H1;j++){
                int k=(s+n+2*axis)*H1+j;
                v[j]=q[k]*mag(i-16)+q[k+H1]*mag(((i+8)&31)-16);
            }
            for(int j=0;j<A;j++)m->phase[axis][i][j]=wasm_v128_load(v+8*j);
        }
        p+=(s+n+4)*H1;
        for(int j=0;j<A;j++,p+=16)m->firstBias[j]=wasm_v128_load(input+p);
        // Rearrange W1 once into diagonals of two-coefficient blocks.
        for(int j=0;j<H1;j+=2){
            for(int k=0;k<H2;k+=4){
                int16_t v[8];
                for(int r=0;r<4;r++)for(int z=0;z<2;z++)v[2*r+z]=(i8)input[p+H1*(k+((r+j/2)&3))+(j&~7)+2*r+z];
                m->middle[j/2][k/4]=wasm_v128_load(v);
            }
        }
        p+=H1*H2;
        for(int j=0;j<H2/4;j++,p+=16)m->middleBias[j]=wasm_v128_load(input+p);
        for(int j=0;j<2;j++) {
            int sum=0;
            for(int k=0;k<H2;k++)sum+=mag((int16_t)half(p+2*k));
            if(sum>32767)return 0;
            for(int k=0;k<B;k++,p+=16)m->last[j][k]=wasm_v128_load(input+p);
        }
        for(int j=0;j<2;j++,p+=4) {
            u32 u=word(p);
            if(u+1000000000u>2000000000u)return 0;
            // Fold rounding and lookup-origin shifts into the bias.
            // 32767*32768 + 1e9 + 3146240 stays below INT32_MAX.
            m->lastBias[j]=(int)u+(j?32768+14*65536:512+3072*1024);
        }
    }
    if(p+CONTEXTS>size)return 0;
    for(int i=0;i<CONTEXTS;i++) {
        if(input[p]>=count)return 0;
        map[i]=ans[input[p++]];
    }
    for(unsigned i=0;i<count;i++) {
        if(p+4>size)return 0;
        u32 used=word(p); p+=4;
        if(!used||used>=1u<<28)return 0;
        unsigned offset=0,extra=256;
        while(used) {
            unsigned t=__builtin_ctz(used);
            used&=used-1;
            unsigned f=G-offset;
            if(used){
                if(p>=size)return 0;
                f=input[p++];
                if(f>=128){
                    if(p>=size||!input[p])return 0;
                    f=(f&127)+128u*input[p++];
                }
                f++;
                if(f>=G-offset)return 0;
            }
            // Direct symbols become signed residuals in [-4,3]. Larger
            // symbols stay positive and retain their raw-bit width.
            u32 val=t<8?((t>>1)^-(t&1)):t;
            u32 value=(val<<25)|(f<<12)|offset;
            unsigned limit=offset+f;
            while(offset<limit){
                u32 *page=&ans[i][offset>>4];
                if(!(offset&15)){
                    if(limit-offset>=16){
                        *page=value;
                        offset+=16;
                        continue;
                    }
                    *page=extra;
                    extra+=16;
                }
                do {
                    ans[i][*page+(offset&15)]=value;
                    offset++;
                } while((offset&15)&&offset<limit);
            }
        }
    }
    return p==size;
}

static inline V leaky(V x) {return wasm_i16x8_max(x,wasm_i16x8_shr(x,3));}
static inline V merge(V a,V b) {
    return wasm_i32x4_add(wasm_i32x4_shuffle(a,b,0,2,4,6),wasm_i32x4_shuffle(a,b,1,3,5,7));
}
static inline V dot(const V *a,const V *b,int n){
    V s=wasm_i32x4_dot_i16x8(a[0],b[0]);
    for(int j=1;j<n;j++)s=wasm_i32x4_add(s,wasm_i32x4_dot_i16x8(a[j],b[j]));
    return s;
}
// Bias and per-row weight limits keep each final dot product below 2^31.
static inline int predict(Model *m,V *hidden,int *xorMask,int *offset,int reverse) {
    V second[B];
    for(int j=0;j<A;j++)hidden[j]=leaky(hidden[j]);
    // Pairwise dots on four cyclic diagonals of W1 produce four
    // output units. Rotate each partial sum back to canonical order.
    // Addition is modulo 2^32, including the hidden-layer bias.
    V accum[H2/4];
    for(int j=0;j<H2/4;j++)accum[j]=m->middleBias[j];
    for(int k=0;k<4;k++){
        for(int j=0;j<H2/4;j++){
            V z=wasm_i32x4_dot_i16x8(hidden[0],m->middle[k][j]);
            for(int i=1;i<A;i++)z=wasm_i32x4_add(z,wasm_i32x4_dot_i16x8(hidden[i],m->middle[k+i*4][j]));
            if(k==1)z=wasm_i32x4_shuffle(z,z,3,0,1,2);
            if(k==2)z=wasm_i32x4_shuffle(z,z,2,3,0,1);
            if(k==3)z=wasm_i32x4_shuffle(z,z,1,2,3,0);
            accum[j]=wasm_i32x4_add(accum[j],z);
        }
    }
    for(int j=0;j<H2;j+=8)second[j/8]=leaky(wasm_i16x8_narrow_i32x4(wasm_i32x4_shr(accum[j/4],8),wasm_i32x4_shr(accum[j/4+1],8)));
    V f=merge(dot(second,m->last[0],B),dot(second,m->last[1],B));
    f=wasm_i32x4_add(f,wasm_i32x4_shuffle(f,f,1,0,3,2));
    int a=m->lastBias[0]+wasm_i32x4_extract_lane(f,0);
    int b=m->lastBias[1]+wasm_i32x4_extract_lane(f,2);
    int index=a>>10;
    int r=max(0,min(31,b>>16));
    Estimate z=estimates[reverse][max(0,min(6144,index))];
    *offset=(u8)(z>>8);
    *xorMask=(int)z>>31;
    return 5*r+(z&255);
}

__attribute__((noinline))
static int plane(Model *__restrict m,int ch,int now,int prior,int old,int far,unsigned size,unsigned *__restrict position,u32 *__restrict state) {
    u32 s=*state;
    unsigned pos=*position;
    int index=slot(ch);
    struct Track *p=row[index][now],*up=row[index][prior],*uu=row[index][old];
    V rowBias[A];
    for(int j=0;j<A;j++)rowBias[j]=wasm_i16x8_add(m->firstBias[j],m->phase[1][((y*dy)>>11)&31][j]);
    // The ring has three zero-padded predecessor columns. The
    // previous color plane is complete, including the east sample.
    for(int x=3;x<w+3;x++){
        int l=p[x-1].pixel,t=up[x].pixel,nw=up[x-1].pixel,ne=up[x+1].pixel,ll=p[x-2].pixel,tt=uu[x].pixel;
        int med=l+t-min(max(l,t),max(min(l,t),nw));
        if(ch&&!(flags&5)&&!row[0][now][x].pixel){
            p[x].pixel=0;p[x].error=centered(-med);p[x].magnitude=mag(p[x].error);continue;
        }
        int L=p[x-1].error,T=up[x].error,D=up[x-1].error,N=up[x+1].error;
        int reverse=l<(ch==1?2*nw-t:t);
        const u8 *lookup=quant;
        // Two independent sums shorten the dependency chain.
        // Each i16 addition wraps, so they can be combined last.
        V h0[A],h1[A];
        for(int j=0;j<A;j++){h0[j]=wasm_i16x8_add(rowBias[j],m->phase[0][(((x-3)*dx)>>11)&31][j]);h1[j]=wasm_i16x8_splat(0);}
#define ADD(index,value) do { \
  int delta=(value)+512; \
  const V *unit=m->table[index][(lookup[delta]^reverse)]; \
  for(int j=0;j<A;j++)h0[j]=wasm_i16x8_add(h0[j],unit[j]); \
} while(0)
#define ADD1(index,value) do { \
  int delta=(value)+512; \
  const V *unit=m->table[index][(lookup[delta]^reverse)]; \
  for(int j=0;j<A;j++)h1[j]=wasm_i16x8_add(h1[j],unit[j]); \
} while(0)
        ADD(0,l-nw);
        ADD1(5,L);
        ADD1(9,l+t-nw-med);
        ADD(10,l-med);
        ADD1(11,t-med);
        ADD(12,ne-med);
        ADD1(13,ll-med);
        ADD(14,tt-med);
        ADD1(17,nw-l+ll-up[x-2].pixel);
        ADD1(3,l-ll);
        ADD1(19,ll-p[x-3].pixel);
        ADD1(21,p[x-2].error);
        ADD1(1,t-nw);
        ADD(2,ne-t);
        ADD(4,t-tt);
        ADD(6,T);
        ADD1(7,D);
        ADD(8,N);
        ADD1(15,ne-uu[x+1].pixel);
        ADD(16,up[x+2].pixel-ne);
        ADD(18,nw-t+tt-uu[x-1].pixel);
        ADD(20,tt-row[index][far][x].pixel);
        ADD(22,row[index][old][x].error);
        ADD1(23,up[x+2].error);
        ADD(24,row[index][old][x+1].error);
        if(ch>1){
            int c=1;
            struct Track *r=row[c][now],*u=row[c][prior];
            int v=r[x].pixel;
            ADD1(25,row[c][now][x].error);
            ADD(26,v-r[x-1].pixel);
            ADD1(27,v-u[x].pixel);
            ADD(28,v-u[x-1].pixel);
            ADD1(29,v-u[x+1].pixel);
            ADD(30,row[c][now][x-1].error);
            ADD1(31,row[c][prior][x].error);
            ADD(32,row[c][now][x+1].error);
        }
        if(ch>2){
            int c=2;
            struct Track *r=row[c][now],*u=row[c][prior];
            int v=r[x].pixel;
            ADD1(33,row[c][now][x].error);
            ADD(34,v-r[x-1].pixel);
            ADD1(35,v-u[x].pixel);
            ADD(36,v-u[x-1].pixel);
            ADD1(37,v-u[x+1].pixel);
            ADD(38,row[c][now][x-1].error);
            ADD1(39,row[c][prior][x].error);
            ADD(40,row[c][now][x+1].error);
        }
        if(ch>1) {
            int bound=row[1][now][x].pixel+med-128;
            ADD(41,bound);
            ADD1(42,255-bound);
        }
        for(int j=0;j<A;j++){
            h0[j]=wasm_i16x8_add(h0[j],m->near[med][j]);
            h1[j]=wasm_i16x8_add(h1[j],m->rough[p[x-1].magnitude+up[x].magnitude+up[x-1].magnitude+up[x+1].magnitude][j]);
            if(ch>1)h0[j]=wasm_i16x8_add(h0[j],m->guide[row[1][now][x].pixel][j]);
#ifndef KNL4_OPAQUE
            if(ch&&!(flags&1))h1[j]=wasm_i16x8_add(h1[j],m->alpha[row[0][now][x].pixel][j]);
#endif
        }
        for(int j=0;j<A;j++)h0[j]=wasm_i16x8_add(h0[j],h1[j]);
        int xorMask,offset;
        unsigned ctx=predict(m,h0,&xorMask,&offset,reverse);
#undef ADD
#undef ADD1
        u32 *table=map[ctx];
        u32 code=table[(s>>4)&255];
        // Real codes have positive frequencies and are at least 4096.
        if(code<4096)code=table[code+(s&15)];
        s=((code>>12)&8191)*(s>>12)+(s&4095)-(code&4095);
        unsigned take=s<65536;
        u32 next=(s<<16)|half(pos);
        s=take?next:s;
        pos+=2*take;
        if(pos>size)return 0;
        int delta=(int32_t)code>>25;
        if(delta>3){
            unsigned z=(unsigned)delta;
            unsigned bits=(z>>2)-1;
            z=(((z&3)|4)<<bits)+(s&((1u<<bits)-1));
            s>>=bits;
            if(s<65536){
                if(pos+2>size)return 0;
                s=(s<<16)|half(pos);pos+=2;
            }
            delta=(int)(z>>1)^-(int)(z&1);
        }
        int sample=(u8)(med+offset+(delta^xorMask));
        p[x].pixel=sample;
        p[x].error=centered(sample-med);
        p[x].magnitude=mag(p[x].error);
    }
    *state=s;
    *position=pos;
    return 1;
}

__attribute__((minsize)) unsigned group(unsigned size) {
    if(!w||y>=h||size>IN)return 0;
    unsigned rows=min(8192/w,h-y), pixels=w*rows;
    if(size<8||word(0)!=size||(size&1))return 0;
    // A speculative read at pos == size is bounded. An attempted use
    // of that word still fails the position check in plane().
    input[size]=input[size+1]=0;
    u32 s=word(4); unsigned pos=8;
    if(s<65536)return 0;
    for(unsigned line=0;line<rows;line++,y++){
        int now=y&3,prior=(y+3)&3,old=(y+2)&3,far=(y+1)&3;
        for(int ch=first();ch<end();ch++){
            if(!plane(&net[slot(ch)],ch,now,prior,old,far,size,&pos,&s))return 0;
        }
        for(int x=3;x<w+3;x++){
            int a=flags&1?255:row[0][now][x].pixel;
            int r=flags&2?0:row[2][now][x].pixel-128,b=flags&2?0:row[BLUE][now][x].pixel-128;
            int g=row[1][now][x].pixel;
            int mask=a||(flags&4)?255:0;
            output.rgba[line*w+x-3]=((g+r)&mask)|((g&mask)<<8)|(((g+b)&mask)<<16)|((u32)a<<24);
        }
    }
    return pos==size&&s==65536?pixels*4:0;
}
