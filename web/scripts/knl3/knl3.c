// KNL3 fixed-memory SIMD predictor and integer entropy kernel. Instantiate
// once per image. The loader owns framing, Adler-32 and final RGBA storage.
#include <wasm_simd128.h>
#include <stdint.h>
#define H1 16
#define H2 16
#define A (H1/8)
#define B (H2/8)
#define IN (8+16*8192)
#define OUT (8*8192)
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
static u8 input[IN];
static union { u8 bytes[OUT]; uint16_t words[OUT/2]; } output;
static u8 pixel[4][4][WIDTH+6];
static i8 error[4][4][WIDTH+6];
static u8 quant[1025];
static const uint16_t log64[48]={0,21,37,52,64,75,85,93,102,109,115,122,128,134,139,144,151,159,167,174,181,188,193,199,207,216,224,233,239,246,253,258,266,276,285,293,301,308,313,319,328,338,347,355,362,370,376,382};
typedef struct {
    int16_t table[FN][SLOTS][H1];
    V firstBias[A], phase[2][32][A], middle[H1/2][H2/4], middleBias[H2/4], last[2][B];
    int lastBias[2];
} Model;
static Model net[4];
static int w,h,flags,y,dx,dy;
#ifndef ENCODER
static u32 *map[CONTEXTS];
static u32 ans[M][G];
#endif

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
    w=width; h=height; flags=mode;
    // The low bit in a slot selects the sign. XOR with the current
    // orientation implements reflection without recomputing magnitudes.
    for(int i=-512;i<=512;i++){
        int n=min(255,mag(i));
        int b=31-__builtin_clz(n|1);
        quant[i+512]=2*(n<16?n:8*b-24+((n<<3)>>b))+(i<0);
    }
    if(size<24)return 0;
    dx=half(20);dy=half(22);
    unsigned p=24;
    for(int c=first();c<end();c++){
        Model *m=&net[c];
        int s=ns(c),n=s+ne(c);
        unsigned len=(s+n+6)*H1+H2*(H1+8)+8;
        if(p+len>size)return 0;
        const i8 *q=(const i8*)input+p;
        for(int i=0;i<n;i++){
            for(int j=0;j<SLOTS;j++){
                int u=j;
                int level=log64[u>>1],dir=1-2*(u&1);
                int16_t v[H1];
                for(int k=0;k<H1;k++){
                    int a=q[(s+i)*H1+k]+(i<s?q[i*H1+k]*dir:0);
                    v[k]=(a*level+8)>>4;
                }
                for(int k=0;k<H1;k++)m->table[i][j][k]=v[k];
            }
        }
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
            m->lastBias[j]=(int)u;
        }
    }
#ifndef ENCODER
    if(p+CONTEXTS>size)return 0;
    for(int i=0;i<CONTEXTS;i++) {
        if(input[p]>=count)return 0;
        map[i]=ans[input[p++]];
    }
    for(unsigned i=0;i<count;i++) {
        if(p+4>size)return 0;
        u32 used=word(p); p+=4;
        if(!used||used>=1u<<28)return 0;
        unsigned offset=0;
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
            u32 value=(t<<25)|(f<<12)|offset;
            for(unsigned k=0;k<f;k++)ans[i][offset+k]=value;
            offset+=f;
        }
    }
#endif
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
static inline int predict(Model *m,V *hidden,int *flip,int *center) {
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
    int a=m->lastBias[0]+wasm_i32x4_extract_lane(f,0)+wasm_i32x4_extract_lane(f,1);
    int b=m->lastBias[1]+wasm_i32x4_extract_lane(f,2)+wasm_i32x4_extract_lane(f,3);
    int v=(a+512)>>10;
    int r=max(0,min(31,((b+32768)>>16)+14));
    int k=min(3072,mag(v));
    int q=min(1016,(k*(k+256)+4096)>>13);
    if(v<0)q=-q;
    int p=(q+4)>>3,frac=q-8*p;
    *flip=frac<0?-1:1;
    *center=p;
    return 5*r+mag(frac);
}

unsigned group(unsigned size) {
    if(!w||y>=h||size>IN)return 0;
    unsigned rows=min(8192/w,h-y), pixels=w*rows;
#ifdef ENCODER
    if(size!=4*pixels)return 0;
    unsigned pos=0;
#else
    if(size<8||size>8+4*pixels*(end()-first())||word(0)!=size||(size&1))return 0;
    u32 s=word(4); unsigned pos=8;
    if(s<65536)return 0;
#endif
    for(unsigned line=0;line<rows;line++,y++){
        int now=y&3,prior=(y+3)&3,old=(y+2)&3,far=(y+1)&3;
        for(int ch=first();ch<end();ch++){
            Model *m=&net[ch];
            u8 *p=pixel[ch][now],*up=pixel[ch][prior],*uu=pixel[ch][old];
            i8 *e=error[ch][now],*above=error[ch][prior];
            V rowBias[A];
            for(int j=0;j<A;j++)rowBias[j]=wasm_i16x8_add(m->firstBias[j],m->phase[1][((y*dy)>>11)&31][j]);
            // The ring has three zero-padded predecessor columns. The
            // previous color plane is complete, including the east sample.
            for(int x=3;x<w+3;x++){
                int l=p[x-1],t=up[x],nw=up[x-1],ne=up[x+1],ll=p[x-2],tt=uu[x];
                int med=min(l,min(t,nw))+max(l,max(t,nw))-nw;
                if(ch&&!(flags&5)&&!pixel[0][now][x]){
                    p[x]=0;e[x]=centered(-med);continue;
                }
                int L=e[x-1],T=above[x],D=above[x-1],N=above[x+1];
                int reverse=ch==1?l+t<2*nw:l<t;
                const u8 *lookup=quant;
                int turn=1-2*reverse;
                // Two independent sums shorten the dependency chain.
                // Each i16 addition wraps, so they can be combined last.
                V h0[A],h1[A];
                for(int j=0;j<A;j++){h0[j]=wasm_i16x8_add(rowBias[j],m->phase[0][(((x-3)*dx)>>11)&31][j]);h1[j]=wasm_i16x8_splat(0);}
#define ADD(index,value) do { \
  int delta=(value)+512; \
  int16_t *unit=m->table[index][(lookup[delta]^reverse)]; \
  for(int j=0;j<A;j++)h0[j]=wasm_i16x8_add(h0[j],wasm_v128_load(unit+8*j)); \
} while(0)
#define ADD1(index,value) do { \
  int delta=(value)+512; \
  int16_t *unit=m->table[index][(lookup[delta]^reverse)]; \
  for(int j=0;j<A;j++)h1[j]=wasm_i16x8_add(h1[j],wasm_v128_load(unit+8*j)); \
} while(0)
                ADD(0,l-nw);ADD1(1,t-nw);ADD(2,ne-t);ADD1(3,l-ll);
                ADD(4,t-tt);ADD1(5,L);ADD(6,T);ADD1(7,D);
                ADD(8,N);ADD1(9,l+t-nw-med);ADD(10,l-med);ADD1(11,t-med);
                ADD(12,ne-med);ADD1(13,ll-med);ADD(14,tt-med);ADD1(15,ne-uu[x+1]);
                ADD(16,up[x+2]-ne);ADD1(17,nw-l+ll-up[x-2]);ADD(18,nw-t+tt-uu[x-1]);ADD1(19,ll-p[x-3]);
                ADD(20,tt-pixel[ch][far][x]);ADD1(21,e[x-2]);ADD(22,error[ch][old][x]);ADD1(23,above[x+2]);
                ADD(24,error[ch][old][x+1]);
                int n=25;
                if(ch>1){
                    int c=ch-1;
                    u8 *r=pixel[c][now],*u=pixel[c][prior];
                    int v=r[x];
                    ADD(25,error[c][now][x]);ADD(26,v-r[x-1]);ADD(27,v-u[x]);
                    ADD(28,v-u[x-1]);ADD(29,v-u[x+1]);ADD(30,error[c][now][x-1]);
                    ADD(31,error[c][prior][x]);ADD(32,error[c][now][x+1]);
                    n=33;
                }
                if(ch>2){
                    int c=ch-2;
                    u8 *r=pixel[c][now],*u=pixel[c][prior];
                    int v=r[x];
                    ADD(33,error[c][now][x]);ADD(34,v-r[x-1]);ADD(35,v-u[x]);
                    ADD(36,v-u[x-1]);ADD(37,v-u[x+1]);ADD(38,error[c][now][x-1]);
                    ADD(39,error[c][prior][x]);ADD(40,error[c][now][x+1]);
                    n=41;
                }
                if(ch>1) {
                    int bound=pixel[1][now][x]+med-128;
                    ADD(n++,bound);ADD(n++,255-bound);
                }
                ADD(n++,mag(med-128));ADD(n++,min(med,255-med));
                ADD(n++,mag(L)+mag(T)+mag(D)+mag(N));
                if(ch>1) {
                    int z=pixel[1][now][x]; ADD(n++,mag(z-128));ADD(n++,min(z,255-z));
                }
                if(ch&&!(flags&1)){
                    int a=pixel[0][now][x]; ADD(n++,a);ADD(n++,255-a);
                }
                for(int j=0;j<A;j++)h0[j]=wasm_i16x8_add(h0[j],h1[j]);
                int flip,center;
                unsigned ctx=predict(m,h0,&flip,&center);
#undef ADD
#undef ADD1
#ifdef ENCODER
                u8 *q=input+4*(line*w+x-3);
                int r=centered(q[0]-q[1]), b=centered(q[2]-q[1]);
                int sample=ch==0?q[3]:ch==1?q[1]:ch==2?r+128:b+128;
                int delta=centered((turn*(sample-med)-center)*flip);
                int z=delta<0?-2*delta-1:2*delta;
                output.words[pos++]=(ctx<<8)|z;
#else
                u32 code=map[ctx][s&4095];
                s=((code>>12)&8191)*(s>>12)+(s&4095)-(code&4095);
                if(s<65536) {
                    if(pos+2>size)return 0;
                    s=(s<<16)|half(pos); pos+=2;
                }
                u32 z=code>>25;
                if(z>=8){
                    unsigned bits=(z>>2)-1;
                    z=(((z&3)|4)<<bits)+(s&((1u<<bits)-1));
                    s>>=bits;
                    if(s<65536){
                        if(pos+2>size)return 0;
                        s=(s<<16)|half(pos);pos+=2;
                    }
                }
                int sample=(u8)(med+turn*(center+flip*((int)(z>>1)^-(int)(z&1))));
#endif
                p[x]=sample;e[x]=centered(sample-med);
            }
        }
#ifndef ENCODER
        for(int x=3;x<w+3;x++){
            u8 *q=output.bytes+4*(line*w+x-3);
            int a=flags&1?255:pixel[0][now][x];
            int r=flags&2?0:pixel[2][now][x]-128,b=flags&2?0:pixel[3][now][x]-128;
            int g=pixel[1][now][x];
            int mask=a||(flags&4)?255:0;
            q[0]=(g+r)&mask;q[1]=g&mask;q[2]=(g+b)&mask;q[3]=a;
        }
#endif
    }
#ifdef ENCODER
    return pos;
#else
    return pos==size&&s==65536?pixels*4:0;
#endif
}
