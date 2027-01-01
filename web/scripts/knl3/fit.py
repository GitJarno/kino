"""Fit image-local KNL3 entropy predictors on canonical RGBA8.

All tensors are CPU-only. Every coded sample remains exact. Error and rate
estimates from this script are diagnostic. Wire bytes and two independent
decoders, with visible-channel checks, determine actual results.
"""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
# 0..15 exact, then 8 representative magnitudes per doubling.
MAG = np.array([next(q for q in range(48) if x < (q + 1 if q < 16 else (q % 8 + 9) * 2 ** (q // 8 - 1)))
                for x in range(256)], dtype=np.int32)
LUT = np.array([0,21,37,52,64,75,85,93,102,109,115,122,128,134,139,144,151,159,167,174,181,188,193,199,207,216,224,233,239,246,253,258,266,276,285,293,301,308,313,319,328,338,347,355,362,370,376,382],dtype=np.int32)[MAG]

def d8(x):
    return ((x + 128) & 255) - 128

def loc(p,dy,dx):
    a = np.pad(p, ((3,0),(3,3)),constant_values=0)
    return a[3+dy:3+dy+p.shape[0],3+dx:3+dx+p.shape[1]]

def context(p):
    l, t, nw, ne = loc(p,0,-1), loc(p,-1,0), loc(p,-1,-1), loc(p,-1,1)
    med = np.minimum(np.minimum(l,t),nw)+np.maximum(np.maximum(l,t),nw)-nw
    return d8(p-med),med,l,t,nw,ne

def planes(rgba,preserve=False):
    r,g,b,a=np.moveaxis(rgba.astype(np.int32),-1,0)
    visible = np.ones_like(a,dtype=bool) if preserve else a!=0
    gray = not (np.any(r[visible]!=g[visible]) or np.any(g[visible]!=b[visible]))
    opaque = np.all(a==255)
    flags=int(opaque)+2*int(gray)+4*int(preserve and not opaque)
    dr=d8(r-g);db=d8(b-g)
    return flags, [a,*[np.where(visible,p,0) for p in (g,dr+128,db+128)]]

def phase_steps(cols,flags):
    # Estimate a single dominant spatial frequency on each axis. This
    # requires only the given RGBA samples. Every phase increment travels
    # with the file, so no decoder floating-point operations are needed.
    size=65536
    start=size//8
    score=np.zeros((2,size//2+1-start),dtype=np.float64)
    for ch in range(flags&1,2 if flags&2 else 4):
        p=cols[ch]
        e,m,l,t,nw,ne=context(p)
        measures=[e,p-l,p-t,p+nw-l-t,p+loc(p,0,-2)-2*l,p+loc(p,-2,0)-2*t]
        for a in measures:
            mag=np.log2(1+np.abs(a))
            for axis in (0,1):
                line=mag.mean(axis=axis)
                spectrum=np.abs(np.fft.rfft(line-line.mean(),n=size)[start:])**2
                score[axis]+=spectrum/max(spectrum.mean(),1e-10)
    return [int(np.argmax(row))+start for row in score]

def features(cols,ch,flags,phase):
    p=cols[ch]; e,m,l,t,nw,ne=context(p)
    ll=loc(p,0,-2);tt=loc(p,-2,0)
    L,T,D,N = loc(e,0,-1),loc(e,-1,0),loc(e,-1,-1),loc(e,-1,1)
    f=[l-nw,t-nw,ne-t,l-ll,t-tt,L,
       T,D,N,l+t-nw-m,l-m,t-m,
       ne-m,ll-m,tt-m,ne-loc(p,-2,1),loc(p,-1,2)-ne,nw-l+ll-loc(p,-1,-2),
       nw-t+tt-loc(p,-2,-1),ll-loc(p,0,-3),tt-loc(p,-3,0),loc(e,0,-2),loc(e,-2,0),loc(e,-1,2),
       loc(e,-2,1)]
    for c in range(ch-1,0,-1):
        q=cols[c]
        E,M,U,V,NW,NE=context(q)
        f += [E,q-U,q-V,q-NW,q-NE,loc(E,0,-1),
              loc(E,-1,0),loc(E,0,1)]
    if ch>1:
        bound=cols[1]+m-128
        f += [bound,255-bound]
    # Orient the residual and every signed feature together.
    reverse=(l+t<2*nw) if ch==1 else (l<t)
    turn=np.where(reverse,-1,1).astype(np.int32)
    e=d8(e*turn)
    extra=[abs(m-128),np.minimum(m,255-m),abs(L)+abs(T)+abs(D)+abs(N)]
    if ch>1:
        y=cols[1];extra.extend((abs(y-128),np.minimum(y,255-y)))
    if ch and not (flags&1):
        a=cols[0]
        extra.extend((a,255-a))
    selected = (cols[0]!=0) if ch and not(flags&4) else np.ones_like(p,dtype=bool)
    # Fill a single row-major matrix. Its float32 values represent
    # integers no larger than 382, followed by exact scaling by 2^-6.
    g=len(f)
    direction=turn[selected]
    x=np.empty((len(direction),2*g+len(extra)+4),dtype=np.float32)
    for i,d in enumerate(f):
        v=d[selected]
        level=LUT[np.minimum(255,abs(v))]
        x[:,i]=level*np.sign(v)*direction
        x[:,g+i]=level
    for i,d in enumerate(extra):
        x[:,2*g+i]=LUT[np.minimum(255,d[selected])]
    # The last four inputs are triangle waves. The decoder combines
    # their signed first-layer weights before entering the pixel loop.
    h,w=p.shape
    column=2*g+len(extra)
    for axis,step in zip((np.arange(w,dtype='i4')[None,:],np.arange(h,dtype='i4')[:,None]),phase):
        for offset in (0,8):
            level=np.abs((((axis*step)>>11)+offset)%32-16)
            x[:,column]=np.broadcast_to(level*16,p.shape)[selected]
            column+=1
    x*=1/64.
    return torch.from_numpy(x),torch.tensor(e[selected],dtype=torch.float32),g

class Network(nn.Module):
    def __init__(self,width):
        h1,h2=16,16
        super().__init__()
        self.fc0=nn.Linear(width,h1)
        self.fc1=nn.Linear(h1,h2)
        self.fc2=nn.Linear(h2,2)
    def forward(self,x):
        a=F.leaky_relu(self.fc0(x),.125)
        b=F.leaky_relu(self.fc1(a),.125)
        pred=self.fc2(b)
        v=pred[:,0].clamp(-12.,12.)
        mu=v*(1+v.abs())
        scale=torch.exp(pred[:,1].clamp(-4.,6.))
        return mu,scale

def nll(y,mu,scale):
    d=y-mu;v=1/scale
    p=torch.sigmoid((d+.5)*v)-torch.sigmoid((d-.5)*v)
    b=torch.sigmoid((d+.5)*(.2*v))-torch.sigmoid((d-.5)*(.2*v))
    return -torch.log2(0.95*p+0.05*b+1e-8).mean()

def est(y,q,rates):
    center=(q+4)//8
    frac=q-8*center
    residual=d8((y.astype(np.int32)-center)*np.where(frac<0,-1,1))
    z=np.where(residual<0,-residual*2-1,residual*2)
    extra=np.maximum(0,np.floor(np.log2(np.maximum(1,z))).astype(np.int32)-2)
    token=extra*4+(z>>extra)
    rate=np.clip(rates+14,0,31)
    key=rate*5+abs(frac)
    freq=np.bincount(key*28+token,minlength=160*28).reshape(-1,28)
    n=freq.sum(axis=-1,keepdims=True)
    b=-np.sum(freq*np.log2(np.maximum(freq,1)/np.maximum(n,1)))+extra.sum()
    return float(b/len(y))

def blob(data,dtype):
    a=np.asarray(data)
    if a.size and (not np.isfinite(a).all() or np.min(a)<np.iinfo(dtype).min or np.max(a)>np.iinfo(dtype).max):
        raise ValueError(f"{dtype} range violation {np.min(a)}..{np.max(a)}")
    return a.astype(dtype).tobytes()

def final_layer(weights,bias):
    # Keep rounded values in float64 until after validation. If a row
    # exceeds the decoder's dot-product bounds, shrink both its weights
    # and its bias. Half a unit per term covers nearest rounding. The
    # encoder recomputes probabilities from these transmitted parameters.
    if not (np.isfinite(weights).all() and np.isfinite(bias).all()):
        raise ValueError("nonfinite final layer")
    w,b=np.rint(weights),np.rint(bias)
    for i in range(len(b)):
        if np.abs(w[i]).sum()<=32767 and abs(b[i])<=1e9:
            continue
        scale=min(1.,(32767-len(w[i])/2)/max(1.,np.abs(weights[i]).sum()),1e9/max(1.,abs(bias[i])))
        w[i]=np.rint(weights[i]*scale)
        b[i]=np.rint(bias[i]*scale)
    if np.max(abs(w).sum(axis=1))>32767 or np.max(abs(b))>1e9:
        raise ValueError("final guard")
    return w,b

def quantize(net,x,g,verbose=False):
    # Per-hidden-neuron scaling folds into the following layer. The biggest
    # actual hidden activation is kept far from int16 wrap on these pixels.
    W0,B0,W1,B1,W2,B2=[p.detach().numpy().astype('f8') for p in net.parameters()]
    with torch.no_grad():
        a=net.fc0(x)
        b=net.fc1(F.leaky_relu(a,.125))
        cap0=28000/np.maximum(a.abs().amax(dim=0).numpy(),.1)
        cap1=28000/np.maximum(b.abs().amax(dim=0).numpy(),.1)
    sc0=np.minimum(np.minimum(127*4/np.maximum(abs(W0).max(axis=1),.01),cap0),31000/np.maximum(abs(B0),.01))
    w0=np.rint(W0*sc0[:,None]/4)
    b0=np.rint(B0*sc0)
    sc1=np.minimum(127/np.maximum(abs(W1/sc0).max(axis=1)*256,.01),cap1)
    sc1=np.minimum(sc1,2e9/np.maximum(abs(B1)*256,.01))
    w1=np.rint(W1*sc1[:,None]/sc0*256)
    b1=np.rint(B1*sc1*256)
    sc2=np.array([1<<18,(1<<18)/math.log(2)])
    w2,b2=final_layer(W2*sc2[:,None]/sc1,B2*sc2)
    if verbose:print("ch",g,"scale",sc0.min(),sc1.min(),"weights",abs(w0).max(),abs(w1).max(),abs(w2).max(),flush=True)
    payload=b''.join((blob(w0.T,'i1'),blob(b0,'<i2'),blob(w1,'i1'),blob(b1,'<i4'),blob(w2,'<i2'),blob(b2,'<i4')))
    return payload

def fit_predictor(x,y,steps):
    net=Network(x.shape[1])
    # The six dense tensors use identical AdamW settings. Give them views
    # of one CPU vector, so every moment update runs once per step.
    params=list(net.parameters())
    weights=torch.nn.utils.parameters_to_vector(params).detach()
    torch.nn.utils.vector_to_parameters(weights,params)
    m=torch.zeros_like(weights)
    v=torch.zeros_like(weights)
    lr=.012
    for i in range(steps):
        sample=torch.randint(len(y),(1024,))
        loss=nll(torch.index_select(y,0,sample),*net(torch.index_select(x,0,sample)))
        for p in params:
            p.grad=None
        loss.backward()
        grad=torch.cat([p.grad.view(-1) for p in params])
        # Preserve the order of the single-tensor AdamW operations and the
        # recursive cosine schedule. Reassociation changes fitted models.
        step=i+1
        weights.mul_(1-lr*.01)
        m.lerp_(grad,1-.9)
        v.mul_(.999).addcmul_(grad,grad,value=1-.999)
        denom=(v.sqrt()/(1-.999**step)**.5).add_(1e-8)
        weights.addcdiv_(m,denom,value=-lr/(1-.9**step))
        lr=(1+math.cos(math.pi*step/steps))/(1+math.cos(math.pi*i/steps))*(lr-.00075)+.00075
    return net

def train(rgba,steps=16000,preserve=False,seed=0):
    if (rgba.dtype != np.uint8 or rgba.ndim != 3 or rgba.shape[2] != 4
            or not 1 <= rgba.shape[0] <= 8192 or not 1 <= rgba.shape[1] <= 8192
            or rgba.shape[0] * rgba.shape[1] > 8388608 or steps < 1):
        raise ValueError("invalid RGBA shape or training steps")
    flags,cols=planes(rgba,preserve)
    phase=phase_steps(cols,flags)
    product=bytearray(blob(phase,'<u2'));notes=[]
    for ch in range(flags&1,2 if flags&2 else 4):
        torch.manual_seed(seed)
        x,y,g=features(cols,ch,flags,phase)
        if not len(y):
            x=torch.zeros((1,x.shape[1]))
            y=torch.zeros((1,))
        net=fit_predictor(x,y,steps)
        with torch.no_grad():
            mu,scale=net(x)
            approx=nll(y,mu,scale).item()
            q=np.rint(mu.numpy()*8).astype('i4')
            r=np.rint(np.log2(scale.numpy())*4).astype('i4')
            bits=est(y.numpy(),q,r)
        if not math.isfinite(approx):raise ValueError("invalid fit")
        data=quantize(net,x,g)
        product.extend(data)
        notes.append(dict(ch=ch,features=x.shape[1],signed=g,count=len(y),nll=approx,ideal=bits,params=len(data)))
        del x,y
    return flags,product,notes


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Read raw RGBA8 from stdin. Write flags followed by model bytes.")
    parser.add_argument("width",type=int)
    parser.add_argument("height",type=int)
    parser.add_argument("--steps",type=int,default=16000)
    parser.add_argument("--preserve-hidden",action="store_true")
    args = parser.parse_args()
    if not (1 <= args.width <= 8192 and 1 <= args.height <= 8192 and args.width * args.height <= 8388608):
        raise ValueError("invalid RGBA dimensions")
    length = 4 * args.width * args.height
    data = sys.stdin.buffer.read(length + 1)
    if len(data) != length:
        raise ValueError("wrong raw RGBA length")
    src = np.frombuffer(data,dtype=np.uint8).reshape((args.height,args.width,4))
    flags,parameters,_ = train(src,steps=args.steps,preserve=args.preserve_hidden)
    sys.stdout.buffer.write(bytes([flags])+parameters)
