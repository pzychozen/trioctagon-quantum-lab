"""Isolated numerical arrangements; no accepted source edits."""
import sys,math,json,hashlib,importlib.util
from pathlib import Path
import numpy as np
import mpmath as mp
ROOT=Path(__file__).resolve().parent
path=ROOT/'authority/accepted_precision/precision.py'
assert hashlib.sha256(path.read_bytes()).hexdigest()=='440de6be9bb16ad92ea41ab153700596fb2fa09eecb7aa41d7c213df46814a91'
assert hashlib.sha256((path.parent/'FIXTURES.json').read_bytes()).hexdigest()=='b4cb8b3c9c12e1073fe373e2a5e532ab7cf7be2a5ac71883dddd36d39c33ad2e'
spec=importlib.util.spec_from_file_location('accepted_precision',path)
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
native=old.native;DEFAULT=old.DEFAULT;LINEAR=old.LINEAR

def reference(z,c=DEFAULT,dps=110):
    """Exact polynomial prestage for binary inputs, including exact zeros."""
    with mp.workdps(dps):
        w=[]
        for i in range(len(z)):
            x,y=old.exact_pre_component(z,c,i)
            w.append(mp.mpc(mp.mpf(x.numerator)/x.denominator,mp.mpf(y.numerator)/y.denominator))
        result=old.mp_sync(w,c)
        return np.array([complex(result[i]) for i in range(len(z))])

def high_step(z,c):
    """Persistent high-precision polynomial without sqrt-then-square."""
    z=old.mp_list(z);e,g=mp.mpf(c.eps),mp.mpf(c.g);n=len(z)
    w=[(1+e*(mp.mpf(c.k[i%3])-z[i].real**2-z[i].imag**2)-2*g)*z[i]+g*(z[(i-1)%n]+z[(i+1)%n]) for i in range(n)]
    result=old.mp_sync(w,c);return [result[i] for i in range(n)]

def orient(x,y,quadrant):
    return (complex(x,y),complex(-y,x),complex(-x,-y),complex(y,-x))[quadrant]

def symmetric_value(radius,code,bits,canonical=False,dps=100):
    """Integer-octant identities, never proximity snapping."""
    N=1<<bits;Q=N//4;q,r=divmod(int(code)%N,Q);fold=min(r,Q-r)
    if fold==0:x,y=radius,0.
    elif canonical:
        with mp.workdps(dps):
            rr=mp.mpf(radius)
            if fold==Q//2:x=y=float(rr/mp.sqrt(2))
            else:
                angle=2*mp.pi*fold/N;x=float(rr*mp.cos(angle));y=float(rr*mp.sin(angle))
    elif fold==Q//2:x=y=radius*math.sqrt(.5)
    else:
        angle=2*math.pi*fold/N;x=radius*math.cos(angle);y=radius*math.sin(angle)
    if r>Q//2:x,y=y,x
    return orient(x,y,q)

def decode(data,fmt,canonical=False,dps=100):
    rb,pb=map(int,fmt[5:].split('_'));mid=1<<(rb-1);scale=1<<(rb-7)
    cache={};out=[]
    for word in np.frombuffer(data,dtype='<u4'):
        word=int(word);rc=word>>pb;k=word%2**pb
        if rc==0:
            if k:raise ValueError('Invalid zero sentinel')
            out.append(0j);continue
        Q=(1<<pb)//4;q,r=divmod(k,Q);fold=min(r,Q-r);key=(rc,fold)
        if key not in cache:
            if canonical:
                with mp.workdps(dps):
                    radius=mp.power(2,mp.mpf(rc-mid)/scale)
                    # Evaluate radius times trig before a single binary64 coordinate conversion.
                    cache[key]=symmetric_value(radius,fold,pb,True,dps)
            else:cache[key]=symmetric_value(2.**((rc-mid)/scale),fold,pb)
        v=cache[key];x,y=v.real,v.imag
        if r>Q//2:x,y=y,x
        out.append(orient(x,y,q))
    return np.array(out)

def grouped_pre(z,c):
    z=np.asarray(z,complex);out=[];n=len(z)
    for i in range(n):
        neighbor=z[(i-1)%n]+z[(i+1)%n]
        terms=[z[i],c.eps*z[i]*(c.k[i%3]-abs(z[i])**2),-2*c.g*z[i],c.g*neighbor]
        out.append(complex(math.fsum(float(t.real) for t in terms),math.fsum(float(t.imag) for t in terms)))
    return np.array(out)

def coefficient_pre(z,c):
    z=np.asarray(z,complex);r2=z.real*z.real+z.imag*z.imag
    alpha=(1+c.eps*(np.resize(c.k,len(z))-r2))-2*c.g
    return alpha*z+c.g*(np.roll(z,1)+np.roll(z,-1))

def pair_product(a,b):
    """Dekker product residual. Used only in bounded normal-arithmetic fixtures."""
    a=float(a);b=float(b);prod=a*b
    split=134217729.
    ca=split*a;ah=ca-(ca-a);al=a-ah
    cb=split*b;bh=cb-(cb-b);bl=b-bh
    residual=((ah*bh-prod)+ah*bl+al*bh)+al*bl
    return prod,residual

def compensated_coupling_pre(z,c):
    z=np.asarray(z,complex);out=[];n=len(z)
    for i in range(n):
        onsite=c.eps*z[i]*(c.k[i%3]-abs(z[i])**2)
        values=[]
        for component in ('real','imag'):
            terms=[float(getattr(z[i],component)),float(getattr(onsite,component))]
            for coef,j in [(c.g,(i-1)%n),(c.g,(i+1)%n),(-2*c.g,i)]:
                terms.extend(pair_product(coef,float(getattr(z[j],component))))
            values.append(math.fsum(terms))
        out.append(complex(*values))
    return np.array(out)

# Outward binary64 intervals for the real polynomial only; no transcendental promises.
def down(x):return math.nextafter(float(x),-math.inf)
def up(x):return math.nextafter(float(x),math.inf)
def point(x):return (float(x),float(x))
def add(a,b):
    if a==(0.,0.):return b
    if b==(0.,0.):return a
    if a[0]==a[1] and b[0]==b[1] and a[0]==-b[0]:return (0.,0.)
    return down(a[0]+b[0]),up(a[1]+b[1])
def neg(a):return -a[1],-a[0]
def sub(a,b):return add(a,neg(b))
def mul(a,b):
    if a==(0.,0.) or b==(0.,0.):return (0.,0.)
    if a==(1.,1.):return b
    if b==(1.,1.):return a
    vals=[x*y for x in a for y in b]
    if not all(math.isfinite(t) for t in vals):return (-math.inf,math.inf)
    return down(min(vals)),up(max(vals))

def prestage_intervals(z,c):
    z=np.asarray(z,complex);n=len(z);out=[];e,g=point(c.eps),point(c.g)
    for i in range(n):
        x,y=point(z[i].real),point(z[i].imag)
        rr=add(mul(x,x),mul(y,y))
        coefficient=sub(add(point(1),mul(e,sub(point(c.k[i%3]),rr))),mul(point(2),g))
        pair=[]
        for comp,t in [('real',x),('imag',y)]:
            neighbors=add(point(getattr(z[(i-1)%n],comp)),point(getattr(z[(i+1)%n],comp)))
            pair.append(add(mul(coefficient,t),mul(g,neighbors)))
        out.append(pair)
    return out

def filter_components(z,c,w,phase_budget=1e-10,absolute_budget=1e-13):
    intervals=prestage_intervals(z,c);selected=[];bounds=[];phase=[]
    for i,(xi,yi) in enumerate(intervals):
        dx=up(max(abs(float(w[i].real)-xi[0]),abs(float(w[i].real)-xi[1])))
        dy=up(max(abs(float(w[i].imag)-yi[0]),abs(float(w[i].imag)-yi[1])))
        if xi==(w[i].real,w[i].real) and yi==(w[i].imag,w[i].imag):B=0.
        else:B=up(dx+dy)
        L=max(abs(float(w[i].real)),abs(float(w[i].imag)))
        if B==0:d=0.
        elif L>0 and B<=L/2:d=up(up(2*B)/L)
        else:d=math.inf
        if B>absolute_budget or d>phase_budget:selected.append(i)
        bounds.append(B);phase.append(d if math.isfinite(d) else None)
    return selected,{'prestage_error_bounds':bounds,'phase_error_bounds':phase,'intervals':intervals,
       'phase_budget':phase_budget,'absolute_budget':absolute_budget}

def factored_phase(w,strength):
    """Same harmonic-three map, retaining w instead of reconstructing its phase."""
    w=np.asarray(w,complex)
    if strength==0:return w.copy()
    radius=np.abs(w);u=np.ones(len(w),complex)
    np.divide(w,radius,out=u,where=radius!=0)
    left=np.roll(u,1)*u.conj();right=np.roll(u,-1)*u.conj()
    kick=strength*((left*left*left).imag+(right*right*right).imag)
    out=w*np.exp(1j*kick);out[w==0]=0j
    return out

def filtered(z,c=DEFAULT,factored=True):
    z=np.asarray(z,complex);w=grouped_pre(z,c);selected,meta=filter_components(z,c,w)
    out=factored_phase(w,c.phase_strength) if factored else native.phase_sync(w,c.phase_strength);n=len(z)
    affected=sorted({j for i in selected for j in [(i-1)%n,i,(i+1)%n]});zeros=[]
    if selected:
        with mp.workdps(110):
            mixed=old.mp_list(w)
            for i in selected:
                x,y=old.exact_pre_component(z,c,i)
                mixed[i]=mp.mpc(mp.mpf(x.numerator)/x.denominator,mp.mpf(y.numerator)/y.denominator)
                if x==y==0:zeros.append(i)
            for i,v in old.mp_sync(mixed,c,affected).items():out[i]=complex(v)
    return out,{**meta,'selected':selected,'affected_outputs':affected,'exact_zero_confirmed':zeros}

METHODS=['accepted','fsum','neighbor_first','grouped_fsum','coefficient','compensated_coupling','legacy_selective','filtered_pre_only','filtered']
def evaluate(method,z,c):
    if method=='accepted':return native.step_ring(z,c),{}
    if method=='fsum':return native.phase_sync(old.fsum_pre(z,c),c.phase_strength),{}
    if method=='neighbor_first':return native.phase_sync(old.consistent_pre(z,c),c.phase_strength),{}
    if method=='grouped_fsum':return native.phase_sync(grouped_pre(z,c),c.phase_strength),{}
    if method=='coefficient':return native.phase_sync(coefficient_pre(z,c),c.phase_strength),{}
    if method=='compensated_coupling':return native.phase_sync(compensated_coupling_pre(z,c),c.phase_strength),{}
    if method=='legacy_selective':return old.adaptive(z,c)
    if method=='filtered':return filtered(z,c)
    if method=='filtered_pre_only':return filtered(z,c,False)
    if method=='reference':return reference(z,c,110),{}
    raise ValueError(method)
