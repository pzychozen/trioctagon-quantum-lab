"""Isolated representation/arithmetic candidates; accepted source is never edited."""
import os,sys,hashlib,math,struct,json
from pathlib import Path
from fractions import Fraction as Q
import numpy as np
import mpmath as mp
ROOT=Path(__file__).resolve().parent
NATIVE_SHA='ed1af486a2de5176057d49a795bf32f83705f91507a7f108402623a095d535c4'
assert hashlib.sha256((ROOT/'source/native_dynamics.py').read_bytes()).hexdigest()==NATIVE_SHA
sys.path.insert(0,str(ROOT/'source'));sys.dont_write_bytecode=True
import native_dynamics as native
DEFAULT=native.DynamicsConfig(.1,1/60,1/300,(1.,1.,1.))
LINEAR=native.DynamicsConfig(0.,.25,1/300,(1.,1.,1.))
FORMATS=['cart16','cart32','fixed16','block16','polar12_20','polar16_16','polar20_12']

class RangeError(ValueError):pass

def polar_value(radius,code,bits):
    """Integer turns; exact cardinal decoding prevents artificial axis residuals."""
    L=1<<bits;code=int(code)%L
    if code==0:return complex(radius,0)
    if code==L//4:return complex(0,radius)
    if code==L//2:return complex(-radius,0)
    if code==3*L//4:return complex(0,-radius)
    angle=2*math.pi*code/L
    return radius*complex(math.cos(angle),math.sin(angle))

def pack(z,fmt):
    z=np.asarray(z,complex);xy=np.column_stack((z.real,z.imag))
    if fmt in ('cart16','cart32','cart64'):
        dtype={'cart16':'<f2','cart32':'<f4','cart64':'<f8'}[fmt]
        with np.errstate(over='ignore'):a=xy.astype(dtype)
        if not np.all(np.isfinite(a)):raise RangeError('Floating overflow')
        return a.tobytes()
    if fmt=='fixed16':
        a=np.rint(xy*16384)
        if np.any(a < -32768) or np.any(a>32767):raise RangeError('Fixed Cartesian range [-2,2)')
        return a.astype('<i2').tobytes()
    if fmt=='block16':
        vmax=float(np.max(abs(xy)));exponent=math.ceil(math.log2(vmax)) if vmax else 0
        scale=2.**(exponent-14);a=np.rint(xy/scale)
        if not -128<=exponent<=127 or np.any(abs(a)>32767):raise RangeError('Block exponent')
        return struct.pack('b',exponent)+a.astype('<i2').tobytes()
    if fmt.startswith('polar'):
        rb,pb=map(int,fmt[5:].split('_'));words=[];scale=2.**(rb-7);mid=1<<(rb-1)
        for v in z:
            if v==0:words.append(0);continue  # zero sentinel has no phase record
            q=int(np.rint(math.log2(abs(v))*scale))
            if not -mid<q<mid:raise RangeError('Nonzero log-radius outside (-64,64) exponent grid')
            phase=int(np.rint((math.atan2(v.imag,v.real)%(2*math.pi))*(1<<pb)/(2*math.pi)))%(1<<pb)
            words.append(((q+mid)<<pb)|phase)
        return np.array(words,dtype='<u4').tobytes()
    raise ValueError(fmt)

def unpack(data,fmt,n):
    if fmt in ('cart16','cart32','cart64'):
        xy=np.frombuffer(data,dtype={'cart16':'<f2','cart32':'<f4','cart64':'<f8'}[fmt]).astype(float).reshape(n,2)
        return xy[:,0]+1j*xy[:,1]
    if fmt in ('fixed16','block16'):
        if fmt=='fixed16':scale=1/16384;offset=0
        else:scale=2.**(struct.unpack('b',data[:1])[0]-14);offset=1
        xy=np.frombuffer(data[offset:],dtype='<i2').astype(float).reshape(n,2)*scale
        return xy[:,0]+1j*xy[:,1]
    rb,pb=map(int,fmt[5:].split('_'));mid=1<<(rb-1);scale=2.**(rb-7);out=[]
    for word in np.frombuffer(data,dtype='<u4'):
        word=int(word);rword=word>>pb;phase=word&((1<<pb)-1)
        if rword==0:
            if phase!=0:raise RangeError('Noncanonical zero packet')
            out.append(0j)
        else:out.append(polar_value(2.**((rword-mid)/scale),phase,pb))
    return np.array(out)

def codec(z,fmt):
    data=pack(z,fmt);out=unpack(data,fmt,len(z))
    return out,{'bytes':len(data),'nonzero_to_zero':int(np.sum((np.asarray(z)!=0)&(out==0))),
                'zero_to_nonzero':int(np.sum((np.asarray(z)==0)&(out!=0)))}

def mp_list(z):return [v if isinstance(v,(mp.mpc,mp.mpf)) else mp.mpc(float(v.real),float(v.imag)) for v in z]
def mp_pre(z,c):
    z=mp_list(z);e,g=mp.mpf(c.eps),mp.mpf(c.g);n=len(z)
    return [z[i]+e*z[i]*(mp.mpf(c.k[i%3])-abs(z[i])**2)+g*(z[(i-1)%n]+z[(i+1)%n]-2*z[i]) for i in range(n)]
def mp_sync(w,c,indices=None):
    w=mp_list(w);n=len(w);u=[v/abs(v) if v else mp.mpc(1) for v in w];l=mp.mpf(c.phase_strength)
    ids=range(n) if indices is None else indices
    return {i:w[i]*mp.exp(1j*l*(mp.im((u[(i-1)%n]*mp.conj(u[i]))**3)+mp.im((u[(i+1)%n]*mp.conj(u[i]))**3))) for i in ids}
def mp_step(z,c):
    out=mp_sync(mp_pre(z,c),c);return [out[i] for i in range(len(z))]
def reference(z,c=DEFAULT,dps=90):
    with mp.workdps(dps):return np.array([complex(v) for v in mp_step(z,c)])
def reference_pre(z,c=DEFAULT):
    with mp.workdps(90):return np.array([complex(v) for v in mp_pre(z,c)])

def consistent_pre(z,c):
    z=np.asarray(z,complex);k=np.resize(c.k,len(z))
    coupling=(np.roll(z,1)+np.roll(z,-1))-2*z
    return (z+c.eps*z*(k-abs(z)**2))+c.g*coupling
def fsum_pre(z,c):
    z=np.asarray(z,complex);out=[]
    for i in range(len(z)):
        terms=[z[i],c.eps*z[i]*(c.k[i%3]-abs(z[i])**2),c.g*z[(i-1)%len(z)],c.g*z[(i+1)%len(z)],-2*c.g*z[i]]
        out.append(complex(math.fsum(t.real for t in terms),math.fsum(t.imag for t in terms)))
    return np.array(out)

def exact_pre_component(z,c,i):
    """Exact rational polynomial for the supplied binary64 inputs/parameters."""
    n=len(z);x,y=Q(float(z[i].real)),Q(float(z[i].imag));e,g=Q(c.eps),Q(c.g)
    alpha=1+e*(Q(c.k[i%3])-x*x-y*y)-2*g
    return (alpha*x+g*(Q(float(z[(i-1)%n].real))+Q(float(z[(i+1)%n].real))),
            alpha*y+g*(Q(float(z[(i-1)%n].imag))+Q(float(z[(i+1)%n].imag))))

def adaptive(z,c=DEFAULT,phase_budget=1e-8):
    z=np.asarray(z,complex);n=len(z);w=consistent_pre(z,c)
    scale=abs(z)+abs(c.eps)*abs(z)*(np.resize(np.abs(c.k),n)+abs(z)**2)+abs(c.g)*(abs(np.roll(z,1))+abs(np.roll(z,-1))+2*abs(z))
    # Conservative heuristic scale, not an interval-certified floating-error bound.
    uncertainty=64*np.finfo(float).eps*scale
    risk=np.divide(uncertainty,abs(w),out=np.zeros(n),where=abs(w)>0)
    risk[(w==0)&(scale>0)]=np.inf
    selected=np.flatnonzero(risk>phase_budget).tolist()
    affected=sorted({j for i in selected for j in ((i-1)%n,i,(i+1)%n)})
    out=native.phase_sync(w,c.phase_strength);exact_zero=[]
    if not selected:
        return out,{'selected_prestages':[],'high_precision_outputs':[],'exact_zero_confirmed':[],
            'phase_budget':phase_budget,'max_predicted_relative_uncertainty':float(np.max(risk))}
    with mp.workdps(90):
        mixed=mp_list(w)
        for i in selected:
            xr,xi=exact_pre_component(z,c,i)
            mixed[i]=mp.mpc(mp.mpf(xr.numerator)/xr.denominator,mp.mpf(xi.numerator)/xi.denominator)
            if xr==0 and xi==0:exact_zero.append(i)
        for i,value in mp_sync(mixed,c,affected).items():out[i]=complex(value)
    return out,{'selected_prestages':selected,'high_precision_outputs':affected,'exact_zero_confirmed':exact_zero,
      'phase_budget':phase_budget,'max_predicted_relative_uncertainty':float(np.max(risk)) if np.all(np.isfinite(risk)) else None}

def input_bound(z,v,c):
    d=abs(z-v);R=np.maximum(abs(z),abs(v));alpha=1+c.eps*np.resize(c.k,len(z))-2*c.g
    return (abs(alpha)+3*abs(c.eps)*R**2)*d+abs(c.g)*(np.roll(d,1)+np.roll(d,-1))
def propagated_bound(z,v,c):
    B=input_bound(z,v,c);w=reference_pre(z,c);q=reference_pre(v,c);n=len(z);angle=[];regular=[]
    for i in range(n):
        if w[i]==q[i]==0:angle.append(0.);regular.append(True)
        elif abs(q[i])>B[i]:angle.append(float(np.arcsin(min(1.,B[i]/abs(q[i])))));regular.append(True)
        else:angle.append(math.pi);regular.append(False)
    d=np.array(angle);kick=abs(c.phase_strength)*(np.minimum(2,3*(d+np.roll(d,1)))+np.minimum(2,3*(d+np.roll(d,-1))))
    out=B+abs(q)*np.minimum(2,kick)
    return out,{'prestage_bounds':B.tolist(),'phase_bounds':angle,'regular_disk_qualified':regular,
                'min_reference_prestage':float(np.min(abs(w))),'minimum_candidate_margin':float(np.min(abs(q)-B))}

def make_fixtures():
    rng=np.random.default_rng(20261207);out=[]
    for i in range(8):
        z=rng.uniform(.7,1.2,3)*np.exp(1j*rng.uniform(-.3,.3,3));out.append((f'regular_{i}','regular',z,DEFAULT))
    for i,power in enumerate([4,8,12,14,18,22]):
        for j,phi in enumerate([.431,np.pi/6,np.pi/3,np.pi/2]):
            z=np.array([10.**-power*np.exp(1j*phi),1,-1]);out.append((f'small_{i}_direction_{j}','small',z,DEFAULT))
    for i,z in enumerate([[0,1,-1],[0,0,0],[0,np.exp(.431j),-np.exp(.431j)]]):
        out.append((f'zero_{i}','zero',np.array(z,complex),DEFAULT))
    for i,phi in enumerate([0.,.431,np.pi/4]):
        z=np.array([1,-.5,-1.5])*np.exp(1j*phi);out.append((f'cancellation_{i}','cancellation',z,LINEAR))
    for i,phi in enumerate([np.pi-1e-9,-np.pi+1e-9]):
        out.append((f'wrap_{i}','wrap',np.array([np.exp(1j*phi),.9,1.1]),DEFAULT))
    return out

def fixtures():
    path=ROOT/'FIXTURES.json'
    if not path.exists():return make_fixtures()
    data=json.loads(path.read_text());out=[]
    for row in data['cases']:
        z=np.array([complex(float.fromhex(a),float.fromhex(b)) for a,b in row['hex_components']])
        c=DEFAULT if row['config']=='default' else LINEAR
        out.append((row['id'],row['group'],z,c))
    return out
