"""Small full-coordinate research backend. No kernels or live repositories used.

The control matrices are mathematical direct-control hypotheses. Noise is
piecewise constant in explicit model time and acts throughout every operation.
States are amplitude factors (physical, reference, mixture column), permitting
mixed and correlated gauge states without constructing large density matrices.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
from functools import lru_cache
import json
import numpy as np

TOL=2e-11
PAULI={'X':np.array([[0,1],[1,0]],complex),'Y':np.array([[0,-1j],[1j,0]]),'Z':np.diag([1.,-1.])}

def tensor(*items):
    out=np.array([[1.]],complex)
    for a in items:out=np.kron(out,a)
    return out

def apply(a,u,targets,n,d):
    """Apply a target-ordered operator, retaining all trailing reference axes."""
    targets=tuple(targets);rest=tuple(k for k in range(n) if k not in targets)
    z=a.reshape((d,)*n+a.shape[1:]);order=targets+rest+tuple(range(n,z.ndim))
    z=z.transpose(order);shape=z.shape
    z=(u@z.reshape(d**len(targets),-1)).reshape(shape)
    return z.transpose(np.argsort(order)).reshape(a.shape)

def embedded(u,targets,n,d):
    return apply(np.eye(d**n,dtype=complex),u,targets,n,d)

def propagator(h,dt):
    if not np.isfinite(dt) or dt<0:raise ValueError('duration must be finite and nonnegative')
    if not np.all(np.isfinite(h)) or np.max(abs(h-h.conj().T))>TOL:raise ValueError('Hamiltonian must be finite Hermitian')
    ev,v=np.linalg.eigh(h);return (v*np.exp(-1j*dt*ev))@v.conj().T

class Geometry:
    """Original width-one, 18-site geometry and exact QK19 basis convention."""
    def __init__(self):
        self.data=json.loads((Path(__file__).parent/'data/geometry.json').read_text())
        self.I=np.eye(18);self.G=self.I[:,self.data['rotation_image']];self.F=self.I[:,self.data['reflection_image']]
        G,F,I=self.G,self.F,self.I
        if not (np.array_equal(G@G@G,I) and np.array_equal(F@F,I) and np.array_equal(F@G@F,G.T)):raise ValueError('Invalid symmetry data')
        self.group=[np.linalg.matrix_power(G,k)@f for f in [I,F] for k in range(3)]
        remaining=set(range(18));orbits=[];rot=self.data['rotation_image']
        while remaining:
            a=min(remaining);o=[a,rot[a],rot[rot[a]]];orbits.append(o);remaining-=set(o)
        omega=np.exp(2j*np.pi/3);V=np.zeros((18,18),complex)
        for k,o in enumerate(orbits):V[o,k]=np.array([1,omega**2,omega])/np.sqrt(3);V[o,k+12]=1/np.sqrt(3)
        V[:,6:12]=F@V[:,:6];self.V=V;self.E=V[:,:12]
        self.P0=(I+G+G@G)/3;self.P=I-self.P0
        self.axes={'X':F.astype(complex),'Z':-1j*(G-G@G)/np.sqrt(3)}
        self.axes['Y']=-1j*self.axes['Z']@F
        self.contact=(np.eye(324)+np.kron(G,G)+np.kron(G@G,G@G))/3
        if np.max(abs(V.conj().T@V-I))>TOL:raise ValueError('Invalid encoding basis')
    def twirl(self,h):return sum(g@h@g.T for g in self.group)/6
    def invariant_noise(self,n,h):
        return all(np.max(abs(h@a-a@h))<TOL for j in range(n) for a in [embedded(self.G,(j,),n,18),embedded(self.F,(j,),n,18)])

@lru_cache(maxsize=1)
def geometry():return Geometry()

@dataclass
class State:
    amplitudes: np.ndarray
    qubits: int
    def __post_init__(self):
        self.amplitudes=np.array(self.amplitudes,dtype=complex,copy=True)
        if self.qubits not in (1,2,3):raise ValueError('prototype supports one to three shells')
        if self.amplitudes.ndim!=3 or self.amplitudes.shape[0]!=18**self.qubits or min(self.amplitudes.shape[1:])<1:raise ValueError('state shape must be (18**n, reference, rank)')
        if not np.all(np.isfinite(self.amplitudes)):raise ValueError('state must be finite')
        if abs(np.vdot(self.amplitudes,self.amplitudes).real-1)>TOL:raise ValueError('state must have unit total norm; no automatic renormalization')

def encode(coefficients,n):
    """Input axes (2**n,6**n,reference,rank), including arbitrary correlations."""
    if type(n) is not int or n not in (1,2,3):raise ValueError('one to three shells supported')
    c=np.asarray(coefficients,complex)
    if c.ndim!=4 or c.shape[:2]!=(2**n,6**n):raise ValueError('encoded coefficient shape is (2**n,6**n,reference,rank)')
    z=c.reshape((2,)*n+(6,)*n+c.shape[2:])
    order=tuple(j for i in range(n) for j in (i,n+i))+(2*n,2*n+1)
    z=z.transpose(order).reshape((12,)*n+c.shape[2:])
    for i in range(n):z=np.moveaxis(np.tensordot(geometry().E,z,axes=(1,i)),0,i)
    return State(z.reshape(18**n,*c.shape[2:]),n)

def factor(a,d):
    a=np.asarray(a,complex)
    if a.shape==(d,):
        if abs(np.vdot(a,a)-1)>TOL:raise ValueError('ket must be normalized')
        return a[:,None]
    if a.shape!=(d,d) or np.max(abs(a-a.conj().T))>TOL or abs(np.trace(a)-1)>TOL:raise ValueError('density matrix must be Hermitian with trace one')
    v,u=np.linalg.eigh(a)
    if min(v)<-TOL:raise ValueError('density matrix must be positive')
    keep=v>0;return u[:,keep]*np.sqrt(v[keep])

def initialize(logical,n,gauge=None):
    """Logical ket/density and arbitrary joint gauge ket/density, initially product."""
    if type(n) is not int or n not in (1,2,3):raise ValueError('one to three shells supported')
    l=factor(logical,2**n)
    if gauge is None:gauge=np.eye(6**n,dtype=complex)[:,0]
    a=factor(gauge,6**n);c=np.einsum('lr,gs->lgrs',l,a).reshape(2**n,6**n,1,-1)
    return encode(c,n)

def decode(state):
    """CPTP logical+erasure readout. No conditioning or normalization on survival."""
    n=state.qubits;a=state.amplitudes
    z=a
    for i in range(n):z=apply(z,geometry().V.conj().T,(i,),n,18)
    z=z.reshape(tuple(j for _ in range(n) for j in (3,6))+a.shape[1:])
    order=tuple(range(0,2*n,2))+(2*n,)+tuple(range(1,2*n,2))+(2*n+1,)
    z=z.transpose(order).reshape(3**n*a.shape[1],-1);rho=z@z.conj().T
    labels=np.array(list(np.ndindex(*(3,)*n)));patterns=np.repeat(labels==2,a.shape[1],axis=0)
    rho*=np.all(patterns[:,None,:]==patterns[None,:,:],axis=-1)
    code=np.flatnonzero(np.all(labels<2,axis=1));idx=(code[:,None]*a.shape[1]+np.arange(a.shape[1])).ravel()
    logical=rho[np.ix_(idx,idx)];trace=float(np.trace(rho).real);survival=float(np.trace(logical).real)
    probabilities=np.trace(logical.reshape(2**n,a.shape[1],2**n,a.shape[1]),axis1=1,axis2=3).diagonal().real
    return dict(logical=logical,with_erasure=rho,code_probability=survival,leakage=trace-survival,norm=trace,norm_defect=1-trace,probabilities=probabilities)

@dataclass(frozen=True)
class Operation:
    kind: str
    targets: tuple
    angle: float=0.
    duration: float=1.
    def validate(self,n):
        if self.kind not in ('X','Y','Z','entangle','dwell'):raise ValueError('unknown control')
        if not np.isfinite(self.angle) or not np.isfinite(self.duration) or self.duration<=0:raise ValueError('finite angle and positive duration required')
        count=0 if self.kind=='dwell' else 2 if self.kind=='entangle' else 1
        if len(self.targets)!=count or len(set(self.targets))!=count or any(type(t) is not int or not 0<=t<n for t in self.targets):raise ValueError('invalid targets')
        if self.kind=='dwell' and self.angle!=0:raise ValueError('dwell has no angle')

@dataclass
class Circuit:
    qubits: int
    operations: list
    name: str='circuit'
    def __post_init__(self):
        if self.qubits not in (1,2,3):raise ValueError('one to three qubits supported')
        self.operations=[Operation(o.kind,tuple(o.targets),float(o.angle),float(o.duration)) for o in self.operations]
        for o in self.operations:o.validate(self.qubits)
    def inverse(self):return Circuit(self.qubits,[Operation(o.kind,o.targets,-o.angle,o.duration) for o in self.operations[::-1]],self.name+'_inverse')
    def save(self,path):Path(path).write_text(json.dumps(dict(schema='qk20-circuit-v1',qubits=self.qubits,name=self.name,operations=[asdict(o) for o in self.operations]),indent=2)+'\n')
    @classmethod
    def load(cls,path):
        d=json.loads(Path(path).read_text())
        if d.get('schema')!='qk20-circuit-v1':raise ValueError('unsupported circuit schema')
        return cls(d['qubits'],[Operation(**o) for o in d['operations']],d.get('name','circuit'))
    def costs(self):return dict(primitive_operations=len(self.operations),control_action=sum(abs(o.angle)/(2 if o.kind in PAULI else 1) for o in self.operations),model_duration=sum(o.duration for o in self.operations),physical_amplitudes=18**self.qubits,logical_amplitudes=2**self.qubits,gauge_dimension=6**self.qubits,hardware_cost='unknown')

@dataclass
class NoiseInterval:
    start: float
    end: float
    hamiltonian: np.ndarray

def local_noise(terms,n):
    if len(terms)!=n:raise ValueError('one local term per shell required')
    return sum(embedded(np.asarray(h,complex),(i,),n,18) for i,h in enumerate(terms))

def control(o,n,logical=False):
    d=2 if logical else 18
    if o.kind=='dwell':return np.zeros((d**n,d**n),complex)
    if o.kind=='entangle':h=(np.eye(4)-np.kron(PAULI['Z'],PAULI['Z']))/2 if logical else geometry().contact;scale=o.angle/o.duration
    else:h=PAULI[o.kind] if logical else geometry().axes[o.kind];scale=o.angle/(2*o.duration)
    return scale*embedded(h,o.targets,n,d)

def ideal_step(a,o,n,logical=False):
    d=2 if logical else 18
    if o.kind=='dwell':return a.copy()
    if o.kind=='entangle':
        p=(np.eye(4)-np.kron(PAULI['Z'],PAULI['Z']))/2 if logical else geometry().contact
        u=np.eye(d*d)+(np.exp(-1j*o.angle)-1)*p
    elif logical or o.kind=='X':
        h=PAULI[o.kind] if logical else geometry().axes[o.kind]
        u=np.cos(o.angle/2)*np.eye(d)-1j*np.sin(o.angle/2)*h
    else:u=geometry().P0+np.cos(o.angle/2)*geometry().P-1j*np.sin(o.angle/2)*geometry().axes[o.kind]
    return apply(a,u,o.targets,n,d)

def execute(state,circuit,noise=(),require_symmetric=True,on_step=None):
    if state.qubits!=circuit.qubits:raise ValueError('state/circuit size mismatch')
    n=state.qubits;a=state.amplitudes.copy();timeline=[];t=0.
    intervals=sorted(noise,key=lambda x:x.start)
    if intervals and n>2:raise ValueError('full noisy prototype limited to two shells (324 coordinates)')
    last=0.
    for seg in intervals:
        h=np.asarray(seg.hamiltonian)
        if not np.isfinite(seg.start) or not np.isfinite(seg.end) or seg.start<last or seg.end<=seg.start:raise ValueError('noise intervals must be ordered, finite and disjoint')
        if h.shape!=(18**n,18**n) or not np.all(np.isfinite(h)) or np.max(abs(h-h.conj().T))>TOL:raise ValueError('invalid noise Hamiltonian')
        if require_symmetric and not geometry().invariant_noise(n,h):raise ValueError('noise breaks the protecting symmetry; explicitly opt out for negative controls')
        last=seg.end
    for o in circuit.operations:
        end=t+o.duration
        if not intervals:a=ideal_step(a,o,n)
        else:
            cuts=sorted(set([t,end]+[x for s in intervals for x in (s.start,s.end) if t<x<end]))
            hcontrol=control(o,n)
            for l,r in zip(cuts,cuts[1:]):
                hnoise=next((s.hamiltonian for s in intervals if s.start<=((l+r)/2)<s.end),0.)
                u=propagator(hcontrol+hnoise,r-l);a=(u@a.reshape(18**n,-1)).reshape(a.shape)
        t=end;current=State(a,n);read=decode(current)
        timeline.append(dict(time=t,operation=o.kind,code_probability=read['code_probability'],leakage=read['leakage'],norm_defect=read['norm_defect']))
        if on_step is not None:on_step(current,t,o)
    return State(a,n),timeline

def logical_execute(rho,circuit):
    """Independent conventional 2**n density evolution using Pauli exponentials."""
    n=circuit.qubits;rho=np.array(rho,complex,copy=True);d=2**n
    if rho.ndim!=2 or rho.shape[0]!=rho.shape[1] or rho.shape[0]%d:raise ValueError('logical/reference density shape mismatch')
    if not np.all(np.isfinite(rho)) or np.max(abs(rho-rho.conj().T))>TOL:raise ValueError('logical density must be finite and Hermitian')
    ref=rho.shape[0]//d
    for o in circuit.operations:
        u=propagator(control(o,n,logical=True),o.duration);u=np.kron(u,np.eye(ref));rho=u@rho@u.conj().T
    return rho
