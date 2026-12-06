"""Programmable logical qutrit and symmetry-preserving eighteen-state controls.

NumPy runtime, using byte-verified accepted QK0/QK1 APIs. Pulses are chronological;
matrix products act on column states. Angles are dimensionless integrated controls.
"""
from dataclasses import dataclass
from operator import index
import numpy as np
from qk2_sources import load_qk0,load_qk1

_base=load_qk1()
_logical=load_qk0()
TOL=5e-12

@dataclass(frozen=True)
class Pulse:
    kind: str
    alpha: float=0.0
    beta: float=0.0
    delta: float=0.0

    def __post_init__(self):
        if self.kind not in ('hc','seam'): raise ValueError('pulse kind must be hc or seam')
        for name in ('alpha','beta','delta'):
            object.__setattr__(self,name,_base.real(getattr(self,name),name))
        if self.kind=='hc' and self.delta!=0: raise ValueError('hc pulse has no seam control')
        if self.kind=='seam' and (self.alpha!=0 or self.beta!=0): raise ValueError('seam pulse has no H,C controls')

    def inverse(self): return Pulse(self.kind,-self.alpha,-self.beta,-self.delta)
    def as_dict(self): return {'kind':self.kind,'alpha':self.alpha,'beta':self.beta,'delta':self.delta}

def hc(alpha,beta): return Pulse('hc',alpha=alpha,beta=beta)
def seam(delta): return Pulse('seam',delta=delta)

def inverse_sequence(pulses):
    pulses=tuple(pulses)
    if not all(isinstance(p,Pulse) for p in pulses): raise ValueError('sequence must contain Pulse instances')
    return tuple(p.inverse() for p in reversed(pulses))

def pulse_cost(pulses):
    pulses=tuple(pulses)
    if not all(isinstance(p,Pulse) for p in pulses): raise ValueError('sequence must contain Pulse instances')
    return {'pulse_count':len(pulses),'summed_absolute_integrated_controls':sum(abs(p.alpha)+abs(p.beta)+abs(p.delta) for p in pulses),
            'convention':'A combined H,C exponential counts as one pulse but contributes |alpha|+|beta|; a seam pulse contributes |delta|. No hardware time or energy is inferred.'}

class ControlSimulator:
    def __init__(self):
        self.shell=_base.ShellSimulator()
        self.Q,self.H,self.C,self.G=self.shell.Q,self.shell.H,self.shell.C,self.shell.geometric_rotation
        endpoints={v for edge in self.shell.seams for v in edge}
        self.D=np.diag([float(v in endpoints) for v in range(18)])
        self.D0=np.diag([1.,0.,0.]); self.W=np.zeros((18,18))
        bottom,top=map(list,self.shell.oriented_rims)
        mate=next(b if a==bottom[0] else a for a,b in self.shell.seams if bottom[0] in (a,b))
        offset=top.index(mate); top=top[offset:]+top[:offset]
        self.rim_pairs=tuple(zip(bottom,top))
        for a,b in self.rim_pairs: self.W[a,b]=self.W[b,a]=1
        self.sector_labels=tuple((parity,k) for parity in (1,-1) for k in range(3))
        root=np.exp(2j*np.pi/3); identity=np.eye(18)
        self.sector_projectors=tuple((identity+parity*self.W)@(identity+root**(-k)*self.G+root**(-2*k)*(self.G@self.G))/6 for parity,k in self.sector_labels)
        for matrix in (self.D,self.D0,self.W,*self.sector_projectors): matrix.setflags(write=False)

    def initialize_full(self,values,*,normalize=False): return _base.initialize(values,18,normalize=normalize)
    def initialize_encoded(self,values,*,normalize=False): return self.encode(_base.initialize(values,3,normalize=normalize))
    def encode(self,logical): return self.shell.encode(logical)
    def decode(self,state): return self.shell.decode(state)
    def complementary_weight(self,state): return self.decode(state).complementary_norm**2

    def pulse_matrix(self,pulse,*,logical=False):
        if not isinstance(pulse,Pulse): raise ValueError('expected a Pulse')
        if pulse.kind=='hc':
            return _logical.gate(pulse.alpha,pulse.beta) if logical else self.shell.unitary(pulse.alpha,pulse.beta)
        diagonal=np.diag(self.D0 if logical else self.D)
        return np.diag(np.exp(-1j*pulse.delta*diagonal))

    def sequence_matrix(self,pulses,*,logical=False):
        result=np.eye(3 if logical else 18,dtype=complex)
        for pulse in pulses: result=self.pulse_matrix(pulse,logical=logical)@result
        return result

    def apply(self,state,pulses,*,logical=False):
        state=_base.initialize(state,3 if logical else 18)
        result=self.sequence_matrix(pulses,logical=logical)@state
        if not np.all(np.isfinite(result)) or abs(np.vdot(result,result).real-1)>TOL:
            raise ArithmeticError('pulse sequence failed norm check; no normalization applied')
        return result

    def residue_phase(self,residue,angle):
        if isinstance(residue,(bool,np.bool_)): raise ValueError('residue must be 0,1,2')
        try: residue=index(residue)
        except TypeError as exc: raise ValueError('residue must be 0,1,2') from exc
        if residue not in (0,1,2): raise ValueError('residue must be 0,1,2')
        angle=_base.real(angle,'angle')
        if residue==0: return (seam(angle),)
        shift=2*np.pi/3 if residue==1 else -2*np.pi/3
        return (hc(0,-shift),seam(angle),hc(0,shift))

    def logical_global_phase(self,phase):
        """Realize exp(+i phase) I on the logical sector with actual controls."""
        phase=_base.real(phase,'phase')
        return tuple(p for j in range(3) for p in self.residue_phase(j,-phase))

    def fourier_sequence(self,*,include_global_phase=True):
        """Default logical action F[j,k]=exp(2 pi i j k/3)/sqrt(3).

        Without the final common logical phase +pi/2, the action is -i F.
        The complementary-space action is whatever the same physical pulses give.
        """
        if not isinstance(include_global_phase,bool): raise ValueError('phase flag must be Boolean')
        e=self.residue_phase(1,2*np.pi/3)+self.residue_phase(2,2*np.pi/3)
        sequence=e+(hc(2*np.pi/3,0),)+e
        return sequence+self.logical_global_phase(np.pi/2) if include_global_phase else sequence

    def fourier_matrix(self,*,logical=False,include_global_phase=True):
        return self.sequence_matrix(self.fourier_sequence(include_global_phase=include_global_phase),logical=logical)

    def apply_fourier(self,state,*,logical=False,include_global_phase=True):
        return self.apply(state,self.fourier_sequence(include_global_phase=include_global_phase),logical=logical)

    def sectors(self,state):
        """Return all six component vectors, weights and reconstruction error."""
        state=self.initialize_full(state)
        components=np.array([p@state for p in self.sector_projectors])
        weights=np.sum(abs(components)**2,axis=1)
        return {'labels':self.sector_labels,'components':components,'weights':weights,
                'reconstruction_error':float(np.linalg.norm(components.sum(axis=0)-state))}

    def require_sector_preserving(self,target):
        """Reject sector mixing; passing is necessary, not a full reachability test.

        The parity-common determinant/trace restrictions impose additional limits.
        This method is not a full-shell compiler.
        """
        try: target=np.asarray(target,dtype=complex)
        except (TypeError,ValueError) as exc: raise ValueError('invalid target') from exc
        if target.shape!=(18,18) or not np.all(np.isfinite(target)) or np.max(abs(target.conj().T@target-np.eye(18)))>TOL:
            raise ValueError('target must be an eighteen-state unitary')
        if max(np.max(abs(target@self.G-self.G@target)),np.max(abs(target@self.W-self.W@target)))>TOL:
            raise ValueError('unreachable: target mixes invariant G,W joint sectors')
        return True
