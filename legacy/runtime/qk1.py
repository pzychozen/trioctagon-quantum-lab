"""NumPy-only eighteen-state shell simulator; adopted dimensionless controls.

The graph artifact is derived from pinned native geometry. Arbitrary full-shell
states use the full Hermitian generator, not QK0's commuting spectral formula.
"""
from dataclasses import dataclass
import json
from numbers import Real
from pathlib import Path

import numpy as np

TOL=5e-12

def real(value,name):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real):
        raise ValueError(f'{name} must be a finite real scalar')
    try: value=float(value)
    except (ValueError,OverflowError) as exc: raise ValueError(f'invalid {name}') from exc
    if not np.isfinite(value): raise ValueError(f'invalid {name}')
    return value

def initialize(values,size=18,*,normalize=False):
    try: state=np.array(values,dtype=complex,copy=True)
    except (TypeError,ValueError,OverflowError) as exc: raise ValueError('invalid state') from exc
    if state.shape!=(size,) or not np.all(np.isfinite(state)):
        raise ValueError(f'state must have {size} finite complex components')
    scale=max(np.max(abs(state.real)),np.max(abs(state.imag)))
    if scale==0: raise ValueError('zero is not a quantum state')
    if normalize:
        state/=scale; state/=np.linalg.norm(state)
    with np.errstate(over='ignore',invalid='ignore'):
        norm2=np.vdot(state,state).real
    if not np.isfinite(norm2) or abs(norm2-1)>TOL:
        raise ValueError('unit norm required; normalization must be explicit')
    return state

@dataclass(frozen=True)
class DecodedState:
    """The logical amplitudes are unnormalized when complement is present."""
    logical_amplitudes: np.ndarray
    complementary_amplitudes: np.ndarray
    complementary_norm: float

class ShellSimulator:
    def __init__(self):
        data=json.loads((Path(__file__).resolve().parent/'data/shell_graph.json').read_bytes())
        self.labels=tuple(data['labels'])
        self.edges=tuple(map(tuple,data['edges']))
        self.seams=tuple(map(tuple,data['seams']))
        self.oriented_rims=tuple(map(tuple,data['oriented_rims']))
        self.source_commit=data['source_commit']
        self.adjacency=np.zeros((18,18),dtype=float)
        for a,b in self.edges: self.adjacency[a,b]=self.adjacency[b,a]=1
        self.shift=np.eye(18)[:,data['shift_image']]
        self.geometric_rotation=np.eye(18)[:,data['rotation_image']]
        self.Q=np.eye(3)[data['logical_residues']]/np.sqrt(6)
        self.H=(np.diag(self.adjacency.sum(axis=1))-self.adjacency)/3
        self.C=1j*(self.shift-self.shift.T)/np.sqrt(3)
        for matrix in [self.adjacency,self.shift,self.geometric_rotation,self.Q,self.H,self.C]:
            matrix.setflags(write=False)

    def encode(self,logical):
        return self.Q@initialize(logical,3)

    def decode(self,state):
        """Return Q*psi and the full complementary vector without discarding it."""
        state=initialize(state)
        logical=self.Q.conj().T@state
        complement=state-self.Q@logical
        return DecodedState(logical,complement,float(np.linalg.norm(complement)))

    def complementary_norm(self,state):
        return self.decode(state).complementary_norm

    def unitary(self,alpha,beta):
        alpha,beta=real(alpha,'alpha'),real(beta,'beta')
        with np.errstate(over='raise',invalid='raise'):
            generator=alpha*self.H+beta*self.C
        eigenvalues,vectors=np.linalg.eigh(generator)
        return (vectors*np.exp(-1j*eigenvalues))@vectors.conj().T

    def apply(self,state,alpha,beta):
        result=self.unitary(alpha,beta)@initialize(state)
        if abs(np.vdot(result,result).real-1)>TOL or not np.all(np.isfinite(result)):
            raise ArithmeticError('unitary norm check failed; no renormalization applied')
        return result

    def inverse(self,state,alpha,beta):
        return self.apply(state,-real(alpha,'alpha'),-real(beta,'beta'))

    def probabilities(self,state):
        return abs(initialize(state))**2

    def diagnostics(self,state):
        state=initialize(state); decoded=self.decode(state)
        return {'norm_squared':float(np.vdot(state,state).real),
                'logical_weight':float(np.vdot(decoded.logical_amplitudes,decoded.logical_amplitudes).real),
                'complementary_norm':decoded.complementary_norm,
                'complementary_weight':decoded.complementary_norm**2,
                'H_expectation':float(np.vdot(state,self.H@state).real),
                'C_expectation':float(np.vdot(state,self.C@state).real)}

if __name__=='__main__':
    simulator=ShellSimulator()
    logical=initialize([1+2j,-3+.5j,.75-1j],3,normalize=True)
    encoded=simulator.encode(logical)
    transferred=simulator.apply(encoded,0,2*np.pi/3)
    decoded=simulator.decode(transferred)
    print(json.dumps({'basis_labels':simulator.labels,'logical_forward_re_im':[[z.real,z.imag] for z in decoded.logical_amplitudes],
                      'logical_transfer_error':float(max(abs(decoded.logical_amplitudes-logical[[2,0,1]]))),
                      'diagnostics':simulator.diagnostics(transferred)},indent=2))
