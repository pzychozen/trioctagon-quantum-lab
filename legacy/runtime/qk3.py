"""NumPy-only circuits for 2/3 logical qutrits or 2 encoded native shells.

C-order basis: register 0 is most significant. Circuits are chronological.
No dense many-register gate is constructed. The seam-product interaction is
an explicitly adopted ideal control, not a native classical kernel update.
"""
from dataclasses import dataclass
from operator import index
import numpy as np
from qk3_sources import load_qk2

QK2=load_qk2()
TOL=5e-12

def integer(value,name):
    if isinstance(value,(bool,np.bool_)): raise ValueError(name+' must be an integer')
    try: return index(value)
    except TypeError as exc: raise ValueError(name+' must be an integer') from exc

def real(value,name):
    if isinstance(value,(str,bool,np.bool_)) or not np.isscalar(value) or np.iscomplexobj(value):
        raise ValueError(name+' must be finite real')
    try: value=float(value)
    except (TypeError,ValueError,OverflowError) as exc: raise ValueError(name+' must be finite real') from exc
    if not np.isfinite(value): raise ValueError(name+' must be finite real')
    return value

def axis_apply(tensor,matrix,axis):
    return np.moveaxis(np.tensordot(matrix,tensor,axes=(1,axis)),0,axis)

@dataclass(frozen=True)
class Operation:
    kind: str
    registers: tuple
    pulse: object=None
    angle: float=0.0

    def __post_init__(self):
        if self.kind not in ('local','interaction'): raise ValueError('unknown operation kind')
        try: registers=tuple(integer(r,'register') for r in self.registers)
        except TypeError as exc: raise ValueError('registers must be a sequence') from exc
        if len(registers)!=(1 if self.kind=='local' else 2) or len(set(registers))!=len(registers) or min(registers)<0:
            raise ValueError('invalid or repeated registers')
        object.__setattr__(self,'registers',registers)
        object.__setattr__(self,'angle',real(self.angle,'angle'))
        if self.kind=='local':
            if not isinstance(self.pulse,QK2.Pulse) or self.angle!=0: raise ValueError('local operation requires only a QK2 pulse')
        elif self.pulse is not None: raise ValueError('interaction cannot contain a local pulse')

    def inverse(self):
        return Operation(self.kind,self.registers,self.pulse.inverse() if self.kind=='local' else None,-self.angle)

    def to_dict(self):
        if self.kind=='local': return {'kind':self.kind,'register':self.registers[0],'pulse':self.pulse.as_dict()}
        return {'kind':self.kind,'registers':list(self.registers),'angle':self.angle}

@dataclass(frozen=True)
class Circuit:
    operations: tuple=()

    def __post_init__(self):
        try: operations=tuple(self.operations)
        except TypeError as exc: raise ValueError('operations must be a sequence') from exc
        if not all(isinstance(op,Operation) for op in operations): raise ValueError('invalid circuit operation')
        object.__setattr__(self,'operations',operations)

    def __add__(self,other):
        if not isinstance(other,Circuit): return NotImplemented
        return Circuit(self.operations+other.operations)

    def inverse(self): return Circuit(tuple(op.inverse() for op in reversed(self.operations)))

    def to_dict(self): return {'schema':'qk3.circuit/1','operations':[op.to_dict() for op in self.operations]}

    @classmethod
    def from_dict(cls,data):
        try:
            if set(data)!={'schema','operations'} or data['schema']!='qk3.circuit/1' or not isinstance(data['operations'],list):
                raise ValueError('invalid circuit schema')
            operations=[]
            for item in data['operations']:
                if item.get('kind')=='local' and set(item)=={'kind','register','pulse'}:
                    if set(item['pulse'])!={'kind','alpha','beta','delta'}: raise ValueError('invalid pulse schema')
                    operations.append(Operation('local',(item['register'],),QK2.Pulse(**item['pulse'])))
                elif item.get('kind')=='interaction' and set(item)=={'kind','registers','angle'}:
                    operations.append(Operation('interaction',item['registers'],angle=item['angle']))
                else: raise ValueError('invalid operation schema')
            return cls(tuple(operations))
        except (TypeError,KeyError,AttributeError) as exc: raise ValueError('invalid circuit description') from exc

    def cost(self):
        local=[op.pulse for op in self.operations if op.kind=='local']
        local_cost=QK2.pulse_cost(local)
        cross=[op for op in self.operations if op.kind=='interaction']
        angle=sum(abs(op.angle) for op in cross)
        return {'primitive_pulses':len(self.operations),'local_primitive_pulses':len(local),
                'cross_register_pulses':len(cross),'local_absolute_integrated_controls':local_cost['summed_absolute_integrated_controls'],
                'cross_absolute_integrated_angles':angle,'total_absolute_integrated_controls':angle+local_cost['summed_absolute_integrated_controls'],
                'convention':'Combined H,C is one local pulse, cost |alpha|+|beta|; seam cost |delta|; interaction cost |theta|. No hardware time or gate count is inferred.'}

class RegisterSimulator:
    def __init__(self,registers=2,mode='logical'):
        registers=integer(registers,'register count')
        if mode not in ('logical','encoded'): raise ValueError('mode must be logical or encoded')
        if registers not in ((2,3) if mode=='logical' else (2,)):
            raise ValueError('supported: 2 or 3 logical registers, or 2 encoded shells')
        self.registers,self.mode=registers,mode
        self.levels=3 if mode=='logical' else 18
        self.shape=(self.levels,)*registers
        self.dimension=self.levels**registers
        self.local_sim=QK2.ControlSimulator()
        self.Q=self.local_sim.Q
        self.seam_diagonal=np.diag(self.local_sim.D0 if mode=='logical' else self.local_sim.D)

    def register(self,r):
        r=integer(r,'register')
        if not 0<=r<self.registers: raise ValueError('register out of range')
        return r

    def pair(self,a,b):
        a,b=self.register(a),self.register(b)
        if a==b: raise ValueError('interaction endpoints must differ')
        return a,b

    @staticmethod
    def _state(values,dimension,normalize=False):
        if not isinstance(normalize,bool): raise ValueError('normalize flag must be Boolean')
        try: state=np.asarray(values,dtype=complex)
        except (TypeError,ValueError) as exc: raise ValueError('invalid amplitudes') from exc
        if state.shape!=(dimension,) or not np.all(np.isfinite(state)): raise ValueError('wrong state shape or nonfinite amplitudes')
        norm=float(np.linalg.norm(state))
        if not np.isfinite(norm) or norm==0: raise ValueError('state must have finite nonzero norm')
        if normalize: return state.copy()/norm
        if abs(norm**2-1)>TOL: raise ValueError('state is not unit norm; normalization must be explicit')
        return state.copy()

    def initialize(self,values,*,normalize=False): return self._state(values,self.dimension,normalize)

    def basis(self,indices):
        try: indices=tuple(integer(i,'basis index') for i in indices)
        except TypeError as exc: raise ValueError('invalid basis indices') from exc
        if len(indices)!=self.registers or any(not 0<=i<self.levels for i in indices): raise ValueError('invalid basis indices')
        state=np.zeros(self.dimension,dtype=complex)
        state[np.ravel_multi_index(indices,self.shape)]=1
        return state

    def product_state(self,states):
        if len(states)!=self.registers: raise ValueError('wrong number of product factors')
        result=np.ones(1,dtype=complex)
        for state in states: result=np.multiply.outer(result,self._state(state,self.levels)).ravel()
        return result

    def _encode_amplitudes(self,amplitudes):
        tensor=np.asarray(amplitudes).reshape((3,)*self.registers)
        if self.mode=='encoded':
            for r in range(self.registers): tensor=axis_apply(tensor,self.Q,r)
        return tensor.reshape(-1)

    def encode(self,logical,*,normalize=False):
        return self._encode_amplitudes(self._state(logical,3**self.registers,normalize))

    def decode(self,state):
        state=self.initialize(state); tensor=state.reshape(self.shape)
        if self.mode=='encoded':
            for r in range(self.registers): tensor=axis_apply(tensor,self.Q.conj().T,r)
        logical=tensor.ravel()
        complement=state-self._encode_amplitudes(logical)
        return {'logical_amplitudes':logical,'complementary_amplitudes':complement,
                'complementary_weight':float(np.vdot(complement,complement).real)}

    def local(self,register,pulses):
        r=self.register(register)
        return Circuit(tuple(Operation('local',(r,),p) for p in pulses))

    def hc(self,register,alpha,beta): return self.local(register,(QK2.hc(alpha,beta),))
    def seam(self,register,delta): return self.local(register,(QK2.seam(delta),))
    def interaction(self,a,b,theta): return Circuit((Operation('interaction',self.pair(a,b),angle=theta),))
    def fourier(self,register): return self.local(register,self.local_sim.fourier_sequence())

    def shift(self,register,residue):
        register=self.register(register); residue=integer(residue,'residue')
        if residue not in (0,1,2): raise ValueError('residue must be 0,1,2')
        return Circuit() if residue==0 else self.hc(register,0,2*np.pi/3 if residue==1 else -2*np.pi/3)

    def pair_phase(self,a,b,residue_a,residue_b,theta):
        a,b=self.pair(a,b)
        sa,sb=self.shift(a,residue_a),self.shift(b,residue_b)
        return sa.inverse()+sb.inverse()+self.interaction(a,b,theta)+sa+sb

    def cp3(self,a,b):
        a,b=self.pair(a,b); circuit=Circuit()
        for j in (1,2):
            for k in (1,2):
                theta=-2*np.pi/3 if (j*k)%3==1 else 2*np.pi/3
                circuit+=self.pair_phase(a,b,j,k,theta)
        return circuit

    def sum3(self,control,target):
        control,target=self.pair(control,target)
        f=self.fourier(target)
        return f+self.cp3(control,target)+f.inverse()

    def apply(self,state,circuit):
        if not isinstance(circuit,Circuit): raise ValueError('expected Circuit')
        tensor=self.initialize(state).reshape(self.shape)
        for op in circuit.operations:
            for r in op.registers: self.register(r)
            if op.kind=='local':
                matrix=self.local_sim.pulse_matrix(op.pulse,logical=self.mode=='logical')
                tensor=axis_apply(tensor,matrix,op.registers[0])
            else:
                a,b=self.pair(*op.registers)
                ashape=[1]*self.registers; ashape[a]=self.levels
                bshape=[1]*self.registers; bshape[b]=self.levels
                mask=self.seam_diagonal.reshape(ashape)*self.seam_diagonal.reshape(bshape)
                tensor=tensor*np.exp(-1j*op.angle*mask)
        output=tensor.reshape(-1)
        if not np.all(np.isfinite(output)) or abs(np.vdot(output,output).real-1)>TOL:
            raise ArithmeticError('evolution failed norm check; no normalization applied')
        return output

    def probabilities(self,state): return abs(self.initialize(state))**2

    def reduced_density(self,state,keep):
        try: keep=tuple(self.register(r) for r in keep)
        except TypeError as exc: raise ValueError('keep must be a register sequence') from exc
        if not keep or len(set(keep))!=len(keep): raise ValueError('keep must be nonempty and unique')
        tensor=self.initialize(state).reshape(self.shape)
        order=keep+tuple(r for r in range(self.registers) if r not in keep)
        matrix=np.transpose(tensor,order).reshape(self.levels**len(keep),-1)
        return matrix@matrix.conj().T

    def sector_diagnostics(self,state):
        if self.mode!='encoded': raise ValueError('joint shell sectors require encoded mode')
        tensor=self.initialize(state).reshape(self.shape)
        weights=[]; reconstruction=np.zeros_like(tensor)
        for a in self.local_sim.sector_projectors:
            first=axis_apply(tensor,a,0)
            for b in self.local_sim.sector_projectors:
                component=axis_apply(first,b,1)
                weights.append(float(np.vdot(component,component).real))
                reconstruction+=component
        return {'single_sector_labels':self.local_sim.sector_labels,
                'pair_order':'6*sector_A+sector_B','weights':np.array(weights),
                'reconstruction_error':float(np.linalg.norm(reconstruction-tensor))}
