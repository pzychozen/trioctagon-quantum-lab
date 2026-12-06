"""Ideal simulated logical instruments and classical records, separate from controls.

Projectors distinguish logical 0, logical 1 and erasure. A selected branch is
normalized explicitly and its Born weight retained; no outcome is postselected.
"""
from dataclasses import dataclass,field
import numpy as np
from .engine import rt

@dataclass
class ClassicalChannel:
    values:dict=field(default_factory=dict)
    events:list=field(default_factory=list)
    branch_probability:float=1.
    def allows(self,key,value):return not key or self.values.get(key)==str(value)
    def record(self,key,outcome,probabilities,step,model_time,forced=False):
        self.values[key]=outcome;self.branch_probability*=probabilities[outcome]
        event=dict(key=key,outcome=outcome,probabilities=probabilities,step=step,model_time=model_time,
                   conditional_probability=probabilities[outcome],branch_probability=self.branch_probability,
                   selection='explicit branch inspection' if forced else 'Born sample',erasure=outcome=='E')
        self.events.append(event);return event

def projectors(physical):
    if not physical:return {'0':np.diag([1.,0.]),'1':np.diag([0.,1.])}
    v=rt.geometry().V
    return {key:v[:,i*6:(i+1)*6]@v[:,i*6:(i+1)*6].conj().T for i,key in enumerate(('0','1','E'))}

def choose(weights,rng,forced=None):
    total=sum(weights.values())
    if not np.isfinite(total) or abs(total-1)>2e-10:raise ValueError('Measurement probabilities do not sum to one.')
    if forced is not None:
        if forced not in weights or weights[forced]<1e-24:raise ValueError('Requested branch has no numerically supported probability.')
        return forced
    # Normalization is solely for sampling roundoff, not for dropping erasure.
    return str(rng.choice(list(weights),p=np.array(list(weights.values()))/total))

def measure_physical(state,target,rng,forced=None):
    branches={k:rt.apply(state.amplitudes,p,(target,),state.qubits,18) for k,p in projectors(True).items()}
    weights={k:float(np.vdot(a,a).real) for k,a in branches.items()}
    selected=choose(weights,rng,forced)
    return rt.State(branches[selected]/np.sqrt(weights[selected]),state.qubits),selected,weights

def logical_branch(rho,target,n,outcome):
    if outcome=='E':return np.zeros_like(rho),0.
    ref=rho.shape[0]//2**n;p=np.kron(rt.embedded(projectors(False)[outcome],(target,),n,2),np.eye(ref))
    out=p@rho@p;prob=float(np.trace(out).real)
    return (out/prob if prob>1e-24 else np.zeros_like(out)),prob

def measure_logical(rho,target,n,rng,forced=None):
    branches={k:logical_branch(rho,target,n,k) for k in ('0','1')}
    weights={k:v[1] for k,v in branches.items()};selected=choose(weights,rng,forced)
    return branches[selected][0],selected,weights

def logical_reduction(rho,n,target):
    ref=rho.shape[0]//2**n
    z=rho.reshape((2,)*n+(ref,)+(2,)*n+(ref,))
    for q in sorted([j for j in range(n) if j!=target],reverse=True):
        count=(z.ndim-2)//2;z=np.trace(z,axis1=q,axis2=count+1+q)
    return z.reshape(2*ref,2*ref)

def physical_reduction(state,target):
    """Retain target logical state plus reference, even if another shell erases."""
    n=state.qubits;a=state.amplitudes;ref=a.shape[1]
    z=rt.apply(a,rt.geometry().V.conj().T,(target,),n,18)
    z=z.reshape((18,)*n+(ref,a.shape[2]));z=np.moveaxis(z,target,0)
    z=np.moveaxis(z,n,1).reshape(3,6,ref,-1)[:2]
    z=z.transpose(0,2,1,3).reshape(2*ref,-1)
    return z@z.conj().T

def stable_erasure(state):
    a=state.amplitudes;n=state.qubits;local=[];z=a
    for q in range(n):
        out=rt.apply(a,rt.geometry().P0,(q,),n,18);local.append(float(np.vdot(out,out).real))
        z=rt.apply(z,rt.geometry().V.conj().T,(q,),n,18)
    labels=np.array(list(np.ndindex(*(18,)*n)));outside=np.any(labels>=12,axis=1)
    total=float(np.sum(abs(z[outside])**2))
    return total,local
