"""Complete native states, explicit host preparation and exact continuation."""
from dataclasses import fields
import copy,json,math
import numpy as np
from .authority import ModelParams,ModelState,TriOctaPhaseLockModel,triad_coherence
from .preparation_source import _omega_from_embedding
def complex_pairs(v):return np.stack([np.asarray(v).real,np.asarray(v).imag],-1).tolist()
def from_pairs(v):
    a=np.asarray(v,dtype=float)
    if a.shape!=(3,2) or not np.all(np.isfinite(a)):raise ValueError('Omega must contain three finite [real,imag] pairs')
    return a[:,0]+1j*a[:,1]
def parameters(p):
    return {f.name:(complex_pairs(getattr(p,f.name)) if f.name=='delta_vals' else getattr(p,f.name).tolist() if isinstance(getattr(p,f.name),np.ndarray) else getattr(p,f.name)) for f in fields(p)}
def make_parameters(data=None):
    data=copy.deepcopy(data or {})
    if set(data)-{f.name for f in fields(ModelParams)}:raise ValueError('Unknown native parameter')
    for k in ('k_vals','kappa_thresholds'):
        if k in data:data[k]=np.asarray(data[k],dtype=float)
    if 'delta_vals' in data:data['delta_vals']=from_pairs(data['delta_vals'])
    p=ModelParams(**data)
    if np.any(p.delta_vals!=0) or p.omega_noise_sigma!=0:raise ValueError('Actual scientific API lane requires zero forcing/noise; inject host inputs explicitly')
    if p.d24_steps!=12:raise ValueError('This prototype retains the sourced twelve-sector clock')
    if type(p.phi_step_per_iter) is not int:raise ValueError('Clock increment must be integer')
    if p.k_vals.shape!=(3,) or p.kappa_thresholds.shape!=(6,) or np.any(np.diff(p.kappa_thresholds)<0):raise ValueError('Invalid native parameter arrays')
    values=[p.eps,p.g,p.lambda_phase,p.lambda_vp,p.gamma,p.theta_lock,p.z_alpha,p.z_beta,*p.k_vals,*p.kappa_thresholds]
    if not np.all(np.isfinite(values)):raise ValueError('Parameters must be finite')
    return p
def pack_state(s):
    return {f.name:complex_pairs(s.Omega) if f.name=='Omega' else getattr(s,f.name).tolist() if isinstance(getattr(s,f.name),np.ndarray) else getattr(s,f.name) for f in fields(s)}
def unpack_state(d):
    if set(d)!={f.name for f in fields(ModelState)}:raise ValueError('Incomplete or unknown native state fields')
    d=copy.deepcopy(d);d['Omega']=from_pairs(d['Omega'])
    for k in ('Z_macro','Z_chiral','Z_vec'):
        d[k]=np.asarray(d[k],dtype=float)
        if d[k].shape!=(3,) or not np.all(np.isfinite(d[k])):raise ValueError('Invalid readout vector')
    for k in ('step','phi_index','cycle_stage','identity_state'):
        if type(d[k]) is not int or d[k]<0:raise ValueError('Invalid integer state field')
    if not 0<=d['phi_index']<12 or d['cycle_stage']>6 or d['identity_state']>8 or not math.isfinite(d['t']) or not math.isfinite(d['z']):raise ValueError('Invalid native clock/readout state')
    return ModelState(**d)
def observation_preparation(values):
    v=np.asarray(values,dtype=float)
    if v.ndim!=1 or len(v)==0 or not np.all(np.isfinite(v)):raise ValueError('Preparation needs finite numerical values')
    return _omega_from_embedding(None,v)
class NativeKernel:
    def __init__(self,omega=None,params=None,dt=None,state=None):
        self.params=make_parameters(params);self.model=TriOctaPhaseLockModel(self.params)
        self.dt=float(self.params.eps if dt is None else dt)
        if not math.isfinite(self.dt) or self.dt<=0:raise ValueError('dt must be finite and positive')
        if state is not None:self.state=unpack_state(state)
        else:
            omega=np.asarray([.35+.1j,.2-.25j,.1+.3j] if omega is None else omega,dtype=complex)
            if omega.shape!=(3,) or not np.all(np.isfinite(omega)):raise ValueError('Expected three finite complex coordinates')
            self.state=ModelState(Omega=omega.copy())
            self.model.update_z(self.state);self.model.update_cycle_stage(self.state);self.model.update_identity_state(self.state)
    def step(self,omega=None):
        trial=copy.deepcopy(self.state)
        if omega is not None:
            v=np.asarray(omega,dtype=complex)
            if v.shape!=(3,) or not np.all(np.isfinite(v)):raise ValueError('Invalid host-prepared triad')
            trial.Omega=v.copy()
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            self.model.step(trial,dt=self.dt)
        # A failed update never partially commits a network transaction.
        unpack_state(pack_state(trial));self.state=trial
        return self.state
    def checkpoint(self):return {'parameters':parameters(self.params),'dt':self.dt,'state':pack_state(self.state)}
    @classmethod
    def restore(cls,data):
        if set(data)!={'parameters','dt','state'}:raise ValueError('Unsupported native checkpoint, including reciprocal-history mode')
        return cls(params=data['parameters'],dt=data['dt'],state=data['state'])
    def diagnostics(self):
        coherence,angle,_=triad_coherence(self.state.Omega)
        return {'kappa':self.state.kappa(),'triad_coherence':coherence,'collective_phase':angle,'amplitudes':abs(self.state.Omega).tolist(),'phases':np.angle(self.state.Omega).tolist()}
