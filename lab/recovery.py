"""Bounded auxiliary-flag demonstration, not a native instrument API.

Scientific authority: AUXILIARY_RECORD_EXPERIMENT_20261206_01, DERIVATION.txt.
The 18-coordinate execution uses the preserved QK20 encoding. The conventional
reference uses analytic flag amplitudes and an explicit rank-one erasure channel.
Neither implementation changes an accepted runtime or a live circuit session.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import csv, hashlib, math, time, platform
import numpy as np
from .engine import rt, ROOT, jsonable, verify_sources
from .experiment import display_module, DEFINITIONS
from .observations import module_metrics
from .instruments import ClassicalChannel
from .computing.storage import atomic_json, read_json
from .replay import compare, deterministic

SCHEMA='trioctagon-recovery-experiment-v1'
CASES=('Ignored record','Correct record','Wrong Y measurement','Leakage control')
I2=np.eye(2,dtype=complex); Z=np.diag([1.,-1.]).astype(complex)
FILES=('lab/recovery.py','lab/engine.py','lab/observations.py','lab/instruments.py','lab/replay.py','lab/computing/storage.py',
       'lab/experiment.py','accepted_qk20/qk20/runtime.py','accepted_qk20/qk20/data/geometry.json')
SCOPE=('Prepared auxiliary |0>; one hypothetical flag interaction. The wrong Y '
       'measurement loses all logical coherence at theta=pi/4. The leakage control '
       'adds a site-phase disturbance before the SAME flag decoder. These are ideal '
       'simulated auxiliary instruments, not available native hardware controls. '
       'No general error correction, arbitrary auxiliary preparation, or advantage is claimed.')

@dataclass(frozen=True)
class Settings:
    theta_pi:float=.25
    leakage_pi:float=1.
    input_theta_pi:float=.5
    input_phi_pi:float=0.
    reference:bool=False
    vertex:int=0
    def validate(self):
        for key,lo,hi in (('theta_pi',-2,2),('leakage_pi',-2,2),('input_theta_pi',0,1),('input_phi_pi',-2,2)):
            v=getattr(self,key)
            if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError(f'{key} must be finite in [{lo},{hi}].')
        if type(self.reference)is not bool or type(self.vertex)is not int or not 0<=self.vertex<18:raise ValueError('Reference must be boolean; site label must be 0–17.')
        return self

def identity():
    verify_sources()
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in FILES}

def initial(s):
    if s.reference:return np.eye(2,dtype=complex)/np.sqrt(2)
    t=s.input_theta_pi*np.pi/2;p=s.input_phi_pi*np.pi
    return np.array([[np.cos(t)],[np.exp(1j*p)*np.sin(t)]])

def _physical_read(a):
    # Columns: reference then purification/measurement branch. Total mass is
    # retained, including subnormalized and zero measurement branches.
    ref=a.shape[1];v=rt.geometry().V.conj().T
    c=np.einsum('ab,brj->arj',v,a).reshape(3,6,ref,-1)
    code=c[:2].transpose(0,2,1,3).reshape(2*ref,-1)
    loss=c[2].transpose(1,0,2).reshape(ref,-1)
    return code@code.conj().T,loss@loss.conj().T

def _reference_read(c,loss):
    ref=c.shape[2];b=c.transpose(0,2,1,3).reshape(2*ref,-1)
    l=loss.reshape(ref,-1)
    return b@b.conj().T,l@l.conj().T

def _summary(rho,loss,target):
    ref=target.shape[1];local=rho.reshape(2,ref,2,ref).trace(axis1=1,axis2=3)
    m=dict(module=0,logical_density=local,**module_metrics(local,float(np.trace(loss).real)))
    vector=target.ravel()
    return dict(logical_density=rho,erasure_reference_density=loss,modules=[m],
                displayed_modules=[display_module(m)],
                input_overlap=float(np.vdot(vector,rho@vector).real),
                coherence=2*float(abs(local[0,1])),norm=float(np.trace(rho).real+np.trace(loss).real))

def _run(s,case,physical):
    target=initial(s);ref=target.shape[1];G=rt.geometry();E=G.E;eye6=np.eye(6)
    basis=eye6.astype(complex)
    if case=='Wrong Y measurement':basis[:2,:2]=np.array([[1,1],[1j,-1j]])/np.sqrt(2)
    theta=s.theta_pi*np.pi;correction=case in ('Correct record','Leakage control')
    history=[];elapsed=0.;observed=0.;branches=[]
    def snapshot(name,state,loss=None,weights=None,corrections=None):
        nonlocal observed
        start=time.perf_counter()
        rho,erasure=_physical_read(state) if physical else _reference_read(state,loss)
        row=_summary(rho,erasure,target);duration=time.perf_counter()-start;observed+=duration
        row.update(index=len(history),operation=dict(number=len(history),name=name,modules=[0],model_time=None),
                   execution_seconds=elapsed-sum(h['execution_seconds'] for h in history),
                   observation_seconds=observed-sum(h['observation_seconds'] for h in history),observation_elapsed=observed,
                   branch_probability=1.,branch_weights=weights or {},conditional_corrections=corrections or [],
                   state_bytes=state.nbytes+(0 if loss is None else loss.nbytes))
        history.append(row)
    start=time.perf_counter()
    if physical:
        c=np.zeros((2,6,ref,1),complex);c[:,0,:,0]=target;a=rt.encode(c,1).amplitudes
        X=np.zeros((6,6));X[0,1]=X[1,0]=1
        U=rt.propagator((1 if theta>=0 else -1)*(E@np.kron(Z,X)@E.conj().T),abs(theta))
    else:
        a=np.zeros((2,6,ref,1),complex);a[:,0,:,0]=target;loss=np.zeros((ref,1),complex)
    elapsed+=time.perf_counter()-start;snapshot('Initialize',a,None if physical else loss)
    start=time.perf_counter()
    if physical:a=np.einsum('ab,brj->arj',U,a)
    else:
        a[:,0,:,0]=np.cos(theta)*target;a[:,1,:,0]=-1j*np.sin(theta)*Z@target
    elapsed+=time.perf_counter()-start;snapshot('Write error record',a,None if physical else loss)
    if case=='Leakage control':
        start=time.perf_counter();d=np.exp(-1j*s.leakage_pi*np.pi)-1
        if physical:
            a=a.copy();a[s.vertex]*=1+d
        else:
            # Analytic channel for U_v=I+d|v><v|, independently of full propagation.
            # w=E*|v>; loss effect = |d|²(1-||w||²) w w*. Reference is retained.
            w=E[s.vertex].conj();flat=a.reshape(12,ref,1)
            amplitude=np.einsum('i,irj->rj',w.conj(),flat)
            loss=d*np.sqrt(float(G.P0[s.vertex,s.vertex]))*amplitude
            flat=flat+d*w[:,None,None]*amplitude[None,:,:];a=flat.reshape(2,6,ref,1)
        elapsed+=time.perf_counter()-start;snapshot('Site phase disturbance',a,None if physical else loss)
    if case=='Ignored record':return dict(snapshots=history,branches=[],final=history[-1],execution_seconds=elapsed,observation_seconds=observed)
    start=time.perf_counter()
    if physical:
        bs=[np.einsum('ab,brj->arj',E@np.kron(I2,np.outer(basis[:,j],basis[:,j].conj()))@E.conj().T,a) for j in range(6)]
        bs.append(np.einsum('ab,brj->arj',G.P0,a))
        weights={str(j) if j<6 else 'E':float(np.vdot(b,b).real) for j,b in enumerate(bs)}
        measured=np.concatenate(bs,axis=2)
    else:
        ks=[np.einsum('g,lgrj->lrj',basis[:,j].conj(),a) for j in range(6)]
        bs=[np.einsum('g,lrj->lgrj',basis[:,j],k) for j,k in enumerate(ks)]
        weights={str(j):float(np.vdot(k,k).real) for j,k in enumerate(ks)};weights['E']=float(np.vdot(loss,loss).real)
        measured=np.concatenate(bs,axis=3)
    elapsed+=time.perf_counter()-start;snapshot('Measure Y record' if case=='Wrong Y measurement' else 'Measure flag',measured,None if physical else loss,weights)
    start=time.perf_counter();events=[]
    for j in range(7):
        key=str(j) if j<6 else 'E';p=weights[key];channel=ClassicalChannel()
        event=channel.record('flag',key,weights,len(history),None,forced=True)
        apply=correction and channel.allows('flag',1)
        if apply:
            if physical:bs[j]=np.einsum('ab,brj->arj',E@np.kron(Z,eye6)@E.conj().T+G.P0,bs[j])
            else:bs[j]=np.einsum('ab,bgrj->agrj',Z,bs[j])
        elapsed+=time.perf_counter()-start;obs_start=time.perf_counter()
        if physical:r,e=_physical_read(bs[j])
        elif j<6:r,e=_reference_read(bs[j],np.zeros_like(loss))
        else:r,e=np.zeros((2*ref,2*ref),complex),loss@loss.conj().T
        # Never divide by a zero probability or drop its raw density block.
        b=dict(outcome=key,probability=p,event=event,correction='Z' if apply else 'I',
               weighted=_summary(r,e,target),conditional=None if p==0 else _summary(r/p,e/p,target))
        branches.append(b);events.append(dict(outcome=key,condition_key='flag',condition_value='1',applied=apply,operation='Z' if apply else 'I'))
        observed+=time.perf_counter()-obs_start;start=time.perf_counter()
    final=np.concatenate(bs,axis=2 if physical else 3)
    elapsed+=time.perf_counter()-start
    snapshot('Conditional Z' if correction else 'Record retained; no correction',final,None if physical else loss,weights,events)
    return dict(snapshots=history,branches=branches,final=history[-1],execution_seconds=elapsed,observation_seconds=observed)

def run(settings=None):
    s=(settings or Settings()).validate();source=identity();cases={}
    for case in CASES:
        p=_run(s,case,True);c=_run(s,case,False)
        error=max(float(np.max(abs(a[key]-b[key]))) for a,b in zip(p['snapshots'],c['snapshots']) for key in ('logical_density','erasure_reference_density'))
        cases[case]=dict(geometric=p,conventional=c,max_entry_difference=error)
    return dict(schema=SCHEMA,settings=asdict(s),source_identity=source,scope=SCOPE,cases=cases,
                execution_environment=dict(python=platform.python_version(),numpy=np.__version__,platform=platform.system(),
                  imported_runtime=Path(rt.__file__).resolve().relative_to(ROOT).as_posix()),
                definitions={**DEFINITIONS,'snapshots':'All deterministic operation boundaries; measurement branches are retained as a complete weighted ensemble, never sampled.',
                  'input_overlap':'Overlap with the initial pure logical+reference state. With the Bell reference this is channel entanglement fidelity. Erasure counts as failure.',
                  'time':'Compute and observation wall time are separate. Model time is null: physical instrument/control durations have not been established.',
                  'conventional':'The flag channel needs a qubit and a two-level flag. Leakage uses an explicit erasure output and reference; no geometric advantage. Implementation pads six flag slots for common recording.',
                  'seed':'No random sampling; every outcome is recorded with its Born weight. No seed is required.'})

def save_settings(path,settings):
    atomic_json(path,dict(schema='trioctagon-recovery-settings-v1',settings=asdict(settings.validate())))

def load_settings(path):
    d=read_json(path,65536)
    if set(d)!= {'schema','settings'} or d['schema']!='trioctagon-recovery-settings-v1':raise ValueError('Unsupported recovery settings schema.')
    return Settings(**d['settings']).validate()

def export(path,record):
    path=Path(path).with_suffix('.json');out=path.with_suffix('.csv')
    # Reuse the application's strict JSON, complex encoding and atomic writer.
    atomic_json(path,record)
    with out.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(('case','backend','operation','name','p0','p1','erasure','X','Y','Z','purity','code_mass','input_overlap','execution_seconds','observation_seconds'))
        for case,data in record['cases'].items():
            for backend in ('geometric','conventional'):
                for row in data[backend]['snapshots']:
                    m=row['modules'][0];w.writerow((case,backend,row['index'],row['operation']['name'],m['p0'],m['p1'],m['p_erasure'],*[m['bloch'][a] for a in 'XYZ'],m['purity'],m['code_mass'],row['input_overlap'],row['execution_seconds'],row['observation_seconds']))
    return path,out

def verify_record(path):
    stored=read_json(path,8*1024**2)
    if stored.get('schema')!=SCHEMA:raise ValueError('Unsupported recovery recording schema.')
    if stored.get('source_identity')!=identity():raise ValueError('Recovery computational source identity differs; preserve the original release to replay.')
    actual=jsonable(run(Settings(**stored['settings'])))
    # Conditional states of numerically zero branches are ill-conditioned.
    # Compare weighted blocks and exact outcome IDs, not normalized roundoff.
    def stable(value):
        if isinstance(value,dict):return {k:stable(v) for k,v in value.items() if k!='execution_environment' and not (k=='conditional' and value.get('probability',1.)<1e-24)}
        if isinstance(value,list):return [stable(v) for v in value]
        return value
    compare(deterministic(stable(actual)),deterministic(stable(stored)))
    return dict(passed=True,cases=len(CASES),scope='Source hashes and exact metadata; raw weighted density blocks within 2e-10. Timings, rounded displays and normalized zero-weight branch residuals excluded.')
