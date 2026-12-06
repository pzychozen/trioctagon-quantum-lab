"""Exact conditional pure states and bounded observation, using accepted gates."""
import copy,time
import numpy as np
from .engine import rt,fidelity
from .observations import module_metrics,pair_metrics,observe

# Conservative measured engineering envelope; see evidence/qk25/CAPACITY.json.
PURE_LIMIT=20
MAX_SELECTED_MODULES=8
MAX_SELECTED_PAIRS=8

def reduced(psi,n,targets):
    targets=tuple(targets)
    if len(set(targets))!=len(targets) or any(q<0 or q>=n for q in targets):raise ValueError('Invalid reduced-state targets.')
    z=np.asarray(psi).reshape((2,)*n).transpose(targets+tuple(q for q in range(n) if q not in targets)).reshape(2**len(targets),-1)
    return z@z.conj().T

def measure(psi,q,n,rng,forced=None):
    from .instruments import choose
    z=psi.reshape((2,)*n);zero=[slice(None)]*n;zero[q]=0;one=list(zero);one[q]=1
    weights={'0':float(np.sum(abs(z[tuple(zero)])**2)),'1':float(np.sum(abs(z[tuple(one)])**2)),'E':0.}
    outcome=choose(weights,rng,forced)
    result=psi.copy().reshape((2,)*n);result[tuple(one if outcome=='0' else zero)]=0
    result/=np.sqrt(weights[outcome])
    return result.reshape(-1),outcome,weights

def observations(psi,n,modules,pairs):
    needed=sorted(set(modules)|{q for pair in pairs for q in pair});locals={q:reduced(psi,n,(q,)) for q in needed}
    metrics={q:dict(module=q,logical_density=rho,**module_metrics(rho,0.)) for q,rho in locals.items()}
    out=[]
    for a,b in pairs:
        rho=reduced(psi,n,(a,b));sectors=np.zeros((3,3));sectors[:2,:2]=rho.diagonal().real.reshape(2,2)
        out.append(dict(modules=[a,b],logical_density=rho,joint_outcome_probabilities=sectors,**pair_metrics(rho,[metrics[a],metrics[b]])))
    return [metrics[q] for q in sorted(set(modules))],out

def record(session):
    s=session;n=s.doc.qubits;begin=time.perf_counter();profile=getattr(s.doc,'recording_profile','Full')
    if profile=='Full':
        rho=np.outer(s.psi,s.psi.conj());local=[reduced(s.psi,n,(q,)) for q in range(n)];modules,pairs=observe(None,rho,n,local,[0.]*n)
    else:
        rho=None;selected=getattr(s.doc,'selected_modules',[0]);pair_selection=getattr(s.doc,'selected_pairs',[])
        modules,pairs=observations(s.psi,n,selected,pair_selection);local=[m['logical_density'] for m in modules]
    snapshot=dict(index=s.index,backend=s.backend,model_time=s.model_time,elapsed=s.elapsed,last=s.last,logical=rho,local_logical=local,modules=modules,pairs=pairs,
        sites=[],physical_amplitudes=None,leakage=0.,local_erasure=[0.]*n,raw_local_erasure=[],norm=float(np.vdot(s.psi,s.psi).real),state_bytes=s.psi.nbytes,
        noise_bytes=0,noise_kind='Off',source_reference=s.source_reference.copy(),destination_fidelity=fidelity(s.source_reference,reduced(s.psi,n,(n-1,))),initialization_seconds=s.initialization_seconds,
        classical=copy.deepcopy(s.classical.values),measurements=copy.deepcopy(s.classical.events),branch_probability=s.classical.branch_probability,
        skipped=s.skipped,skip_reason=s.reason,communication_record=copy.deepcopy(s.communication),wait_duration=s.wait_time,messages=copy.deepcopy(s.messages),network_events=copy.deepcopy(s.events),
        route_decision=copy.deepcopy(s.route_decision),gap_policy_state=s.routing.snapshot() if s.routing else {},routing_seconds=s.routing_seconds,
        delivered_classical=[dict(module=q,key=k,value=v) for (q,k),v in sorted(s.available.items())],execution_scope='Exact conditional pure logical state; no geometric leakage/noise sector',
        logical_purity=1.,pending_messages=sum(not m['delivered'] for m in s.messages),recording_profile=profile,
        recording_scope='Full small-system logical densities' if profile=='Full' else 'Selected exact reductions; joint density/amplitudes intentionally not recorded, no history truncation')
    duration=time.perf_counter()-begin;s.observation_elapsed+=duration;snapshot.update(observation_seconds=duration,observation_elapsed=s.observation_elapsed)
    s.history.append(snapshot);return snapshot

def resource_guard(doc,backend):
    profile=getattr(doc,'recording_profile','Full');n=doc.qubits
    if profile not in ('Full','Selected'):raise ValueError('Recording profile must be Full or Selected.')
    if backend=='Pure-state logical':
        if n>PURE_LIMIT:raise ValueError(f'Measured pure-state envelope is {PURE_LIMIT} modules; architecture remains editable.')
        if profile=='Full' and n>6:raise ValueError('Full recording is limited to six modules; use Selected for larger pure-state networks.')
    elif profile!='Full':raise ValueError('Selected recording currently requires Pure-state logical execution.')
    if profile=='Selected':
        modules=getattr(doc,'selected_modules',[]);pairs=getattr(doc,'selected_pairs',[])
        if len(modules)>MAX_SELECTED_MODULES or len(pairs)>MAX_SELECTED_PAIRS or len(modules)!=len(set(modules)):raise ValueError('Selected recording supports at most eight unique modules and eight pairs.')
        if any(type(q)is not int or not 0<=q<n for q in modules) or any(len(p)!=2 or p[0]==p[1] or any(type(q)is not int or not 0<=q<n for q in p) for p in pairs):raise ValueError('Invalid observation selection.')
    return dict(state_bytes=(2**n)*16 if backend=='Pure-state logical' else None,profile=profile,limit=PURE_LIMIT)
