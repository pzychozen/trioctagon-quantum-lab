"""Circuit editor model and execution adapters for the unchanged QK20 runtime."""
from dataclasses import dataclass, field, asdict
from pathlib import Path
import hashlib, json, sys, time, copy
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'accepted_qk20'

def verify_sources(all_files=False):
    catalog=json.loads((ROOT/'provenance/PRESERVED_INPUTS.json').read_text())
    checked=0
    for row in catalog['files']:
        if not all_files and not row['path'].startswith('accepted_qk20/qk20/'):continue
        p=ROOT/row['path']
        if not p.resolve().is_relative_to(ROOT) or hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:
            raise RuntimeError('Accepted source integrity failed: '+row['path'])
        checked+=1
    return checked

verify_sources()
sys.path.insert(0,str(SOURCE))
from qk20 import runtime as rt, circuits as qc
if Path(rt.__file__).resolve()!=SOURCE/'qk20/runtime.py':raise RuntimeError('Unexpected QK20 import')

KINDS=('H','X','Y','Z','Rx','Ry','Rz','CX','CZ','Phase','Wait')
BACKENDS=('TriOctagon','Conventional')
NOISES=('Off','Symmetric','Broken symmetry')
AUXILIARIES=('Basis 0','Random pure','Maximally mixed','Matched uniform')
from .gate_catalog import NEW,extended,compile_gate,gate_dict
# Preserve the small legacy Observer selector; the main editor uses CATEGORIES.
EDITOR_KINDS=KINDS+('Measure',)

@dataclass
class Gate:
    kind:str='H'
    targets:tuple=(0,)
    angle:float=0.5 # multiples of pi
    duration:float=1.0 # per primitive, model units
    key:str='m'
    condition_key:str=''
    condition_value:int=1
    phi:float=0.
    lam:float=0.
    adjoint:bool=False
    matrix:list=field(default_factory=list)
    routes:dict=field(default_factory=dict)
    def compile(self,n):
        if extended(self):return compile_gate(self,n)
        if self.kind not in EDITOR_KINDS:raise ValueError('Unsupported gate: '+str(self.kind))
        count=0 if self.kind=='Wait' else 2 if self.kind in ('CX','CZ','Phase') else 1
        if len(self.targets)!=count or len(set(self.targets))!=count or any(type(q) is not int or not 0<=q<n for q in self.targets):
            raise ValueError(f'{self.kind} needs {count} distinct valid qubit(s). Q0 is the leftmost bit.')
        if not np.isfinite(self.angle) or abs(self.angle)>1000:raise ValueError('Angle must be finite and within ±1000 pi.')
        if not np.isfinite(self.duration) or not 0<self.duration<=100:raise ValueError('Primitive duration must be in (0, 100].')
        if self.kind=='Measure':return []
        t=tuple(self.targets);a=self.angle*np.pi
        if self.kind=='H':ops=qc.hadamard(*t)
        elif self.kind=='CX':ops=qc.cnot(*t)
        elif self.kind=='CZ':ops=qc.cz(*t)
        elif self.kind=='Phase':ops=[rt.Operation('entangle',t,a)]
        elif self.kind=='Wait':ops=[rt.Operation('dwell',(),0)]
        else:ops=[rt.Operation(self.kind[-1].upper(),t,a if self.kind.startswith('R') else np.pi)]
        return [rt.Operation(o.kind,o.targets,o.angle,self.duration) for o in ops]
    def label(self):
        return self.kind+('†' if self.adjoint else '')+(' '+','.join('Q'+str(q) for q in self.targets) if self.targets else '')+(f' ({self.angle:g}π)' if self.kind.startswith('R') or self.kind=='Phase' else '')

@dataclass
class Document:
    qubits:int=2
    gates:list=field(default_factory=list)
    name:str='Untitled circuit'
    initial:str='00'
    auxiliary:str='Random pure'
    seed:int=42
    noise:str='Off'
    strength:float=0.2
    noise_schedule:str='Sustained'
    input_theta:float=.37
    input_phi:float=.23
    branch:str='Sample'
    def validate(self):
        if type(self.qubits) is not int or self.qubits not in (1,2,3):raise ValueError('One to three qubits supported.')
        if not isinstance(self.name,str) or len(self.name)>120:raise ValueError('Circuit name is too long.')
        if len(self.gates)>128:raise ValueError('At most 128 editor gates supported.')
        if self.initial!='teleport' and self.initial!='+'*self.qubits and (len(self.initial)!=self.qubits or any(c not in '01' for c in self.initial)):
            raise ValueError('Initial state must be a bit string, or all +, of register length.')
        if self.auxiliary not in AUXILIARIES:raise ValueError('Unsupported auxiliary preset.')
        if type(self.seed) is not int or not 0<=self.seed<2**32:raise ValueError('Seed must be an integer from 0 to 2^32−1.')
        if self.noise not in NOISES or not np.isfinite(self.strength) or not 0<=self.strength<=10:raise ValueError('Noise strength must be finite and between 0 and 10.')
        if self.qubits==3 and self.noise!='Off' and self.strength>0:raise ValueError('Three-shell circuits support ideal execution only. Set noise to Off; noisy execution is limited to two shells.')
        if self.initial=='teleport' and self.qubits!=3:raise ValueError('Teleportation uses three shells.')
        if self.noise_schedule not in ('Sustained','First gate only'):raise ValueError('Unsupported noise schedule.')
        if not np.isfinite(self.input_theta) or not 0<=self.input_theta<=1 or not np.isfinite(self.input_phi):raise ValueError('Input theta/pi must be in [0,1]; phi/pi finite.')
        if self.branch not in ('Sample','00','01','10','11'):raise ValueError('Unknown measurement branch.')
        known=set()
        for g in self.gates:
            g.compile(self.qubits)
            if g.condition_key and (g.condition_key not in known or g.condition_value not in (0,1)):raise ValueError('A condition must refer to an earlier measurement and bit 0 or 1.')
            if g.kind in ('Measure','Reset'):
                if not isinstance(g.key,str) or not g.key.isidentifier() or len(g.key)>16 or g.key in known or g.condition_key:raise ValueError('Use a unique measurement name (up to 16 identifier characters); conditional measurements are unsupported.')
                known.add(g.key)
        return self
    def circuit(self):
        self.validate()
        if any(g.kind in ('Measure','Reset','Custom') or g.condition_key for g in self.gates):raise ValueError('Adaptive circuits must execute through Session; they are not a single unitary circuit.')
        return rt.Circuit(self.qubits,[o for g in self.gates for o in g.compile(self.qubits)],self.name)
    def costs(self):
        c=rt.Circuit(self.qubits,[o for g in self.gates for o in g.compile(self.qubits)]).costs()
        c['measurements']=sum(g.kind=='Measure' for g in self.gates);c['conditional_upper_bound']=True
        return c
    def save(self,path):
        self.validate();Path(path).write_text(json.dumps({'schema':'trioctagon-lab-circuit-v1',**asdict(self)},indent=2)+'\n',encoding='utf-8')
    @classmethod
    def load(cls,path):
        p=Path(path)
        if p.stat().st_size>256_000:raise ValueError('Circuit file exceeds 256 kB.')
        d=json.loads(p.read_text(encoding='utf-8'))
        if d.pop('schema',None)!='trioctagon-lab-circuit-v1':raise ValueError('Unsupported circuit format. Original qutrit circuits open in the Qutrit Lab.')
        d['gates']=[Gate(**{**g,'targets':tuple(g['targets'])}) for g in d['gates']]
        return cls(**d).validate()

def example(name):
    h=lambda q:Gate('H',(q,))
    x=lambda q:Gate('X',(q,))
    cx=lambda a,b:Gate('CX',(a,b))
    if name.startswith('Teleport'):
        gates=[h(1),cx(1,2),cx(0,1),h(0),Gate('Measure',(0,),key='source'),Gate('Measure',(1,),key='relay')]
        if name!='Teleport uncorrected':gates+=[Gate('X',(2,),condition_key='relay'),Gate('Z',(2,),condition_key='source')]
        return Document(3,gates,name,'teleport',auxiliary='Matched uniform')
    if name=='Bell':return Document(gates=[h(0),cx(0,1)],name=name)
    if name=='GHZ':return Document(3,[h(0),cx(0,1),cx(1,2)],name,'000')
    if name=='Entanglement reversal':return Document(gates=[h(0),cx(0,1),cx(0,1),h(0)],name=name)
    if name.startswith('Grover'):
        target=int(name[-2:],2);flips=[x(q) for q in range(2) if not(target>>(1-q))&1]
        hs=[h(0),h(1)];xs=[x(0),x(1)];cz=[Gate('CZ',(0,1))]
        return Document(gates=hs+flips+cz+flips+hs+xs+cz+xs+hs,name=name)
    return Document(gates=[],name='New circuit')

def fidelity(ideal,actual):
    """Squared Uhlmann fidelity against the subnormalized code block: leakage counts."""
    vals,vecs=np.linalg.eigh((ideal+ideal.conj().T)/2)
    root=(vecs*np.sqrt(np.maximum(vals,0)))@vecs.conj().T
    product=root@actual@root
    eig=np.linalg.eigvalsh((product+product.conj().T)/2)
    # Roundoff eigenvalues below the density tolerance do not contribute spurious sqrt noise.
    return float(np.sum(np.sqrt(np.where(eig>1e-13,eig,0)))**2)

def marginal(a,n,q):
    b=np.moveaxis(a.reshape((18,)*n+a.shape[1:]),q,0).reshape(18,-1)
    return b@b.conj().T

def noise_terms(doc):
    return noise_description(doc)[0]

def noise_description(doc):
    rng=np.random.default_rng(doc.seed+1);terms=[];rows=[];geom=rt.geometry()
    for q in range(doc.qubits):
        h=np.diag(rng.normal(size=18)).astype(complex)
        for a,b in geom.data['edges']:
            z=rng.normal()+1j*rng.normal();h[a,b]=z;h[b,a]=z.conjugate()
        averaged=geom.twirl(h);raw_norm=float(np.linalg.norm(h,2));averaged_norm=float(np.linalg.norm(averaged,2))
        selected=averaged if doc.noise=='Symmetric' else h
        scale=doc.strength/float(np.linalg.norm(selected,2)) if doc.noise!='Off' else 0.
        applied=scale*selected;terms.append(applied)
        denom=np.linalg.norm(applied,'fro')
        rows.append(dict(shell=q,raw_norm=raw_norm,averaged_norm=averaged_norm,rescale=scale,applied_norm=float(np.linalg.norm(applied,2)),
                         symmetry_breaking=float(np.linalg.norm(applied-geom.twirl(applied),'fro')/denom) if denom>0 else 0.))
    return terms,rows

def storage_document(intervals=24,duration=.5,noise='Off',once=False,qubits=2):
    if type(intervals) is not int or not 1<=intervals<=128:raise ValueError('Use 1–128 storage intervals.')
    return Document(qubits,[Gate('Wait',(),duration=duration) for _ in range(intervals)],'Storage experiment','+'*qubits,
                    auxiliary='Matched uniform',noise=noise,noise_schedule='First gate only' if once else 'Sustained').validate()

class Session:
    """Owned by a single worker. UI consumes immutable snapshots only.

    Static seeded noise acts during every primitive (including Wait). Logical
    execution is the ideal reference, not a surrogate 18-site noise model.
    """
    def __init__(self,doc,backend='TriOctagon',gauge=None,encoded_state=None,logical_state=None,forced_outcomes=None):
        initialized_at=time.perf_counter()
        from .instruments import ClassicalChannel,logical_reduction
        self.doc=doc.validate();self.backend=backend;self.index=0;self.elapsed=0.;self.model_time=0.;self.last=None
        self.classical=ClassicalChannel();self.rng=np.random.default_rng(doc.seed+77);self.forced_outcomes=forced_outcomes or {}
        if doc.branch!='Sample':self.forced_outcomes={**self.forced_outcomes,**dict(zip(('source','relay'),doc.branch))}
        self.skipped=False;self.noise_rows=[];self.history=[];self.active_noise=False
        if backend not in BACKENDS:raise ValueError('Unknown backend.')
        n=doc.qubits
        if doc.initial=='teleport':
            v=np.array([np.cos(doc.input_theta*np.pi/2),np.exp(1j*doc.input_phi*np.pi)*np.sin(doc.input_theta*np.pi/2)])
            logical=np.kron(v,[1,0,0,0])
        else:logical=np.ones(2**n,complex)/np.sqrt(2**n) if doc.initial=='+'*n else np.eye(2**n,dtype=complex)[:,int(doc.initial,2)]
        if logical_state is not None:logical=np.asarray(logical_state,complex)
        self.ideal=np.outer(logical,logical.conj()) if logical.ndim==1 else logical.copy();self.rho=self.ideal.copy();self.state=None;self.hnoise=None
        if self.ideal.ndim!=2 or self.ideal.shape[0]!=self.ideal.shape[1] or self.ideal.shape[0]%(2**n) or not np.all(np.isfinite(self.ideal)):
            raise ValueError('Logical input must be a finite state on the declared qubits and optional reference.')
        if np.max(abs(self.ideal-self.ideal.conj().T))>rt.TOL or abs(np.trace(self.ideal)-1)>rt.TOL or np.linalg.eigvalsh(self.ideal).min()<-rt.TOL:
            raise ValueError('Logical input must be normalized and positive Hermitian.')
        if backend=='TriOctagon':
            if gauge is None and doc.auxiliary=='Random pure':
                rng=np.random.default_rng(doc.seed);gauge=rng.normal(size=6**n)+1j*rng.normal(size=6**n);gauge/=np.linalg.norm(gauge)
            elif gauge is None and doc.auxiliary=='Maximally mixed':gauge=np.eye(6**n)/(6**n)
            elif gauge is None and doc.auxiliary=='Matched uniform':gauge=np.ones(6**n)/np.sqrt(6**n)
            self.state=encoded_state if encoded_state is not None else rt.initialize(logical,n,gauge)
            if self.state.qubits!=n:raise ValueError('Encoded state register size mismatch.')
            if encoded_state is not None:
                self.ideal=rt.decode(self.state)['logical']
                # Normalize the reference target only; never the physical state or readout.
                mass=float(np.trace(self.ideal).real)
                if mass>1e-13:self.ideal=self.ideal/mass
                self.rho=self.ideal.copy()
            terms,self.noise_rows=noise_description(doc)
            if doc.noise!='Off' and doc.strength>0:self.hnoise=rt.local_noise(terms,n)
        elif encoded_state is not None:raise ValueError('Physical encoded states require TriOctagon execution.')
        self.initialization_bytes=0 if self.state is None else self.state.amplitudes.nbytes
        self.total_noise_norm=0. if self.hnoise is None else float(np.max(abs(np.linalg.eigvalsh(self.hnoise))))
        self.source_reference=logical_reduction(self.ideal,n,0)
        self.initialization_seconds=time.perf_counter()-initialized_at
        self.history.append(self.snapshot())
    def step(self):
        from .instruments import measure_physical,measure_logical,logical_branch
        if self.index>=len(self.doc.gates):return self.snapshot()
        start=time.perf_counter();g=self.doc.gates[self.index]
        if g.kind=='Custom':raise ValueError('Custom matrices require the ideal network/Computing CPU backend.')
        if g.kind=='Reset' and self.hnoise is not None:raise ValueError('Reset is verified for ideal instruments only. Disable noise for reset; no noisy instrument model is supplied.')
        c=rt.Circuit(self.doc.qubits,g.compile(self.doc.qubits),g.label())
        self.skipped=not self.classical.allows(g.condition_key,g.condition_value)
        self.active_noise=self.hnoise is not None and (self.doc.noise_schedule=='Sustained' or self.index==0) and not self.skipped and g.kind!='Measure'
        if g.kind in ('Measure','Reset'):
            forced=self.forced_outcomes.get(g.key)
            if self.state is not None:self.state,outcome,weights=measure_physical(self.state,g.targets[0],self.rng,forced)
            else:self.rho,outcome,weights=measure_logical(self.rho,g.targets[0],self.doc.qubits,self.rng,forced)
            self.ideal,_=logical_branch(self.ideal,g.targets[0],self.doc.qubits,outcome)
            self.classical.record(g.key,outcome,weights,self.index+1,self.model_time,forced is not None)
            if g.kind=='Reset':
                self.model_time+=g.duration
                if outcome=='1':
                    correction=rt.Circuit(self.doc.qubits,Gate('X',g.targets,duration=g.duration).compile(self.doc.qubits))
                    self.ideal=rt.logical_execute(self.ideal,correction)
                    if self.state is None:self.rho=rt.logical_execute(self.rho,correction)
                    else:self.state,_=rt.execute(self.state,correction)
                    self.model_time+=g.duration
        elif not self.skipped:
            self.ideal=rt.logical_execute(self.ideal,c)
            if self.state is None:self.rho=self.ideal.copy()
            else:
                noise=() if not self.active_noise else (rt.NoiseInterval(0.,sum(o.duration for o in c.operations),self.hnoise),)
                self.state,_=rt.execute(self.state,c,noise,require_symmetric=self.doc.noise!='Broken symmetry')
            self.model_time+=sum(o.duration for o in c.operations)
        self.index+=1;self.last=g
        self.elapsed+=time.perf_counter()-start
        snap=self.snapshot();self.history.append(copy.deepcopy(snap));return snap
    def snapshot(self):
        observed_at=time.perf_counter()
        from .instruments import stable_erasure,logical_reduction,physical_reduction
        from .observations import observe
        sites=[];physical_phase=None
        local_leak=[];raw_local=[];raw_leak=0.
        if self.state is not None:
            decoded=rt.decode(self.state);rho=decoded['logical'];raw_leak=decoded['leakage'];norm=decoded['norm']
            leak,local_leak=stable_erasure(self.state)
            sites=[marginal(self.state.amplitudes,self.doc.qubits,q) for q in range(self.doc.qubits)]
            raw_local=[float(np.trace(rt.geometry().P0@m).real) for m in sites]
            state_bytes=self.state.amplitudes.nbytes
            if self.doc.qubits==1 and self.state.amplitudes.shape[1:]==(1,1):physical_phase=self.state.amplitudes[:,0,0].copy()
        else:rho=self.rho;leak=0.;norm=float(np.trace(rho).real);state_bytes=rho.nbytes
        ref=rho.shape[0]//(2**self.doc.qubits)
        logical=rho.reshape(2**self.doc.qubits,ref,2**self.doc.qubits,ref).trace(axis1=1,axis2=3)
        local_logical=[physical_reduction(self.state,q) if self.state is not None else logical_reduction(rho,self.doc.qubits,q) for q in range(self.doc.qubits)]
        destination=local_logical[-1]
        modules,pairs=observe(self.state,rho,self.doc.qubits,local_logical,local_leak)
        noise_rows=copy.deepcopy(self.noise_rows)
        for row in noise_rows:row['active_norm']=row['applied_norm'] if self.active_noise else 0.
        return dict(index=self.index,backend=self.backend,logical=logical.copy(),ideal=self.ideal.copy(),sites=sites,physical_amplitudes=physical_phase,
                    leakage=leak,norm=norm,fidelity=fidelity(self.ideal,rho),elapsed=self.elapsed,model_time=self.model_time,state_bytes=state_bytes,
                    noise_bytes=0 if self.hnoise is None else self.hnoise.nbytes,last=self.last,
                    noise_strength=self.doc.strength if self.active_noise else 0.,noise_kind=self.doc.noise if self.active_noise else 'Off',
                    total_noise_norm=self.total_noise_norm if self.active_noise else 0.,configured_total_noise_norm=self.total_noise_norm,
                    local_erasure=local_leak,raw_local_erasure=raw_local,raw_total_erasure=raw_leak,noise_fields=noise_rows,
                    symmetry_breaking=max((r['symmetry_breaking'] for r in noise_rows),default=0.) if self.active_noise else 0.,
                    state_mirror_distance=[float(np.linalg.norm(m-rt.geometry().F@m@rt.geometry().F,'fro')) for m in sites],
                    classical=copy.deepcopy(self.classical.values),measurements=copy.deepcopy(self.classical.events),
                    branch_probability=self.classical.branch_probability,erasure_event=any(e['erasure'] for e in self.classical.events),
                    skipped=self.skipped,local_logical=local_logical,source_reference=self.source_reference.copy(),
                    modules=modules,pairs=pairs,initialization_seconds=self.initialization_seconds,
                    observation_seconds=time.perf_counter()-observed_at,
                    destination_fidelity=fidelity(self.source_reference,destination))

def run(doc,backend='TriOctagon',**kwargs):
    s=Session(doc,backend,**kwargs)
    while s.index<len(doc.gates):s.step()
    return s.snapshot()

def compare(doc):
    logical=run(doc,'Conventional');geometric=run(doc,'TriOctagon')
    return dict(conventional=logical,trioctagon=geometric,
                max_entry_error=float(np.max(abs(logical['logical']-geometric['logical']))),
                fidelity=fidelity(logical['logical'],geometric['logical']))

def compare_histories(doc):
    runs={}
    for mode in NOISES:
        d=copy.deepcopy(doc);d.noise=mode;d.validate();s=Session(d)
        while s.index<len(d.gates):s.step()
        runs[mode]=s.history
    return runs

def jsonable(obj):
    if isinstance(obj,np.ndarray):return {'real':obj.real.tolist(),'imag':obj.imag.tolist()} if np.iscomplexobj(obj) else obj.tolist()
    if isinstance(obj,np.generic):return obj.item()
    if isinstance(obj,Gate):return asdict(obj)
    if isinstance(obj,dict):return {k:jsonable(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [jsonable(v) for v in obj]
    return obj
