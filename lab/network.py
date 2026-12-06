"""Bounded network orchestration using accepted gates, instruments and observations.

Logical networks retain one joint density matrix (at most 64x64). The optional
geometric backend retains the accepted one-to-three-shell boundary. No state
factorization, invented transport dynamics or noisy-network extension is used.
"""
from dataclasses import dataclass,field,asdict
from pathlib import Path
import copy,json,math,time
import numpy as np
from .engine import Gate,rt,fidelity,marginal
from .instruments import (ClassicalChannel,measure_logical,measure_physical,
                         logical_reduction,physical_reduction,stable_erasure)
from .observations import observe

LOGICAL='Logical network'
GEOMETRIC='TriOctagon geometric'
PURE='Pure-state logical'
NETWORK_BACKENDS=(LOGICAL,GEOMETRIC,PURE)
SPECIAL=('Send','Await','Disturb')

@dataclass
class Link:
    source:int
    target:int
    delay:float=2.
    rule:str='fixed'
    speed:float=1.

@dataclass
class NetworkGate(Gate):
    route:str=''
    operation_id:str=''
    def compile(self,n):
        if self.kind in SPECIAL:
            from .gate_catalog import extended
            if extended(self):raise ValueError('Communication/disturbance operations do not accept adjoints, custom matrices, U parameters or composite route maps.')
            count=2 if self.kind=='Send' else 1
            if len(self.targets)!=count or len(set(self.targets))!=count or any(type(q) is not int or not 0<=q<n for q in self.targets):
                raise ValueError(self.kind+' has invalid module targets.')
            if not np.isfinite(self.angle) or abs(self.angle)>1000 or not np.isfinite(self.duration) or not 0<self.duration<=100:
                raise ValueError('Finite bounded angle and positive duration required.')
            if self.condition_key:raise ValueError('Send, Await and Disturb cannot have a conditional modifier.')
            return Gate('Rz',self.targets,self.angle,self.duration).compile(n) if self.kind=='Disturb' else []
        return super().compile(n)


def layout(n,kind):
    if kind=='Linear':return [[.12+.76*i/max(1,n-1),.48] for i in range(n)]
    # A triangular arrangement means three corners with additional nodes on its sides.
    if kind=='Triangular':
        corners=np.array([[.5,.15],[.86,.78],[.14,.78]])
        return [(corners[int(3*i/n)]*(1-(3*i/n)%1)+corners[(int(3*i/n)+1)%3]*((3*i/n)%1)).tolist() for i in range(n)]
    if kind=='Ring':return [[.5+.36*math.cos(-math.pi/2+2*math.pi*i/n),.48+.34*math.sin(-math.pi/2+2*math.pi*i/n)] for i in range(n)]
    raise ValueError('Unknown arrangement.')


@dataclass
class NetworkDocument:
    qubits:int=3
    gates:list=field(default_factory=list)
    name:str='New network'
    initial:str='000'
    seed:int=42
    auxiliary:str='Matched uniform'
    input_theta:float=.37
    input_phi:float=.23
    quantum_links:list=field(default_factory=lambda:[[0,1],[1,2]])
    classical_links:list=field(default_factory=lambda:[Link(0,1),Link(1,0),Link(1,2),Link(2,1)])
    positions:list=field(default_factory=lambda:layout(3,'Linear'))
    arrangement:str='Linear'
    forced_outcomes:dict=field(default_factory=dict)
    disconnected_control:bool=False
    noise:str='Off'
    notes:str=''
    def validate(self):
        n=self.qubits
        if type(n) is not int or not 1<=n<=64:raise ValueError('Workspace supports one to 64 modules; execution limits are checked separately.')
        if self.noise!='Off':raise ValueError('Network execution is ideal. General noisy networks are unsupported.')
        if not isinstance(self.name,str) or len(self.name)>120 or len(self.gates)>getattr(self,'schedule_limit',160):raise ValueError('Schedule exceeds its declared bounded operation limit.')
        if self.initial not in ('source','+'*n) and (len(self.initial)!=n or any(c not in '01' for c in self.initial)):raise ValueError('Use source, all +, or a register-length bit string.')
        if type(self.seed) is not int or not 0<=self.seed<2**32:raise ValueError('Seed must be an integer in [0,2^32).')
        if self.auxiliary not in ('Basis 0','Matched uniform','Random pure'):raise ValueError('Network geometric auxiliary: Basis 0, Matched uniform or Random pure.')
        if not np.isfinite(self.input_theta) or not 0<=self.input_theta<=1 or not np.isfinite(self.input_phi):raise ValueError('Invalid source angles.')
        if len(self.positions)!=n or np.shape(self.positions) not in ((n,2),(n,3)) or not np.all(np.isfinite(self.positions)):raise ValueError('Positions must have two or three finite coordinates.')
        quantum=set(); classical=set()
        for edge in self.quantum_links:
            if len(edge)!=2 or len(set(edge))!=2 or any(type(q) is not int or not 0<=q<n for q in edge):raise ValueError('Invalid quantum link.')
            key=tuple(sorted(edge))
            if key in quantum:raise ValueError('Duplicate quantum link.')
            quantum.add(key)
        for link in self.classical_links:
            if type(link.source) is not int or type(link.target) is not int or not 0<=link.source<n or not 0<=link.target<n or link.source==link.target or not np.isfinite(link.delay) or not 0<=link.delay<=1000:raise ValueError('Invalid directed classical link or delay.')
            key=(link.source,link.target)
            if key in classical:raise ValueError('Duplicate directed classical link.')
            classical.add(key)
        known=set()
        for g in self.gates:
            g.compile(n)
            if g.route and not hasattr(self,'connections'):raise ValueError('Explicit routes require a version-3 connection document.')
            if g.condition_key and (g.condition_key not in known or g.condition_value not in (0,1)):raise ValueError('Condition must refer to an earlier measurement and bit 0 or 1.')
            if g.kind in ('Measure','Reset'):
                if not isinstance(g.key,str) or not g.key.isidentifier() or len(g.key)>16 or g.key in known or g.condition_key:raise ValueError('Measurement keys must be unique identifiers (max 16 characters).')
                known.add(g.key)
            if g.kind in ('Send','Await') and g.key not in known:raise ValueError('Message key must refer to an earlier measurement.')
        if any(k not in known or v not in ('0','1','E') for k,v in self.forced_outcomes.items()):raise ValueError('Forced outcomes must name declared measurements.')
        return self
    def save(self,path):
        self.validate();Path(path).write_text(json.dumps(dict(schema='qk23-network-v1',**asdict(self)),indent=2)+'\n',encoding='utf-8')
    @classmethod
    def load(cls,path):
        p=Path(path)
        if p.stat().st_size>256000:raise ValueError('Network document exceeds 256 kB.')
        data=json.loads(p.read_text(encoding='utf-8'))
        if data.pop('schema',None)!='qk23-network-v1':raise ValueError('Not a QK23 network document.')
        data['gates']=[NetworkGate(**{**g,'targets':tuple(g['targets'])}) for g in data['gates']]
        data['classical_links']=[Link(**x) for x in data['classical_links']]
        return cls(**data).validate()


class NetworkSession:
    def __init__(self,doc,backend=LOGICAL):
        started=time.perf_counter();self.doc=copy.deepcopy(doc).validate();n=doc.qubits
        if backend not in NETWORK_BACKENDS:raise ValueError('Unknown network backend.')
        if backend!=PURE and n>6:raise ValueError('This architecture can be edited and saved, but density execution is limited to six logical modules. No partial simulation is performed.')
        from .scalable import resource_guard
        resource_guard(doc,backend)
        if backend==GEOMETRIC and n>3:raise ValueError('Full geometric execution supports at most three ideal shells. Select Logical network for four to six modules.')
        if hasattr(doc,'node_types'):
            from .network_interfaces import validate_units
            validate_units(doc,backend)
        self.backend=backend;self.index=0;self.model_time=0.;self.elapsed=0.;self.observation_elapsed=0.;self.history=[]
        self.last=None;self.skipped=False;self.reason='';self.communication=None;self.wait_time=0.
        self.classical=ClassicalChannel();self.available={};self.messages=[];self.events=[];self.state=None
        self.routing=None;self.route_decision=None;self.routing_seconds=0.
        if hasattr(self.doc,'connections'):
            from .connections import RoutingState
            self.routing=RoutingState(self.doc)
        self.rng=np.random.default_rng(doc.seed+77)
        if doc.initial=='source':
            psi=np.array([np.cos(doc.input_theta*np.pi/2),np.exp(1j*doc.input_phi*np.pi)*np.sin(doc.input_theta*np.pi/2)])
            rest=np.zeros(2**(n-1));rest[0]=1;initial=np.kron(psi,rest)
        elif doc.initial=='+'*n:initial=np.ones(2**n)/np.sqrt(2**n)
        else:initial=np.zeros(2**n);initial[int(doc.initial,2)]=1
        if getattr(doc,'initial_states',None):
            kets=[]
            for q,node_id in enumerate(doc.node_ids):
                if node_id in doc.initial_states:
                    angles=doc.initial_states[node_id];t=angles['theta_pi'];p=angles['phi_pi']
                    ket=np.array([np.cos(t*np.pi/2),np.exp(1j*p*np.pi)*np.sin(t*np.pi/2)])
                elif doc.initial=='source' and q==0:ket=psi
                elif doc.initial=='+'*n:ket=np.ones(2)/np.sqrt(2)
                else:ket=np.eye(2)[:,int(doc.initial[q]) if doc.initial!='source' else 0]
                kets.append(ket)
            initial=kets[0]
            for ket in kets[1:]:initial=np.kron(initial,ket)
        self.psi=initial.astype(complex) if backend==PURE else None
        self.rho=None if backend==PURE else np.outer(initial,initial.conj()).astype(complex)
        if backend==PURE:
            from .scalable import reduced
            self.source_reference=reduced(self.psi,n,(0,))
        else:self.source_reference=logical_reduction(self.rho,n,0)
        if backend==GEOMETRIC:
            gauge=None
            if doc.auxiliary=='Matched uniform':gauge=np.ones(6**n)/np.sqrt(6**n)
            if doc.auxiliary=='Random pure':
                rng=np.random.default_rng(doc.seed);gauge=rng.normal(size=6**n)+1j*rng.normal(size=6**n);gauge/=np.linalg.norm(gauge)
            self.state=rt.initialize(initial,n,gauge)
        self.initialization_seconds=time.perf_counter()-started
        self._record()

    def _event(self,kind,when=None,**fields):
        self.events.append(dict(kind=kind,model_time=self.model_time if when is None else when,operation=self.index+1,**fields))

    def _advance(self,end):
        for message in sorted(self.messages,key=lambda m:(m['arrival_time'],m['id'])):
            if not message['delivered'] and message['arrival_time']<=end+1e-12:
                message['delivered']=True;self.available[(message['target'],message['key'])]=message['value']
                self._event('arrival',message['arrival_time'],message_id=message['id'],key=message['key'],source=message['source'],target=message['target'],value=message['value'])
        self.model_time=end

    def _wait_for(self,requests):
        arrival=self.model_time
        for module,key in requests:
            if (module,key) in self.available:continue
            pending=[m for m in self.messages if m['target']==module and m['key']==key]
            if not pending:return False
            arrival=max(arrival,min(m['arrival_time'] for m in pending))
        if arrival>self.model_time:
            self.wait_time+=arrival-self.model_time;self._event('waiting',until=arrival,requests=[list(x) for x in requests])
            self._advance(arrival)
        return True

    def _unavailable(self,reason):
        if not self.doc.disconnected_control:raise ValueError(reason+' Execution paused; no quantum state was changed by this operation.')
        self.skipped=True;self.reason=reason;self._event('disconnected_control_skip',reason=reason)

    def step(self):
        if self.index>=len(self.doc.gates):return self.history[-1]
        started=time.perf_counter();g=self.doc.gates[self.index];n=self.doc.qubits
        self.last=g;self.skipped=False;self.reason='';self.communication=None;self.wait_time=0.
        self.route_decision=None
        if self.routing is None and g.kind in ('CX','CZ','Phase') and tuple(sorted(g.targets)) not in {tuple(sorted(x)) for x in self.doc.quantum_links}:
            self._unavailable('Missing quantum link '+str(g.targets))
        if not self.skipped and g.kind=='Send':
            src,dst=g.targets;link=next((x for x in self.doc.classical_links if (x.source,x.target)==(src,dst)),None)
            if link is None:self._unavailable('Missing classical link '+str(g.targets))
            elif not self._wait_for([(src,g.key)]):self._unavailable(f'Q{src} has not received measurement {g.key}')
            if not self.skipped:
                from .network_interfaces import communication_delay
                delay=communication_delay(link,self.doc.positions)
                message=dict(id=len(self.messages),key=g.key,source=src,target=dst,value=self.available[(src,g.key)],sent_time=self.model_time,delay=delay,rule=link.rule,arrival_time=self.model_time+delay,delivered=False)
                self.messages.append(message);self._event('send',message_id=message['id'],key=g.key,source=src,target=dst,value=message['value'],arrival_time=message['arrival_time'])
                self.communication=copy.deepcopy(message);self._advance(self.model_time)
        elif not self.skipped and g.kind=='Await':
            if not self._wait_for([(g.targets[0],g.key)]):self._unavailable(f'No scheduled message {g.key} for Q{g.targets[0]}')
        elif not self.skipped:
            if g.condition_key:
                if not self._wait_for([(q,g.condition_key) for q in g.targets]):self._unavailable('Conditional gate has no delivered or scheduled message '+g.condition_key)
                if not self.skipped:
                    values=[self.available[(q,g.condition_key)] for q in g.targets]
                    self.skipped=any(value!=str(g.condition_value) for value in values)
                    self.reason='Condition false' if self.skipped else ''
                    self.communication=dict(key=g.condition_key,destination_modules=list(g.targets),received_values=values,required_value=str(g.condition_value),correction_applied=not self.skipped,wait_duration=self.wait_time)
                    self._event('conditional',key=g.condition_key,targets=list(g.targets),applied=not self.skipped,received_values=values)
            from .gate_catalog import extended
            if not self.skipped and extended(g):
                from .composite import execute_network
                execute_network(self,g)
                self.index+=1;self.elapsed+=time.perf_counter()-started
                return self._record()
            chosen=None
            if self.routing is not None and g.kind in ('CX','CZ','Phase'):
                if self.skipped:self.route_decision=dict(status='skipped',requested=g.route or 'Auto',reason=self.reason,policy_before=self.routing.snapshot(),policy_after=self.routing.snapshot())
                else:
                    from .connections import RouteError
                    began=time.perf_counter()
                    try:chosen=self.routing.resolve(g,self.index+1,self.model_time)
                    except RouteError as exc:
                        self.route_decision=copy.deepcopy(exc.decision)
                        targets={self.doc.node_ids[q] for q in g.targets}
                        absent=not any({c.source,c.target}==targets for c in self.doc.connections)
                        if self.doc.disconnected_control and absent and not g.route:self._unavailable(str(exc))
                        else:
                            self.elapsed+=time.perf_counter()-started
                            raise
                    finally:self.routing_seconds+=time.perf_counter()-began
            if not self.skipped and g.kind=='Measure':
                forced=self.doc.forced_outcomes.get(g.key)
                if self.psi is not None:
                    from .scalable import measure
                    self.psi,outcome,weights=measure(self.psi,g.targets[0],n,self.rng,forced)
                elif self.state is None:self.rho,outcome,weights=measure_logical(self.rho,g.targets[0],n,self.rng,forced)
                else:
                    self.state,outcome,weights=measure_physical(self.state,g.targets[0],self.rng,forced)
                    self.rho=rt.decode(self.state)['logical']
                self.classical.record(g.key,outcome,weights,self.index+1,self.model_time,forced is not None)
                self.available[(g.targets[0],g.key)]=outcome
                self._event('measurement',module=g.targets[0],key=g.key,outcome=outcome,probabilities=weights)
            elif not self.skipped:
                operations=g.compile(n)
                if self.psi is not None:
                    for o in operations:self.psi=rt.ideal_step(self.psi[:,None],o,n,logical=True)[:,0]
                elif self.state is None:
                    for o in operations:
                        left=rt.ideal_step(self.rho,o,n,logical=True)
                        self.rho=rt.ideal_step(left.conj().T,o,n,logical=True).conj().T
                else:self.state,_=rt.execute(self.state,rt.Circuit(n,operations,g.label()))
                self._advance(self.model_time+sum(o.duration for o in operations))
                if chosen is not None:
                    began=time.perf_counter();transitions=self.routing.completed(chosen,self.index+1,self.model_time)
                    self.route_decision=copy.deepcopy(self.routing.last);self.routing_seconds+=time.perf_counter()-began
                    self._event('quantum_route',connection_id=chosen.id,connection_type=chosen.kind,source=chosen.source,target=chosen.target,source_port=chosen.source_port,target_port=chosen.target_port)
                    for transition in transitions:self._event('gap_policy_advance',**{k:v for k,v in transition.items() if k not in ('operation','model_time')})
                if g.kind=='Disturb':self._event('local_phase_kick',module=g.targets[0],angle_pi=g.angle,interpretation='coherent logical Rz perturbation, not site noise or decoherence')
        self.index+=1;self.elapsed+=time.perf_counter()-started
        return self._record()

    def _record(self):
        if self.psi is not None:
            from .scalable import record
            return record(self)
        begin=time.perf_counter();n=self.doc.qubits;sites=[];raw=[]
        if self.state is None:
            rho=self.rho;leak=0.;local_erasure=[0.]*n
            local=[logical_reduction(rho,n,q) for q in range(n)]
            state_bytes=rho.nbytes
        else:
            decoded=rt.decode(self.state);rho=decoded['logical'];leak,local_erasure=stable_erasure(self.state)
            local=[physical_reduction(self.state,q) for q in range(n)]
            sites=[marginal(self.state.amplitudes,n,q) for q in range(n)]
            raw=[float(np.trace(rt.geometry().P0@m).real) for m in sites];state_bytes=self.state.amplitudes.nbytes
        modules,pairs=observe(self.state,rho,n,local,local_erasure)
        snapshot=dict(index=self.index,backend=self.backend,model_time=self.model_time,elapsed=self.elapsed,last=self.last,
             logical=rho.copy(),local_logical=local,modules=modules,pairs=pairs,sites=sites,physical_amplitudes=None,
             leakage=leak,local_erasure=local_erasure,raw_local_erasure=raw,norm=float(np.trace(rho).real) if self.state is None else float(np.vdot(self.state.amplitudes,self.state.amplitudes).real),
             state_bytes=state_bytes,noise_bytes=0,noise_kind='Off',source_reference=self.source_reference.copy(),
             destination_fidelity=fidelity(self.source_reference,local[-1]),initialization_seconds=self.initialization_seconds,
             classical=copy.deepcopy(self.classical.values),measurements=copy.deepcopy(self.classical.events),branch_probability=self.classical.branch_probability,
             skipped=self.skipped,skip_reason=self.reason,communication_record=copy.deepcopy(self.communication),wait_duration=self.wait_time,
             messages=copy.deepcopy(self.messages),network_events=copy.deepcopy(self.events),
             route_decision=copy.deepcopy(self.route_decision),gap_policy_state=self.routing.snapshot() if self.routing else {},routing_seconds=self.routing_seconds,
             delivered_classical=[dict(module=q,key=k,value=v) for (q,k),v in sorted(self.available.items())],
             execution_scope='Joint logical density; no geometric state, physical noise or leakage model' if self.state is None else 'Accepted full geometric ideal execution; hypothetical direct controls',
             logical_purity=float(np.trace(rho@rho).real),pending_messages=sum(not m['delivered'] for m in self.messages))
        duration=time.perf_counter()-begin;self.observation_elapsed+=duration
        snapshot['observation_seconds']=duration;snapshot['observation_elapsed']=self.observation_elapsed
        self.history.append(snapshot)
        return snapshot


DEMO_NAMES=('Transfer through intermediates','Teleportation','Entanglement swapping','Sequential teleportation','Localized phase disturbance','Six-module GHZ')
CONTROL_NAMES=('Corrected / connected','Uncorrected','Disconnected quantum','Disconnected classical','No disturbance')

def demonstration(name,control='Corrected / connected',n=None):
    if name not in DEMO_NAMES or control not in CONTROL_NAMES:raise ValueError('Unknown demonstration or control.')
    count={'Transfer through intermediates':6,'Teleportation':3,'Entanglement swapping':4,'Sequential teleportation':5,'Localized phase disturbance':3,'Six-module GHZ':6}[name]
    if n is not None:
        if name!='Transfer through intermediates' or not 3<=n<=6:raise ValueError('Only transfer demo takes a 3–6 module size override.')
        count=n
    d=NetworkDocument(qubits=count,name=name+' — '+control,initial='0'*count,positions=layout(count,'Linear'),quantum_links=[[i,i+1] for i in range(count-1)],classical_links=[Link(i,j) for i in range(count-1) for i,j in ((i,i+1),(i+1,i))])
    def add(kind,*targets,**kw):d.gates.append(NetworkGate(kind,tuple(targets),**kw))
    def swap(a,b):add('CX',a,b);add('CX',b,a);add('CX',a,b)
    def teleport(a,b,c,prefix):
        add('H',b);add('CX',b,c);add('CX',a,b);add('H',a)
        add('Measure',a,key=prefix+'z');add('Measure',b,key=prefix+'x')
        add('Send',a,b,key=prefix+'z');add('Send',b,c,key=prefix+'z');add('Send',b,c,key=prefix+'x')
        if control!='Uncorrected':add('X',c,condition_key=prefix+'x');add('Z',c,condition_key=prefix+'z')
        else:add('Await',c,key=prefix+'z');add('Await',c,key=prefix+'x')
    if name=='Transfer through intermediates':
        d.initial='source'
        for q in range(count-1):swap(q,q+1)
    elif name=='Teleportation':d.initial='source';teleport(0,1,2,'a')
    elif name=='Sequential teleportation':d.initial='source';teleport(0,1,2,'a');teleport(2,3,4,'b')
    elif name=='Entanglement swapping':
        add('H',0);add('CX',0,1);add('H',2);add('CX',2,3)
        add('CX',1,2);add('H',1);add('Measure',1,key='az');add('Measure',2,key='ax')
        add('Send',1,2,key='az');add('Send',2,3,key='az');add('Send',2,3,key='ax')
        if control!='Uncorrected':add('X',3,condition_key='ax');add('Z',3,condition_key='az')
        else:add('Await',3,key='az');add('Await',3,key='ax')
    elif name=='Localized phase disturbance':
        add('H',0);swap(0,1);add('Disturb',1,angle=0. if control=='No disturbance' else .35);swap(1,2);add('H',2)
        d.notes='Single coherent logical Rz kick at Q1; subsequent SWAP gates and H read out interference. No physical-noise or repair model.'
    else:
        add('H',0)
        for q in range(count-1):add('CX',q,q+1)
    if control=='Disconnected quantum':
        bridge=[1,2] if count>=3 else [0,1];d.quantum_links.remove(bridge);d.disconnected_control=True
    if control=='Disconnected classical':
        d.classical_links=[];d.disconnected_control=True
    return d.validate()


def execute_network(doc,backend=LOGICAL):
    session=NetworkSession(doc,backend)
    while session.index<len(doc.gates):session.step()
    return session
