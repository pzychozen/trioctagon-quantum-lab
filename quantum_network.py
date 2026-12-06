"""Public headless QK25 API. NumPy + standard library; no GUI or network service."""
from pathlib import Path
import copy,json,threading,time
from itertools import islice
from dataclasses import asdict
import numpy as np
from lab.program import ProgramDocument,bind,values
from lab.network import NetworkSession,NetworkGate,PURE
from lab.scene import export_network
from lab.scalable import reduced
from lab.observations import logical_subset,physical_pair,module_metrics
from lab.instruments import physical_reduction,logical_reduction
from lab.engine import rt,jsonable

def load_architecture(path):return Architecture(ProgramDocument.load(path))

class Architecture:
    def __init__(self,document):self.document=ProgramDocument.from_network(document)
    def save(self,path):self.document.save(path)
    def session(self,inputs=None,parameters=None,backend=None):return PersistentSession(self.document,inputs,parameters,backend)
    def evaluate(self,inputs=None,parameters=None,backend=None):
        session=self.session(inputs,parameters,backend);session.queue(inputs,parameters);session.run();return session.read()
    def batch(self,cases,parameters=None,backend=None):
        cases=list(islice(cases,65))
        if not 1<=len(cases)<=64:raise ValueError('A batch must contain 1–64 independent cases.')
        return [self.evaluate(x,parameters,backend) for x in cases]
    def sweep(self,name,grid,inputs=None,parameters=None,backend=None):
        grid=list(islice(grid,65))
        if name not in self.document.parameters_bindings or not 1<=len(grid)<=64:raise ValueError('Sweep requires a declared parameter and 1–64 values.')
        return [dict(value=v,result=self.evaluate(inputs,{**(parameters or {}),name:v},backend)) for v in grid]
    def save_parameters(self,path,parameters):
        actual=values(self.document.parameters_bindings,parameters)
        Path(path).write_text(json.dumps(dict(schema='trioctagon-parameters',version=1,architecture_sha256=self.document.identity(),unit='pi',values=actual),indent=2)+'\n',encoding='utf-8')
    def load_parameters(self,path):
        if Path(path).stat().st_size>100_000:raise ValueError('Parameter document exceeds 100 kB.')
        data=json.loads(Path(path).read_text(encoding='utf-8'))
        if set(data)!={'schema','version','architecture_sha256','unit','values'} or data['schema']!='trioctagon-parameters' or data['version']!=1 or data['architecture_sha256']!=self.document.identity() or data['unit']!='pi':raise ValueError('Parameter document does not match this architecture.')
        return values(self.document.parameters_bindings,data['values'])

class PersistentSession:
    """A joint state, one RNG stream, scoped calls, and bounded recorded history.

    Methods are intended for one executor thread. pause()/stop() only set events
    and may be called by an interface thread; state edits are never concurrent.
    """
    def __init__(self,document,inputs=None,parameters=None,backend=None):
        self.architecture=ProgramDocument.from_network(document);self.backend=backend or self.architecture.execution_backend
        self._pause=threading.Event();self._stop=threading.Event();self.reset(inputs,parameters)
    def reset(self,inputs=None,parameters=None):
        bound,ins,params=bind(self.architecture,inputs,parameters)
        self.initial_inputs=ins;self.initial_parameters=copy.deepcopy(params);self.parameters=params;self.invocations=[];self.last_scope={};self.control_events=[];self.read_seconds=0.
        bound.gates=[];bound.forced_outcomes={};bound.inputs={};bound.parameters_bindings={};bound.outputs={};bound.instances={}
        self.engine=NetworkSession(bound,self.backend);self._pause.clear();self._stop.clear();self.stopped=False
        return self.read()
    def __getattr__(self,name):return getattr(self.engine,name)
    def _resolve_key(self,key,mapping):
        if key.startswith('previous.'):
            local=key.split('.',1)[1]
            if local not in self.last_scope:raise ValueError('No prior invocation measurement '+local)
            return self.last_scope[local]
        if key not in mapping:raise ValueError('Unscoped measurement reference '+key+'; use previous.key for a previous call.')
        return mapping[key]
    def queue(self,inputs=None,parameters=None,component=None,operations=None):
        if self.stopped:raise ValueError('Session stopped. Reset explicitly before queuing more work.')
        if len(self.invocations)>=self.architecture.max_invocations:raise ValueError('Invocation budget reached; export and reset explicitly.')
        bound,ins,params=bind(self.architecture,inputs,{**self.parameters,**(parameters or {})})
        for table,actual,initial in ((bound.inputs,ins,self.initial_inputs),(bound.parameters_bindings,params,self.parameters)):
            for name,spec in table.items():
                if any(t['kind']=='preparation' for t in spec['targets']) and actual[name]!=initial[name]:raise ValueError('Preparation binding changes require an explicit reset; live quantum states are never overwritten.')
        gates=copy.deepcopy(operations if operations is not None else bound.gates)
        if component is not None:
            if operations is not None or component not in bound.instances:raise ValueError('Unknown component or incompatible operations argument.')
            wanted=bound.instances[component]['operations'];gates=[g for g in gates if g.operation_id in wanted]
        if not gates:raise ValueError('Invocation requires at least one operation.')
        if len(self.engine.doc.gates)+len(gates)>self.architecture.max_operations:raise ValueError('Recorded operation budget exceeded before enqueue; no history discarded.')
        call=len(self.invocations)+1;mapping={};forced={};opmap=[]
        for i,g in enumerate(gates):
            original=g.operation_id or f'extra-{i}';g.operation_id=f'call-{call}/{original}';opmap.append(dict(definition=original,execution=g.operation_id))
            if g.kind in ('Measure','Reset'):
                local=g.key
                if local in mapping:raise ValueError('Measurement keys must be unique inside an invocation.')
                mapping[local]=f'c{call:03}m{i:03}';g.key=mapping[local]
                if local in bound.forced_outcomes:forced[g.key]=bound.forced_outcomes[local]
            if g.kind in ('Send','Await'):g.key=self._resolve_key(g.key,mapping)
            if g.condition_key:g.condition_key=self._resolve_key(g.condition_key,mapping)
        candidate=copy.deepcopy(self.engine.doc);start=len(candidate.gates);candidate.gates.extend(gates);candidate.forced_outcomes.update(forced);candidate.validate()
        invocation=dict(id=f'call-{call}',component=component,start=start,end=len(candidate.gates),inputs=ins,parameters=params,measurement_scope=mapping,operations=opmap,
            continued_operations=[asdict(g) for g in operations] if operations is not None else None,status='queued',rng_before=None,rng_after=None)
        self.engine.doc=candidate;self.invocations.append(invocation);self.parameters=params;self.last_scope=mapping
        return invocation['id']
    def step(self):
        if self._stop.is_set():self.apply_stop()
        if self.stopped:raise ValueError('Session stopped; reset to execute again.')
        if self.engine.index>=len(self.engine.doc.gates):return self.engine.history[-1]
        current=next(x for x in self.invocations if x['start']<=self.engine.index<x['end'])
        if current['status']=='queued':current['status']='running';current['rng_before']=copy.deepcopy(self.engine.rng.bit_generator.state)
        result=self.engine.step();result['invocation']=current['id']
        if self.engine.index==current['end']:current['status']='completed';current['rng_after']=copy.deepcopy(self.engine.rng.bit_generator.state)
        return result
    def pause(self):self._pause.set()
    def stop(self):self._stop.set()
    def apply_stop(self):
        if not self.stopped:
            self.stopped=True;self.control_events.append(dict(kind='stop',operation=self.engine.index,pending_operations=len(self.engine.doc.gates)-self.engine.index))
            for item in self.invocations:
                if item['status']!='completed':item['status']='stopped';item['rng_after']=copy.deepcopy(self.engine.rng.bit_generator.state)
        # Pending operations stay in the plan and export; no history is deleted.
    def run(self,max_steps=None):
        if self.stopped:raise ValueError('Session stopped; reset required.')
        limit=len(self.engine.doc.gates)-self.engine.index if max_steps is None else max_steps
        if type(limit)is not int or not 0<=limit<=self.architecture.max_operations:raise ValueError('Invalid bounded step count.')
        self._pause.clear();count=0
        while count<limit and self.engine.index<len(self.engine.doc.gates):
            if self._stop.is_set():self.apply_stop();break
            if self._pause.is_set():break
            self.step();count+=1
        if self._stop.is_set():self.apply_stop()
        return self.read()
    def invoke(self,inputs=None,parameters=None,component=None):self.queue(inputs,parameters,component);return self.run()
    def continue_operations(self,operations):self.queue(operations=operations);return self.run()
    def read(self,names=None):
        begin=time.perf_counter();outputs=self.architecture.outputs;names=list(outputs) if names is None else list(names)
        if set(names)-set(outputs):raise ValueError('Unknown output requested.')
        index={node:i for i,node in enumerate(self.architecture.node_ids)};actual={};e=self.engine
        for name in names:
            out=outputs[name];targets=tuple(index[x] for x in out['nodes']);kind=out['kind']
            if kind=='measurement':
                key=self.last_scope.get(out['key']);actual[name]=e.available.get((targets[0],key));continue
            if e.psi is not None:rho=reduced(e.psi,e.doc.qubits,targets);erasure=0.
            elif e.state is None:rho=logical_subset(e.rho,e.doc.qubits,targets);erasure=0.
            elif len(targets)==2:rho,_=physical_pair(e.state,targets);erasure=None
            else:rho=physical_reduction(e.state,targets[0]);erasure=e.history[-1]['local_erasure'][targets[0]]
            if kind in ('p0','p1'):value=float(rho[int(kind[1]),int(kind[1])].real)
            elif kind=='erasure':value=erasure
            elif kind=='bloch':value=float(np.trace(rho@rt.PAULI[out['axis']]).real)
            else:value=float(np.trace(rho@np.kron(rt.PAULI[out['axis'][0]],rt.PAULI[out['axis'][1]])).real)
            actual[name]=value
        elapsed=time.perf_counter()-begin;self.read_seconds+=elapsed
        return dict(outputs=actual,completed_operations=e.index,pending_operations=len(e.doc.gates)-e.index,model_time=e.model_time,branch_weight=e.classical.branch_probability,
            backend=e.backend,stopped=self.stopped,invocations=len(self.invocations),execution_seconds=e.elapsed,observation_seconds=e.observation_elapsed,output_read_seconds=elapsed,
            policy_state=e.routing.snapshot(),measurement_scope=copy.deepcopy(self.last_scope),observation_semantics='Non-invasive simulator diagnostics; only scheduled Measure collapses the state.')
    def export(self,path,workspace=None):
        begin=time.perf_counter();paths=export_network(path,self.engine,self.engine.doc)
        payload=json.loads(paths[0].read_text(encoding='utf-8'))
        payload.update(schema='trioctagon-program-experiment',version=1,program_definition=self.architecture.external(),
            workspace_program=(workspace or self.architecture).external(),invocations=copy.deepcopy(self.invocations),control_events=self.control_events,
            initial_inputs=self.initial_inputs,initial_parameters=self.initial_parameters,
            rng_state=copy.deepcopy(self.engine.rng.bit_generator.state),named_outputs=self.read(),output_read_seconds_total=self.read_seconds)
        payload['export_seconds_before_final_write']=time.perf_counter()-begin
        paths[0].write_text(json.dumps(jsonable(payload),indent=2,allow_nan=False)+'\n',encoding='utf-8');return paths
