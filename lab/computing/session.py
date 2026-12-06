"""Bounded orchestration over accepted gates, selectors and communication rules.

Only the live joint state, current invocation, causal messages and last measurement
scope stay in memory. Historical events go to the selected recording sink.
"""
from dataclasses import asdict
from pathlib import Path
import copy,time,math
import numpy as np
from ..program import ProgramDocument,bind
from ..connections import RoutingState,RouteError
from ..network_interfaces import communication_delay,validate_units
from ..observations import module_metrics,pair_metrics
from ..research_quantization import prepare,grid
from ..engine import rt
from .state import StateVector
from .resources import Budget,ResourceError

class ScalableSession:
    def __init__(self,document,config=None,inputs=None,parameters=None,sink=None,state_path=None):
        self.architecture=ProgramDocument.from_network(document);self.config=copy.deepcopy(config or {});self.budget=Budget.parse(self.config.get('budget'));self.sink=sink or (lambda event:None)
        validate_units(self.architecture,'Pure-state logical')
        self.doc,ins,params,self.preparation_values=prepare(self.architecture,inputs,parameters,self.config.get('quantization'))
        self.initial_inputs=ins;self.initial_parameters=params;self.parameters=params;self.index=0;self.calls=0;self.model_time=0.;self.elapsed=0.;self.observation_elapsed=0.;self.last_scope={};self.previous_scope={};self.available={};self.pending=[];self.message_id=0
        self.branch_probability=1.;self.branch_log_probability=0.;self.rng=np.random.default_rng(self.doc.seed+77);self.routing=RoutingState(self.doc);self.current=None;self.position=0;self.reductions={};self.maximum_causal_items=0;self.deltas=[];self.failed=False
        self.state=StateVector(self.doc.qubits,self.config.get('device','CPU'),self.config.get('gpu_id',0),self.budget.chunk_bytes,state_path);self.state.initialize(self.doc)
        self.emit(dict(kind='initialize',inputs=ins,parameters=params,preparation=self.preparation_values,state=self.snapshot(self.config.get('profile')=='Streaming')))
    def emit(self,event):self.sink(event)
    def _event(self,kind,when=None,**fields):self.deltas.append(dict(kind=kind,operation=self.index+1,model_time=self.model_time if when is None else when,**fields))
    def advance(self,end):
        remaining=[]
        for m in sorted(self.pending,key=lambda x:(x['arrival_time'],x['id'])):
            if m['arrival_time']<=end+1e-12:
                self.available[(m['target'],m['key'])]=m['value'];self._event('arrival',m['arrival_time'],message_id=m['id'],key=m['key'],source=m['source'],target=m['target'],value=m['value'])
            else:remaining.append(m)
        self.pending=remaining;self.model_time=end
    def wait_for(self,requests):
        arrival=self.model_time
        for node,key in requests:
            if (node,key) in self.available:continue
            pending=[m for m in self.pending if m['target']==node and m['key']==key]
            if not pending:return False
            arrival=max(arrival,min(m['arrival_time'] for m in pending))
        if arrival>self.model_time:self._event('waiting',until=arrival,requests=[list(x) for x in requests]);self.advance(arrival)
        return True
    def queue(self,inputs=None,parameters=None):
        if self.current and self.position<len(self.current['gates']):raise ValueError('Complete or checkpoint the current invocation first.')
        d,ins,params,quant=prepare(self.architecture,inputs,{**self.parameters,**(parameters or {})},self.config.get('quantization'))
        for table,actual,initial in ((d.inputs,ins,self.initial_inputs),(d.parameters_bindings,params,self.initial_parameters)):
            for name,spec in table.items():
                if any(t['kind']=='preparation' for t in spec['targets']) and actual[name]!=initial[name]:raise ValueError('A persistent preparation cannot change; use an explicit sequence boundary.')
        self.calls+=1;mapping={};forced={};gates=copy.deepcopy(d.gates)
        def resolve(key):
            if key.startswith('previous.'):
                if key[9:] not in self.last_scope:raise ValueError('No preceding measurement for '+key)
                return self.last_scope[key[9:]]
            if key not in mapping:raise ValueError('Unscoped current measurement '+key)
            return mapping[key]
        for i,g in enumerate(gates):
            g.operation_id=f'call-{self.calls}/{g.operation_id}'
            if g.kind in ('Measure','Reset'):
                local=g.key;mapping[local]=f'c{self.calls:03}m{i:03}';g.key=mapping[local]
                if local in d.forced_outcomes:forced[g.key]=d.forced_outcomes[local]
            if g.kind in ('Send','Await'):g.key=resolve(g.key)
            if g.condition_key:g.condition_key=resolve(g.condition_key)
        self.previous_scope=self.last_scope;self.last_scope=mapping;self.parameters=params;self.doc.classical_links=d.classical_links
        self.current=dict(id=f'call-{self.calls}',gates=gates,forced=forced,inputs=ins,parameters=params,quantization=quant,rng_before=copy.deepcopy(self.rng.bit_generator.state));self.position=0
        self.emit(dict(kind='invocation',id=self.current['id'],start=self.index,inputs=ins,parameters=params,quantization=quant,gates=[asdict(g) for g in gates],measurement_scope=mapping,rng_before=self.current['rng_before']))
    def _missing(self,reason):
        if not self.doc.disconnected_control:raise ValueError(reason+' No quantum operation was applied.')
        self._event('disconnected_control_skip',reason=reason);return True
    def step(self):
        if self.current is None or self.position>=len(self.current['gates']):return None
        if self.index>=self.budget.max_operations:raise ResourceError('Live operation budget reached at a completed boundary.')
        started=time.perf_counter();g=self.current['gates'][self.position];self.deltas=[];skip=False;reason='';route=None;chosen=None
        try:
            if g.kind=='Send':
                src,dst=g.targets;link=next((x for x in self.doc.classical_links if (x.source,x.target)==(src,dst)),None)
                if link is None:skip=self._missing('Missing classical link')
                elif not self.wait_for([(src,g.key)]):skip=self._missing('Measurement has not reached sender')
                if not skip:
                    if len(self.pending)>=self.budget.max_pending_messages:raise ResourceError('Pending causal messages exceed the explicit budget; none discarded.')
                    delay=communication_delay(link,self.doc.positions);m=dict(id=self.message_id,key=g.key,source=src,target=dst,value=self.available[(src,g.key)],sent_time=self.model_time,arrival_time=self.model_time+delay,delay=delay,rule=link.rule);self.message_id+=1;self.pending.append(m);self._event('send',**m);self.advance(self.model_time)
            elif g.kind=='Await':
                if not self.wait_for([(g.targets[0],g.key)]):skip=self._missing('No scheduled message for Await')
            else:
                if g.condition_key:
                    if not self.wait_for([(q,g.condition_key) for q in g.targets]):skip=self._missing('Conditional operation has no delivered/scheduled message')
                    if not skip:
                        values=[self.available[(q,g.condition_key)] for q in g.targets];skip=not all(v==str(g.condition_value) for v in values);reason='Condition false' if skip else '';self._event('conditional',key=g.condition_key,targets=list(g.targets),applied=not skip,received_values=values)
                from ..gate_catalog import extended
                handled=False
                if not skip and extended(g):
                    from ..composite import execute_scalable
                    execute_scalable(self,g);handled=True
                if not handled and g.kind in ('CX','CZ','Phase'):
                    if skip:route=dict(status='skipped',requested=g.route or 'Auto',reason=reason)
                    else:
                        try:chosen=self.routing.resolve(g,self.index+1,self.model_time)
                        except RouteError as exc:
                            route=exc.decision;targets={self.doc.node_ids[q] for q in g.targets};absent=not any({c.source,c.target}==targets for c in self.doc.connections)
                            if self.doc.disconnected_control and absent and not g.route:skip=self._missing(str(exc))
                            else:raise
                if not handled and not skip and g.kind in ('Measure','Reset'):
                    forced=self.current['forced'].get(g.key);outcome,weights=self.state.measure(g.targets[0],self.rng,forced);self.available[(g.targets[0],g.key)]=outcome;self.branch_probability*=weights[outcome];self.branch_log_probability+=math.log(weights[outcome]);self._event('measurement',module=g.targets[0],key=g.key,outcome=outcome,probabilities=weights,conditional_probability=weights[outcome],branch_probability=self.branch_probability,forced=forced is not None)
                elif not handled and not skip:
                    operations=g.compile(self.doc.qubits)
                    for op in operations:self.state.primitive(op)
                    self.advance(self.model_time+sum(o.duration for o in operations))
                    if chosen:
                        transitions=self.routing.completed(chosen,self.index+1,self.model_time);route=copy.deepcopy(self.routing.last);self._event('quantum_route',connection_id=chosen.id,connection_type=chosen.kind)
                        for transition in transitions:self.deltas.append(dict(kind='gap_policy_advance',**transition))
                    if g.kind=='Disturb':self._event('local_phase_kick',module=g.targets[0],angle_pi=g.angle)
        except Exception:
            self.failed=True
            self.emit(dict(kind='rejected_operation',number=self.index+1,operation=asdict(g),events=self.deltas,route=route or self.routing.last,model_time=self.model_time));self.routing.decisions.clear();self.routing.transitions.clear();raise
        self.position+=1;self.index+=1;self.elapsed+=time.perf_counter()-started;self.reductions={};self.maximum_causal_items=max(self.maximum_causal_items,len(self.available)+len(self.pending))
        event=dict(kind='operation',number=self.index,call=self.current['id'],operation=asdict(g),skipped=skip,reason=reason,events=self.deltas,route=route,policy=self.routing.snapshot(),model_time=self.model_time,branch_probability=self.branch_probability,branch_log_probability=self.branch_log_probability)
        if self.config.get('profile')=='Streaming':event['state']=self.snapshot(True)
        # Training omits diagnostic snapshots, but keeps exact adaptive causal events.
        self.emit(event);self.routing.decisions.clear();self.routing.transitions.clear()
        if self.position==len(self.current['gates']):
            self.emit(dict(kind='invocation_end',id=self.current['id'],operation=self.index,rng_after=copy.deepcopy(self.rng.bit_generator.state)))
            keep=set(self.last_scope.values())|set(self.previous_scope.values())|{m['key'] for m in self.pending};self.available={k:v for k,v in self.available.items() if k[1] in keep}
        return event
    def reduced(self,targets):
        key=tuple(targets)
        if key not in self.reductions:self.reductions[key]=self.state.reduced(key)
        return self.reductions[key]
    def read(self,features=None):
        started=time.perf_counter();features=list(self.architecture.outputs) if features is None else features;out={};index={n:i for i,n in enumerate(self.doc.node_ids)}
        for name in features:
            spec=self.architecture.outputs[name];targets=tuple(index[x] for x in spec['nodes']);kind=spec['kind']
            if kind=='measurement':v=self.available.get((targets[0],self.last_scope.get(spec['key'])));out[name]=float(v) if v in ('0','1') else None;continue
            if kind=='erasure':out[name]=0.;continue
            rho=self.reduced(targets)
            if kind in ('p0','p1'):out[name]=float(rho[int(kind[1]),int(kind[1])].real)
            elif kind=='bloch':out[name]=float(np.trace(rho@rt.PAULI[spec['axis']]).real)
            else:out[name]=float(np.trace(rho@np.kron(rt.PAULI[spec['axis'][0]],rt.PAULI[spec['axis'][1]])).real)
        self.observation_elapsed+=time.perf_counter()-started;return out
    def snapshot(self,detailed=False):
        started=time.perf_counter();out=dict(operation=self.index,model_time=self.model_time,branch_probability=self.branch_probability,branch_log_probability=self.branch_log_probability,policy=self.routing.snapshot(),pending_messages=len(self.pending),state_bytes=self.state.nbytes,leakage=0.,scope='Exact conditional logical state; no geometric noise or erasure sector.')
        if detailed:
            spec=self.config.get('observations',{});modules=spec.get('modules',self.doc.selected_modules);pairs=spec.get('pairs',self.doc.selected_pairs);needed=set(modules)|{q for p in pairs for q in p};local={q:dict(module=q,logical_density=self.reduced((q,)),**module_metrics(self.reduced((q,)),0.)) for q in needed}
            out['modules']=[local[q] for q in modules];out['pairs']=[dict(modules=list(pair),logical_density=self.reduced(pair),**pair_metrics(self.reduced(pair),[local[q] for q in pair])) for pair in pairs];out['norm']=self.state.norm()
        self.observation_elapsed+=time.perf_counter()-started;return out
    def checkpoint(self):
        current=None if self.current is None else {**self.current,'gates':[asdict(g) for g in self.current['gates']]}
        return dict(architecture_sha256=self.architecture.identity(),initial_inputs=self.initial_inputs,initial_parameters=self.initial_parameters,parameters=self.parameters,index=self.index,calls=self.calls,model_time=self.model_time,last_scope=self.last_scope,previous_scope=self.previous_scope,available=[dict(module=q,key=k,value=v) for (q,k),v in self.available.items()],pending=self.pending,message_id=self.message_id,branch_probability=self.branch_probability,branch_log_probability=self.branch_log_probability,rng=self.rng.bit_generator.state,routing=self.routing.snapshot(),current=current,position=self.position,elapsed=self.elapsed,observation_elapsed=self.observation_elapsed)
    def restore(self,data,vector):
        from ..network import NetworkGate
        if data['architecture_sha256']!=self.architecture.identity():raise ValueError('Checkpoint architecture mismatch.')
        if type(data['index'])is not int or not 0<=data['index']<=self.budget.max_operations or len(data['pending'])>self.budget.max_pending_messages:raise ValueError('Checkpoint execution position/causal budget invalid.')
        for k in ('calls','position','message_id'):
            if type(data[k])is not int or data[k]<0:raise ValueError('Invalid checkpoint counter.')
        for k in ('model_time','elapsed','observation_elapsed','branch_probability','branch_log_probability'):
            if not isinstance(data[k],(int,float)) or not math.isfinite(data[k]):raise ValueError('Nonfinite checkpoint value.')
        if min(data['model_time'],data['elapsed'],data['observation_elapsed'],data['branch_probability'])<0 or data['branch_probability']>1+1e-12 or data['branch_log_probability']>1e-12:raise ValueError('Invalid checkpoint time or probability.')
        if set(data['routing'])!=set(self.routing.active) or any(set(data['routing'][n])!=set(caps) for n,caps in self.routing.active.items()):raise ValueError('Checkpoint routing topology mismatch.')
        for n,caps in data['routing'].items():
            for cap,port in caps.items():
                if port not in next(iter(self.routing.traversal.values())) or not port.startswith(cap+'.'):raise ValueError('Invalid checkpoint routing port.')
        if len(data['available'])>2*self.doc.qubits*len(self.doc.gates)+self.budget.max_pending_messages:raise ValueError('Checkpoint causal map exceeds its envelope.')
        for item in data['available']:
            if type(item['module'])is not int or not 0<=item['module']<self.doc.qubits or item['value'] not in ('0','1') or not isinstance(item['key'],str):raise ValueError('Invalid checkpoint delivered message.')
        for item in data['pending']:
            if any(type(item[k])is not int or not 0<=item[k]<self.doc.qubits for k in ('source','target')) or item['value'] not in ('0','1') or not isinstance(item['key'],str) or not all(math.isfinite(item[k]) for k in ('arrival_time','sent_time','delay')) or item['arrival_time']<item['sent_time']:raise ValueError('Invalid checkpoint pending message.')
        if data['current']:
            probe=copy.copy(self);probe.sink=lambda _:None;probe.current=None;probe.calls=data['calls']-1;probe.last_scope=copy.deepcopy(data['previous_scope']);probe.parameters=copy.deepcopy(data['parameters'])
            probe.queue(data['current']['inputs'],data['current']['parameters'])
            if [asdict(g) for g in probe.current['gates']]!=[asdict(NetworkGate(**{**g,'targets':tuple(g['targets'])})) for g in data['current']['gates']] or probe.last_scope!=data['last_scope'] or probe.current['forced']!=data['current']['forced']:raise ValueError('Checkpoint compiled invocation differs from the declared architecture.')
        self.state.restore(vector)
        norm=self.state.norm()
        if not math.isfinite(norm) or abs(norm-1)>2e-10:raise ValueError('Checkpoint state is not normalized.')
        for key in ('initial_inputs','initial_parameters','parameters','index','calls','model_time','last_scope','previous_scope','pending','message_id','branch_probability','branch_log_probability','position','elapsed','observation_elapsed'):setattr(self,key,copy.deepcopy(data[key]))
        self.available={(r['module'],r['key']):r['value'] for r in data['available']};self.rng.bit_generator.state=data['rng'];self.routing.active=copy.deepcopy(data['routing']);self.current=copy.deepcopy(data['current'])
        if self.current:self.current['gates']=[NetworkGate(**{**g,'targets':tuple(g['targets'])}) for g in self.current['gates']]
        if self.current and not 0<=self.position<=len(self.current['gates']):raise ValueError('Checkpoint invocation cursor invalid.')
        self.reductions={}
    def close(self):self.state.close()
