"""Synchronous host communication around unchanged complete native kernels."""
import copy,json,time,hashlib
from pathlib import Path
import numpy as np
from .core import NativeKernel,pack_state,from_pairs,complex_pairs,observation_preparation
from .codecs import encode
from .geometry import PORTS,PORT_GEOMETRY,observers
SCHEMA='trioctagon-native-network';VERSION=1
ENDPOINTS=('Omega','A','B','C','z','chirality.x','chirality.y','chirality.z')+tuple(f'observer.{i}.{j}' for i in range(12) for j in range(10))
TARGETS=('Omega','A','B','C')
MODES=('all','manual','positive','negative','chirality')
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
def bounded(v,limit):
    v=np.array(v,dtype=complex);norm=float(np.linalg.norm(v))
    if not np.isfinite(norm):raise ValueError('Unbounded message')
    return (v if norm<=limit else v*(limit/norm)),norm>limit
def endpoint(kernel,name):
    s=kernel.state
    if name=='Omega':return s.Omega.copy()
    if name in ('A','B','C'):return s.Omega[['A','B','C'].index(name):['A','B','C'].index(name)+1].copy()
    if name=='z':return np.array([s.z+0j])
    if name.startswith('chirality.'):return np.array([s.Z_chiral[['x','y','z'].index(name.split('.')[1])]+0j])
    if name.startswith('observer.'):
        _,k,j=name.split('.');return np.array([observers(kernel)[int(k),int(j)]+0j])
    raise ValueError('Unknown endpoint')
def validate(doc):
    doc=copy.deepcopy(doc)
    if doc.get('schema')!=SCHEMA or doc.get('version')!=VERSION or doc.get('execution_mode')!='native-nornweave':raise ValueError('Not a version-1 Native Lab architecture; quantum documents are not converted')
    allowed={'schema','version','execution_mode','name','nodes','links','inputs','settings','seed','notes'}
    if set(doc)-allowed:raise ValueError('Unknown native architecture field')
    nodes=doc['nodes'];links=doc['links'];settings=doc['settings']
    if not 1<=len(nodes)<=32 or len(links)>384:raise ValueError('CPU prototype limit: 32 kernels, 384 directed links')
    if set(settings)-{'coupling','message_norm_limit','max_records','record_budget_bytes','allow_large_recording'}:raise ValueError('Unknown setting / unsupported reciprocal history or noise')
    alpha=settings.get('coupling',.15);limit=settings.get('message_norm_limit',2.)
    if not np.isfinite(alpha) or not 0<=alpha<=1 or not np.isfinite(limit) or not 0<limit<=10:raise ValueError('Invalid bounded host mixing')
    cap=settings.get('max_records',512);budget=settings.get('record_budget_bytes',64*1024**2)
    if type(cap) is not int or not 2<=cap<=4096 or type(budget) is not int or not 4096<=budget<=512*1024**2:raise ValueError('Invalid recording limit')
    estimate=cap*(len(nodes)*2400+len(links)*1100)
    if estimate>64*1024**2 and not settings.get('allow_large_recording',False):raise ValueError('Estimated recording exceeds 64 MiB; explicitly authorize a bounded larger job')
    ids=[n['id'] for n in nodes]
    if len(ids)!=len(set(ids)) or any(not isinstance(n,str) or not n or len(n)>64 for n in ids):raise ValueError('Invalid node identities')
    for n in nodes:
        if set(n)-{'id','position','rotation','omega','parameters','dt','policies','group'}:raise ValueError('Unknown node configuration')
        for key in ('position','rotation'):
            a=np.asarray(n.get(key,[0,0,0]),float)
            if a.shape!=(3,) or not np.all(np.isfinite(a)) or np.max(abs(a))>1e6:raise ValueError('Invalid spatial pose')
        from_pairs(n['omega'])
        for capname,p in n.get('policies',{}).items():
            if capname not in ('top','bottom') or set(p)-{'mode','initial','component','zero_tolerance'}:raise ValueError('Invalid cap policy')
            if p.get('mode','all') not in MODES or p.get('initial',capname+'.g0') not in PORTS or not p.get('initial',capname+'.g0').startswith(capname+'.'):raise ValueError('Invalid gap policy')
            if p.get('component',2) not in (0,1,2) or not np.isfinite(p.get('zero_tolerance',0.)) or p.get('zero_tolerance',0.)<0:raise ValueError('Invalid native chirality component/tolerance')
    if len({x['id'] for x in links})!=len(links):raise ValueError('Duplicate link identity')
    for e in links:
        if set(e)-{'id','source','target','kind','source_endpoint','target_endpoint','source_port','target_port','codec','weight','enabled','active_ticks'}:raise ValueError('Unknown connection field')
        if e['source'] not in ids or e['target'] not in ids or e['source']==e['target'] or e['kind'] not in ('Basic','Core','Gap'):raise ValueError('Invalid directed link')
        if e.get('source_endpoint','Omega') not in ENDPOINTS or e.get('target_endpoint','Omega') not in TARGETS:raise ValueError('Unsupported endpoint')
        if (e.get('source_endpoint','Omega')=='Omega')!=(e.get('target_endpoint','Omega')=='Omega'):raise ValueError('Full triad maps to full triad; scalar endpoint maps to one coordinate')
        if e['kind']=='Gap' and (e.get('source_port') not in PORTS or e.get('target_port') not in PORTS):raise ValueError('Gap links require both existing ports')
        if e.get('codec','continuous') not in ('continuous','phase12','relative12','ternary'):raise ValueError('Unknown message representation')
        if e.get('codec')=='ternary' and e.get('source_endpoint','Omega') in ('Omega','A','B','C'):raise ValueError('Ternary is a diagnostic sign encoder, not a triad reconstruction')
        if not np.isfinite(e.get('weight',1.)) or not 0<e.get('weight',1.)<=100:raise ValueError('Invalid connection weight')
        if 'active_ticks' in e and (not isinstance(e['active_ticks'],list) or any(type(x) is not int or x<0 for x in e['active_ticks'])):raise ValueError('Invalid explicit control schedule')
    for e in doc.get('inputs',[]):
        if set(e)-{'tick','node','endpoint','values','mode','strength'} or type(e['tick']) is not int or e['tick']<0 or e['node'] not in ids or e.get('endpoint','Omega') not in TARGETS:raise ValueError('Invalid scheduled input')
        if e.get('mode','direct') not in ('direct','observation60_40'):raise ValueError('Unknown preparation')
        if e.get('mode')=='observation60_40':
            if e.get('endpoint','Omega')!='Omega':raise ValueError('60/40 observation preparation acts on the complete triad')
            observation_preparation(e['values'])
        else:
            v=np.asarray(e['values'],float);shape=(3,2) if e.get('endpoint','Omega')=='Omega' else (1,2)
            if v.shape!=shape or not np.all(np.isfinite(v)):raise ValueError('Direct values must be [real,imag] pairs')
        beta=e.get('strength',.4)
        if not np.isfinite(beta) or not 0<=beta<=1:raise ValueError('Input strength must be in [0,1]')
    return doc
class NativeNetwork:
    def __init__(self,doc):
        self.doc=validate(doc);self.nodes={n['id']:NativeKernel(from_pairs(n['omega']),n.get('parameters'),n.get('dt')) for n in self.doc['nodes']}
        self.routing={n['id']:{cap:p.get('initial',cap+'.g0') for cap,p in n.get('policies',{}).items()} for n in self.doc['nodes']}
        self.tick=0;self.records=[];self.record_bytes=0;self.execution_seconds=0.;self.observation_seconds=0.;self.wire_bits=0
        self.initial_metadata_bits=8*len(canonical(self.doc).encode())
        self._append(self._record([],[],[],0.,0.))
        self.segment_initial_checkpoint=self.checkpoint()
    def _record(self,messages,decisions,inputs,compute,observe):
        return dict(tick=self.tick,states={k:pack_state(v.state) for k,v in self.nodes.items()},diagnostics={k:v.diagnostics() for k,v in self.nodes.items()},messages=messages,routing_decisions=decisions,inputs=inputs,routing=copy.deepcopy(self.routing),execution_seconds=compute,observation_seconds=observe,cumulative_wire_bits=self.wire_bits)
    def _append(self,r):
        size=len(canonical(r).encode())
        if len(self.records)>=self.doc['settings'].get('max_records',512):raise ValueError('Recording cap reached; export/reset or explicitly increase the bounded cap')
        if self.record_bytes+size>self.doc['settings'].get('record_budget_bytes',64*1024**2):raise ValueError('Recording byte budget reached; no state committed')
        self.records.append(r);self.record_bytes+=size
    def step(self):
        if len(self.records)>=self.doc['settings'].get('max_records',512):raise ValueError('Recording cap reached')
        started=time.perf_counter();old=self.nodes;cfg=self.doc['settings'];alpha=cfg.get('coupling',.15);limit=cfg.get('message_norm_limit',2.)
        ids=sorted(old);indices={n:i for i,n in enumerate(ids)};incoming={n:[[] for _ in range(3)] for n in ids};messages=[];decisions=[];routes=copy.deepcopy(self.routing)
        for n in self.doc['nodes']:
            for cap,p in n.get('policies',{}).items():
                value=float(old[n['id']].state.Z_chiral[p.get('component',2)]);tol=p.get('zero_tolerance',0.);sign=0 if abs(value)<=tol else (1 if value>0 else -1)
                decisions.append(dict(node=n['id'],cap=cap,mode=p.get('mode','all'),selected_port=self.routing[n['id']][cap],readout='ModelState.Z_chiral',component=p.get('component',2),scalar=value,sign=sign,zero_tolerance=tol,zero_action='hold'))
                mode=p.get('mode','all');direction='G' if mode=='positive' or mode=='chirality' and sign>0 else 'Gdag' if mode=='negative' or mode=='chirality' and sign<0 else None
                if direction:routes[n['id']][cap]=PORT_GEOMETRY['traversal'][direction][self.routing[n['id']][cap]]
        for channel,e in enumerate(sorted(self.doc['links'],key=lambda x:x['id'])):
            if not e.get('enabled',True) or 'active_ticks' in e and self.tick not in e['active_ticks']:continue
            if e['kind']=='Gap':
                cap=e['source_port'].split('.')[0];n=next(n for n in self.doc['nodes'] if n['id']==e['source']);p=n.get('policies',{}).get(cap,{})
                if p.get('mode','all')!='all' and self.routing[e['source']][cap]!=e['source_port']:continue
            raw=endpoint(old[e['source']],e.get('source_endpoint','Omega'))
            wire,decoded,info=encode(raw,e.get('codec','continuous'),indices[e['source']],indices[e['target']],self.tick,channel)
            delivered,clipped=bounded(decoded,limit)
            targets=range(3) if e.get('target_endpoint','Omega')=='Omega' else [('A','B','C').index(e['target_endpoint'])]
            for j,value in zip(targets,delivered):incoming[e['target']][j].append((e['id'],e.get('weight',1.),value))
            messages.append(dict(link=e['id'],source=e['source'],target=e['target'],kind=e['kind'],source_port=e.get('source_port'),target_port=e.get('target_port'),source_endpoint=e.get('source_endpoint','Omega'),target_endpoint=e.get('target_endpoint','Omega'),wire_hex=wire.hex(),raw=complex_pairs(raw),decoded=complex_pairs(decoded),delivered=complex_pairs(delivered),bounded_clip=clipped,**info))
        prepared={n:old[n].state.Omega.copy() for n in ids};input_records=[]
        for e in self.doc.get('inputs',[]):
            if e['tick']!=self.tick:continue
            if e.get('mode','direct')=='observation60_40':u=observation_preparation(e['values']);beta=.4
            else:v=np.asarray(e['values']);u=v[:,0]+1j*v[:,1];beta=e.get('strength',.4)
            u,clipped=bounded(u,limit);target=range(3) if e.get('endpoint','Omega')=='Omega' else [('A','B','C').index(e['endpoint'])]
            for j,value in zip(target,u):prepared[e['node']][j]=(1-beta)*prepared[e['node']][j]+beta*value
            input_records.append({**e,'actual_strength':beta,'bounded_clip':clipped,'prepared_values':complex_pairs(u)})
        weights={}
        for n in ids:
            weights[n]=[]
            for j,items in enumerate(incoming[n]):
                total=sum(w for _,w,_ in items);weights[n].append(alpha if total else 0.)
                if total and alpha:prepared[n][j]=(1-alpha)*prepared[n][j]+alpha*sum(w*v for _,w,v in items)/total
        trials={n:NativeKernel.restore(old[n].checkpoint()) for n in ids}
        for n in ids:trials[n].step(prepared[n])
        compute=time.perf_counter()-started;obs_start=time.perf_counter()
        # Transactional temporary state for a complete record; restore on budget failure.
        previous=(self.nodes,self.routing,self.tick,self.wire_bits);previous_records=len(self.records);previous_bytes=self.record_bytes
        self.nodes=trials;self.routing=routes;self.tick+=1;self.wire_bits+=sum(m['total_wire_bits'] for m in messages)
        try:
            record=self._record(messages,decisions,input_records,compute,0.);record['incoming_effective_strength']=weights
            # Include record encoding/size validation in observation, not native execution.
            self._append(record);observe=time.perf_counter()-obs_start
            previous_size=len(canonical(record).encode());record['observation_seconds']=observe
            self.record_bytes+=len(canonical(record).encode())-previous_size
            if self.record_bytes>cfg.get('record_budget_bytes',64*1024**2):raise ValueError('Recording byte budget reached; no state committed')
        except BaseException:
            self.nodes,self.routing,self.tick,self.wire_bits=previous;del self.records[previous_records:];self.record_bytes=previous_bytes;raise
        self.execution_seconds+=compute;self.observation_seconds+=observe
        return record
    def run(self,steps):
        if type(steps) is not int or steps<0:raise ValueError('steps must be a nonnegative integer')
        for _ in range(steps):self.step()
        return self.records[-1]
    def checkpoint(self):
        return dict(schema='trioctagon-native-checkpoint',version=1,architecture=copy.deepcopy(self.doc),tick=self.tick,nodes={k:v.checkpoint() for k,v in self.nodes.items()},routing=copy.deepcopy(self.routing),wire_bits=self.wire_bits,record_cursor=len(self.records),execution_seconds=self.execution_seconds,observation_seconds=self.observation_seconds)
    @classmethod
    def restore(cls,data):
        if data.get('schema')!='trioctagon-native-checkpoint' or data.get('version')!=1:raise ValueError('Unknown checkpoint schema')
        if set(data)-{'schema','version','architecture','tick','nodes','routing','wire_bits','record_cursor','execution_seconds','observation_seconds'}:raise ValueError('Unknown continuation field')
        if type(data['wire_bits']) is not int or data['wire_bits']<0 or any(not np.isfinite(data[k]) or data[k]<0 for k in ('execution_seconds','observation_seconds')):raise ValueError('Invalid checkpoint accounting')
        obj=cls(data['architecture'])
        if set(data['nodes'])!=set(obj.nodes) or set(data['routing'])!=set(obj.routing) or type(data['tick']) is not int or data['tick']<0:raise ValueError('Checkpoint identities differ')
        for n,caps in data['routing'].items():
            if set(caps)!=set(obj.routing[n]) or any(p not in PORTS or not p.startswith(cap+'.') for cap,p in caps.items()):raise ValueError('Invalid continuation routing')
        obj.nodes={k:NativeKernel.restore(v) for k,v in data['nodes'].items()};obj.routing=copy.deepcopy(data['routing']);obj.tick=data['tick'];obj.wire_bits=data['wire_bits'];obj.execution_seconds=data['execution_seconds'];obj.observation_seconds=data['observation_seconds']
        for n in obj.doc['nodes']:
            expected=NativeKernel(from_pairs(n['omega']),n.get('parameters'),n.get('dt'));actual=obj.nodes[n['id']]
            if actual.state.step!=obj.tick or canonical(actual.checkpoint()['parameters'])!=canonical(expected.checkpoint()['parameters']) or actual.dt!=expected.dt:raise ValueError('Continuation disagrees with declared native parameters or update count')
        obj.records=[];obj.record_bytes=0;obj._append(obj._record([],[],[],0.,0.));obj.segment_initial_checkpoint=obj.checkpoint();return obj
    def export(self,path):
        payload=dict(schema='trioctagon-native-experiment',version=1,architecture=self.doc,segment_initial_checkpoint=self.segment_initial_checkpoint,checkpoint=self.checkpoint(),records=self.records,initial_metadata_bits=self.initial_metadata_bits,current_architecture_bits=8*len(canonical(self.doc).encode()),record_bytes=self.record_bytes,source_authority='Nornweave 1df9cc2a1ae1998b9c1de15da891a4c7fa31bbbc',internal_quantization=False)
        Path(path).write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n',encoding='utf-8')
