"""Explicit routing configuration. Ports never add quantum state dimensions."""
from dataclasses import dataclass,field,asdict
from functools import lru_cache
from pathlib import Path
import copy,json
import numpy as np
from .engine import ROOT,rt
from .network import NetworkGate,Link
from .scene import SceneDocument
from .network_interfaces import QUANTUM_INTERACTIONS

PORTS={'top.g0':(13,5),'top.g1':(17,12),'top.g2':(6,16),
       'bottom.g0':(1,15),'bottom.g1':(8,2),'bottom.g2':(14,9)}
CAPS=('top','bottom')
TYPES=('Basic','Core','Gap')
INTERACTIONS=('CX','CZ','Phase','SWAP','CH','CRx','CRy','CRz','CP','CCX','CSWAP','CCZ','Custom')

@lru_cache(maxsize=1)
def port_geometry():
    """Derive traversals from actual accepted G columns, not port numbering."""
    g=rt.geometry().G
    xyz=np.array(json.loads((ROOT/'lab/coordinates.json').read_text())['vertices'])
    ledger=json.loads((ROOT/'accepted_qk20/authority/CONNECTION_LEDGER.json').read_text())
    gaps={frozenset(x['pair']) for x in ledger['rows'] if x['category']=='original_reference_gap_connector'}
    if {frozenset(v) for v in PORTS.values()}!=gaps:raise ValueError('Gap ports disagree with accepted geometry.')
    center=np.array([0.,np.sqrt(3)/6,0.])
    if not np.allclose(xyz.mean(axis=0),center,atol=1e-14):raise ValueError('Core axis mismatch.')
    anchors={p:xyz[list(v)].mean(axis=0)-center for p,v in PORTS.items()}
    traversal={}
    for direction,matrix in [('G',g),('Gdag',g.conj().T)]:
        image=np.argmax(matrix,axis=0)
        if not np.array_equal(matrix,np.eye(18)[:,image]):raise ValueError('Native rotation is not a permutation.')
        mapping={}
        for port,ends in PORTS.items():
            target=next((p for p,v in PORTS.items() if frozenset(v)==frozenset(int(image[x]) for x in ends)),None)
            if target is None or target.split('.')[0]!=port.split('.')[0]:raise ValueError('Rotation does not retain gap cap.')
            mapping[port]=target
        traversal[direction]=mapping
    return dict(anchors=anchors,core=np.zeros(3),core_original=center,traversal=traversal)

@dataclass
class Connection:
    id:str
    kind:str
    source:str
    target:str
    source_port:str|None=None
    target_port:str|None=None
    enabled:bool=True
    rule:str='declared-gates'
    config:dict=field(default_factory=dict)
    def signature(self):return (self.kind,tuple(sorted(((self.source,self.source_port or ''),(self.target,self.target_port or '')))))

@dataclass
class GapPolicy:
    mode:str='Off'
    initial_port:str='top.g0'
    direction:str='G'

@dataclass
class ConnectionDocument(SceneDocument):
    connections:list=field(default_factory=list)
    gap_policies:dict=field(default_factory=dict)
    next_connection_id:int=0
    def validate(self):
        # quantum_links remains a deduplicated compatibility view, never authority.
        index={x:i for i,x in enumerate(self.node_ids)}
        ids=set();signatures=set()
        if len(self.connections)>2048:raise ValueError('At most 2048 connections per workspace.')
        for c in self.connections:
            if not isinstance(c.id,str) or not c.id or len(c.id)>80 or c.id in ids:raise ValueError('Unique stable connection ID required.')
            ids.add(c.id)
            if c.kind not in TYPES:raise ValueError('Unsupported connection type: '+str(c.kind))
            if c.source not in index or c.target not in index or c.source==c.target:raise ValueError('Connection requires two different existing modules.')
            if type(c.enabled) is not bool:raise ValueError('Connection enabled must be boolean.')
            if c.rule not in QUANTUM_INTERACTIONS:raise ValueError('Unsupported quantum interaction rule: '+str(c.rule))
            if c.config!={}:raise ValueError('declared-gates currently accepts only empty connection config; no implicit coupling parameters.')
            if c.kind=='Gap':
                if c.source_port not in PORTS or c.target_port not in PORTS:raise ValueError('Gap requires two valid independently selected ports.')
            elif c.source_port is not None or c.target_port is not None:raise ValueError('Basic/Core connections do not take gap ports.')
            if c.signature() in signatures:raise ValueError('Exact duplicate connection (including reversed endpoints).')
            signatures.add(c.signature())
        self.quantum_links=[list(x) for x in sorted({tuple(sorted((index[c.source],index[c.target]))) for c in self.connections})]
        super().validate()
        if type(self.next_connection_id) is not int or self.next_connection_id<0:raise ValueError('Invalid connection ID counter.')
        if not isinstance(self.gap_policies,dict):raise ValueError('Gap policies must be an object.')
        for node,policies in self.gap_policies.items():
            if node not in index or not isinstance(policies,dict) or set(policies)-set(CAPS):raise ValueError('Policy requires an existing module and top/bottom cap.')
            for cap,p in policies.items():
                if p.mode not in ('Off','Manual','Cyclic') or p.direction not in ('G','Gdag') or p.initial_port not in PORTS or not p.initial_port.startswith(cap+'.'):raise ValueError('Unsupported gap policy, port/cap or direction.')
        for g in self.gates:
            if not isinstance(g.route,str) or len(g.route)>80:raise ValueError('Route must be an ID or empty for Auto.')
            if g.route and g.kind not in INTERACTIONS:raise ValueError('Only two-module quantum interactions accept routes.')
            # Missing/disabled routes remain editable negative controls; execution rejects them.
        return self
    @classmethod
    def from_network(cls,doc):
        if isinstance(doc,cls):return copy.deepcopy(doc).validate()
        scene=SceneDocument.from_network(doc);data={k:copy.deepcopy(v) for k,v in vars(scene).items()}
        d=cls(**data)
        for a,b in scene.quantum_links:d.add_connection('Basic',scene.node_ids[a],scene.node_ids[b],rule=scene.quantum_rule)
        return d.validate()
    def add_connection(self,kind,source,target,source_port=None,target_port=None,**kw):
        ident=f'connection-{self.next_connection_id}'
        while ident in {c.id for c in self.connections}:self.next_connection_id+=1;ident=f'connection-{self.next_connection_id}'
        c=Connection(ident,kind,source,target,source_port,target_port,**kw)
        if c.signature() in {x.signature() for x in self.connections}:raise ValueError('Exact duplicate connection.')
        self.connections.append(c);self.next_connection_id+=1
        return c
    def external(self):
        out=super().external();out['version']=3
        out['topology']['quantum']=[asdict(c) for c in self.connections]
        out['gap_policies']={node:{cap:asdict(p) for cap,p in policies.items()} for node,policies in self.gap_policies.items()}
        out['next_connection_id']=self.next_connection_id
        return out
    @classmethod
    def load(cls,path):
        path=Path(path)
        if path.stat().st_size>2_000_000:raise ValueError('Network file exceeds 2 MB.')
        data=json.loads(path.read_text(encoding='utf-8'))
        if data.get('schema')=='qk23-network-v1' or (data.get('schema')=='trioctagon-network' and data.get('version')==2):return cls.from_network(SceneDocument.load(path))
        return cls.from_external(data)
    @classmethod
    def from_external(cls,data):
        if data.get('schema')!='trioctagon-network' or data.get('version')!=3:raise ValueError('Unsupported network schema/version.')
        nodes=data['nodes'];ids=[x['id'] for x in nodes];index={x:i for i,x in enumerate(ids)};top=data['topology']
        return cls(qubits=len(nodes),**data['execution'],node_ids=ids,node_types=[x['type'] for x in nodes],positions=[x['position'] for x in nodes],rotations=[x['rotation_degrees'] for x in nodes],
            initial_states={x['id']:x['initial_state'] for x in nodes if x.get('initial_state') is not None},parameters={x['id']:x.get('parameters',{}) for x in nodes if x.get('parameters')},
            connections=[Connection(**x) for x in top['quantum']],classical_links=[Link(**{**x,'source':index[x['source']],'target':index[x['target']]}) for x in top['classical']],
            gates=[NetworkGate(**{**x,'targets':tuple(index[i] for i in x['targets'])}) for x in data['schedule']],
            gap_policies={node:{cap:GapPolicy(**p) for cap,p in policies.items()} for node,policies in data['gap_policies'].items()},
            groups=data.get('groups',[]),arrangement=data['layout']['arrangement'],camera=data['layout']['camera'],next_node_id=data['next_node_id'],next_connection_id=data['next_connection_id']).validate()
    def delete_nodes(self,indices):
        removed={self.node_ids[i] for i in indices}
        self.connections=[c for c in self.connections if c.source not in removed and c.target not in removed]
        self.gap_policies={n:p for n,p in self.gap_policies.items() if n not in removed}
        super().delete_nodes(indices)
        self.validate()
    def duplicate_node(self,q):
        original=self.node_ids[q];new=super().duplicate_node(q)
        if original in self.gap_policies:self.gap_policies[new]=copy.deepcopy(self.gap_policies[original])
        return new


class RouteError(ValueError):
    def __init__(self,message,decision):super().__init__(message);self.decision=decision

class RoutingState:
    """Classical deterministic selector only. No G pulse is applied to a state."""
    def __init__(self,doc):
        self.doc=doc;self.active={node:{cap:p.initial_port for cap,p in caps.items() if p.mode!='Off'} for node,caps in doc.gap_policies.items()}
        self.transitions=[];self.last=None;self.decisions=[]
        self.traversal=port_geometry()['traversal']
    def snapshot(self):return copy.deepcopy(self.active)
    def inactive_reason(self,c):
        if not c.enabled:return 'disabled'
        if c.kind=='Gap':
            for node,port in ((c.source,c.source_port),(c.target,c.target_port)):
                cap=port.split('.')[0];selected=self.active.get(node,{}).get(cap)
                if selected is not None and selected!=port:return f'{node} {cap} selects {selected}, not {port}'
        return ''
    def resolve(self,g,operation,model_time):
        targets={self.doc.node_ids[q] for q in g.targets}
        candidates=[c for c in self.doc.connections if {c.source,c.target}==targets]
        eligible=[c for c in candidates if not self.inactive_reason(c)]
        decision=dict(operation=operation,model_time=model_time,requested=g.route or 'Auto',eligible=[c.id for c in eligible],
                      policy_before=self.snapshot(),status='pending',connection=None)
        error=None;chosen=None
        if g.route:
            chosen=next((c for c in self.doc.connections if c.id==g.route),None)
            if chosen is None:error='Missing connection '+g.route
            elif chosen not in candidates:error='Incompatible connection endpoints for '+g.route
            elif self.inactive_reason(chosen):error='Inactive connection '+g.route+': '+self.inactive_reason(chosen)
        elif len(eligible)==1:chosen=eligible[0]
        elif not eligible:error='No eligible connection for '+str(g.targets)
        else:error='Ambiguous Auto route; choose one connection: '+', '.join(c.id for c in eligible)
        if error:
            decision.update(status='rejected',reason=error);self.last=decision;self.decisions.append(copy.deepcopy(decision))
            raise RouteError(error,decision)
        decision['connection']=asdict(chosen);self.last=decision
        return chosen
    def completed(self,c,operation,model_time):
        transitions=[]
        if c.kind=='Gap':
            for node,port in ((c.source,c.source_port),(c.target,c.target_port)):
                cap=port.split('.')[0];p=self.doc.gap_policies.get(node,{}).get(cap)
                if p and p.mode=='Cyclic':
                    previous=self.active[node][cap];current=self.traversal[p.direction][previous];self.active[node][cap]=current
                    transitions.append(dict(node=node,cap=cap,direction=p.direction,previous=previous,current=current,operation=operation,model_time=model_time))
        self.transitions.extend(transitions)
        self.last.update(status='executed',completed_time=model_time,policy_after=self.snapshot(),transitions=transitions)
        self.decisions.append(copy.deepcopy(self.last))
        return transitions
