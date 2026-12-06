"""Versioned spatial architecture independent of runtime state and topology."""
from dataclasses import dataclass,field,asdict
from pathlib import Path
import copy,json,math
import numpy as np
from .network import NetworkDocument,NetworkGate,Link,layout,LOGICAL

def spatial_layout(n,kind):
    if kind=='Linear':return [[(i-(n-1)/2)*2.8,0.,0.] for i in range(n)]
    if kind=='Triangular' and n>=3:
        side=max(4.,n*1.3);corners=np.array([[0,side/np.sqrt(3),0],[side/2,-side/np.sqrt(12),0],[-side/2,-side/np.sqrt(12),0]])
        # Distribute any additional modules along existing triangle sides.
        counts=[n//3+(1 if i<n%3 else 0) for i in range(3)];points=[]
        for i,count in enumerate(counts):
            for j in range(count):points.append((corners[i]*(1-j/count)+corners[(i+1)%3]*(j/count)).tolist())
        return points
    if kind=='Ring':
        r=max(2.5,n*.5);return [[r*np.cos(2*np.pi*i/n),r*np.sin(2*np.pi*i/n),0.] for i in range(n)]
    return spatial_layout(n,'Linear')

def rotation_matrix(degrees):
    x,y,z=np.deg2rad(degrees);cx,sx=np.cos(x),np.sin(x);cy,sy=np.cos(y),np.sin(y);cz,sz=np.cos(z),np.sin(z)
    return np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])@np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])@np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])

@dataclass
class SceneDocument(NetworkDocument):
    node_ids:list=field(default_factory=lambda:['node-0','node-1','node-2'])
    node_types:list=field(default_factory=lambda:['trioctagon.qubit']*3)
    rotations:list=field(default_factory=lambda:[[0.,0.,0.] for _ in range(3)])
    initial_states:dict=field(default_factory=dict)
    parameters:dict=field(default_factory=dict)
    groups:list=field(default_factory=list)
    quantum_rule:str='declared-gates'
    execution_backend:str=LOGICAL
    camera:dict=field(default_factory=lambda:dict(yaw=25.,pitch=25.,zoom=55.,target=[0.,0.,0.]))
    next_node_id:int=3
    def validate(self):
        super().validate();n=self.qubits
        if np.shape(self.positions)!=(n,3) or np.max(abs(np.asarray(self.positions)))>1e6:raise ValueError('Use finite 3D positions within ±1e6 layout units.')
        if len(self.node_ids)!=n or len(set(self.node_ids))!=n or any(not isinstance(x,str) or not x or len(x)>80 for x in self.node_ids):raise ValueError('Unique stable node IDs are required.')
        if len(self.node_types)!=n or any(not isinstance(x,str) or not x or len(x)>80 for x in self.node_types):raise ValueError('Each node needs a type name.')
        if np.shape(self.rotations)!=(n,3) or not np.all(np.isfinite(self.rotations)) or np.max(abs(np.asarray(self.rotations)))>1e6:raise ValueError('Use finite bounded Euler angles in degrees.')
        if type(self.next_node_id) is not int or self.next_node_id<0:raise ValueError('Invalid node ID counter.')
        if set(self.initial_states)-set(self.node_ids) or set(self.parameters)-set(self.node_ids):raise ValueError('Initial states/parameters refer to an absent node.')
        for state in self.initial_states.values():
            if set(state)!={'theta_pi','phi_pi'} or not np.isfinite(state['theta_pi']) or not 0<=state['theta_pi']<=1 or not np.isfinite(state['phi_pi']):raise ValueError('Local initial states require theta_pi in [0,1] and finite phi_pi.')
        ids=[g['id'] for g in self.groups]
        if len(ids)!=len(set(ids)):raise ValueError('Group IDs must be unique.')
        parents={g['id']:g.get('parent') for g in self.groups}
        for g in self.groups:
            if not isinstance(g['name'],str) or not g['name'] or len(g['name'])>80 or set(g['members'])-set(self.node_ids):raise ValueError('Invalid group name or membership.')
            seen=set();node=g['id']
            while node is not None:
                if node in seen or node not in parents:raise ValueError('Groups must form an acyclic parent hierarchy.')
                seen.add(node);node=parents[node]
        if set(self.camera)!={'yaw','pitch','zoom','target'} or not np.all(np.isfinite([self.camera['yaw'],self.camera['pitch'],self.camera['zoom'],*self.camera['target']])) or len(self.camera['target'])!=3 or not .01<=self.camera['zoom']<=10000:raise ValueError('Invalid camera.')
        return self
    @classmethod
    def from_network(cls,doc):
        if isinstance(doc,cls):return copy.deepcopy(doc)
        fields=asdict(doc);fields['gates']=copy.deepcopy(doc.gates);fields['classical_links']=copy.deepcopy(doc.classical_links)
        fields['positions']=spatial_layout(doc.qubits,doc.arrangement)
        n=doc.qubits
        return cls(**fields,node_ids=[f'node-{q}' for q in range(n)],node_types=['trioctagon.qubit']*n,rotations=[[0.,0.,0.] for _ in range(n)],next_node_id=n).validate()
    def external(self):
        self.validate();ids=self.node_ids
        settings={k:copy.deepcopy(getattr(self,k)) for k in ('name','initial','seed','auxiliary','input_theta','input_phi','forced_outcomes','disconnected_control','noise','notes','execution_backend')}
        return dict(schema='trioctagon-network',version=2,
            nodes=[dict(id=x,type=self.node_types[i],position=self.positions[i],rotation_degrees=self.rotations[i],initial_state=self.initial_states.get(x),parameters=self.parameters.get(x,{})) for i,x in enumerate(ids)],
            topology=dict(quantum=[dict(source=ids[a],target=ids[b],rule=self.quantum_rule) for a,b in self.quantum_links],classical=[{**asdict(x),'source':ids[x.source],'target':ids[x.target]} for x in self.classical_links]),
            schedule=[{**__import__('lab.gate_catalog',fromlist=['gate_dict']).gate_dict(g),'targets':[ids[i] for i in g.targets]} for g in self.gates],
            groups=copy.deepcopy(self.groups),execution=settings,layout=dict(arrangement=self.arrangement,camera=self.camera),next_node_id=self.next_node_id)
    def save(self,path):Path(path).write_text(json.dumps(self.external(),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    @classmethod
    def load(cls,path):
        p=Path(path)
        if p.stat().st_size>2_000_000:raise ValueError('Network file exceeds 2 MB.')
        data=json.loads(p.read_text(encoding='utf-8'))
        if data.get('schema')=='qk23-network-v1':return cls.from_network(NetworkDocument.load(path))
        if data.get('schema')!='trioctagon-network' or data.get('version')!=2:raise ValueError('Unsupported network schema/version.')
        nodes=data['nodes'];ids=[x['id'] for x in nodes]
        if len(ids)!=len(set(ids)):raise ValueError('Duplicate node ID.')
        index={x:i for i,x in enumerate(ids)};top=data['topology'];rules={x['rule'] for x in top['quantum']}
        if len(rules)>1:raise ValueError('This version supports one declared quantum rule per architecture.')
        return cls(qubits=len(nodes),**data['execution'],node_ids=ids,node_types=[x['type'] for x in nodes],positions=[x['position'] for x in nodes],rotations=[x['rotation_degrees'] for x in nodes],
            initial_states={x['id']:x['initial_state'] for x in nodes if x.get('initial_state') is not None},parameters={x['id']:x.get('parameters',{}) for x in nodes if x.get('parameters')},
            quantum_links=[[index[x['source']],index[x['target']]] for x in top['quantum']],classical_links=[Link(**{**x,'source':index[x['source']],'target':index[x['target']]}) for x in top['classical']],
            quantum_rule=next(iter(rules),'declared-gates'),gates=[NetworkGate(**{**x,'targets':tuple(index[i] for i in x['targets'])}) for x in data['schedule']],
            groups=data.get('groups',[]),arrangement=data['layout']['arrangement'],camera=data['layout']['camera'],next_node_id=data['next_node_id']).validate()

    def duplicate_node(self,q):
        if self.qubits>=64:raise ValueError('Workspace limit is 64 modules.')
        original=self.node_ids[q];new=f'node-{self.next_node_id}'
        while new in self.node_ids:self.next_node_id+=1;new=f'node-{self.next_node_id}'
        self.next_node_id+=1;self.node_ids.append(new);self.node_types.append(self.node_types[q]);self.positions.append((np.asarray(self.positions[q])+[1.8,0,0]).tolist());self.rotations.append(list(self.rotations[q]));self.qubits+=1
        if original in self.initial_states:state=copy.deepcopy(self.initial_states[original])
        elif self.initial=='source' and q==0:state=dict(theta_pi=self.input_theta,phi_pi=self.input_phi)
        elif self.initial.startswith('+'):state=dict(theta_pi=.5,phi_pi=0.)
        else:state=dict(theta_pi=float(self.initial[q]) if self.initial!='source' else 0.,phi_pi=0.)
        self.initial_states[new]=state
        if self.initial!='source':self.initial+='+' if self.initial.startswith('+') else '0'
        if original in self.parameters:self.parameters[new]=copy.deepcopy(self.parameters[original])
        return new

    def delete_nodes(self,indices):
        removed=set(indices)
        if len(removed)>=self.qubits:raise ValueError('Retain at least one module.')
        keep=[i for i in range(self.qubits) if i not in removed];mapping={old:new for new,old in enumerate(keep)};ids={self.node_ids[i] for i in removed}
        lost_keys={g.key for g in self.gates if g.kind in ('Measure','Reset') and any(q in removed for q in g.targets)}
        self.gates=[NetworkGate(**{**asdict(g),'targets':tuple(mapping[q] for q in g.targets)}) for g in self.gates if not any(q in removed for q in g.targets) and g.condition_key not in lost_keys and not (g.kind in ('Send','Await') and g.key in lost_keys)]
        self.forced_outcomes={k:v for k,v in self.forced_outcomes.items() if k not in lost_keys}
        self.quantum_links=[[mapping[a],mapping[b]] for a,b in self.quantum_links if a not in removed and b not in removed]
        self.classical_links=[Link(**{**asdict(x),'source':mapping[x.source],'target':mapping[x.target]}) for x in self.classical_links if x.source not in removed and x.target not in removed]
        for field_name in ('node_ids','node_types','positions','rotations'):setattr(self,field_name,[getattr(self,field_name)[i] for i in keep])
        self.initial_states={k:v for k,v in self.initial_states.items() if k not in ids};self.parameters={k:v for k,v in self.parameters.items() if k not in ids}
        for g in self.groups:g['members']=[x for x in g['members'] if x not in ids]
        if self.initial!='source':self.initial=''.join(self.initial[i] for i in keep)
        elif 0 in removed:self.initial='0'*len(keep) # Removing the source does not move an unknown state to another node.
        self.qubits=len(keep)


def export_network(path,session,workspace=None,selected='Live endpoint'):
    """Same Observer recorder, with stable-ID scene envelopes for external tools."""
    from .experiment import export_full
    paths=export_full(path,session.doc,session.history,selected=selected)
    data=json.loads(paths[0].read_text(encoding='utf-8'));data['schema']='trioctagon-network-experiment';data['version']=session.doc.external()['version']
    data['execution_scene']=session.doc.external();data['workspace_scene']=(workspace or session.doc).external()
    data['spatial_semantics']='Execution uses its scene frozen at reset. Current workspace transforms/camera/groups may differ; moving a node does not change the recorded state. Duplicate copies initial configuration only.'
    if session.routing is not None:
        data['routing_attempts']=copy.deepcopy(session.routing.decisions)
        data['policy_transitions']=copy.deepcopy(session.routing.transitions)
        data['execution_diagnostics']=dict(completed_operations=session.index,model_time=session.model_time,execution_seconds=session.elapsed,
            routing_seconds=session.routing_seconds,policy_state=session.routing.snapshot(),messages=copy.deepcopy(session.messages),network_events=copy.deepcopy(session.events),
            scope='Live orchestration state including rejected attempts and any preceding causal waits; no additional completed quantum operation is implied.')
        data['routing_semantics']='Undirected connections select one accepted gate adapter. Gap selection is classical bookkeeping, not physical rotation or chirality measurement. Only successful Gap interactions advance participating cyclic endpoint/cap policies once. Auto requires exactly one eligible route.'
        import csv
        with paths[1].open(encoding='utf-8',newline='') as f:columns=next(csv.reader(f))
        with paths[1].open('a',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=columns)
            for attempt in session.routing.decisions:
                if attempt['status']=='rejected':writer.writerow(dict(record='Current',backend=session.backend,row_type='route rejection',operation=attempt['operation'],model_time=attempt['model_time'],route_id=attempt['requested'],route_status='rejected',skip_reason=attempt['reason'],policy_before=json.dumps(attempt['policy_before'],sort_keys=True)))
    paths[0].write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return paths
