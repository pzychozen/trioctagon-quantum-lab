"""Validated architecture definitions and numerical bindings; no executable JSON."""
from dataclasses import dataclass,field,asdict
from pathlib import Path
import copy,hashlib,json,math
from .connections import ConnectionDocument
from .network import NetworkGate

def number(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):raise ValueError('A finite numerical value is required.')
    return float(value)

def initial_angles(doc,node):
    q=doc.node_ids.index(node)
    if node in doc.initial_states:return copy.deepcopy(doc.initial_states[node])
    return dict(theta_pi=doc.input_theta if doc.initial=='source' and q==0 else .5 if doc.initial.startswith('+') else float(doc.initial[q]) if doc.initial!='source' else 0.,phi_pi=doc.input_phi if doc.initial=='source' and q==0 else 0.)

@dataclass
class ProgramDocument(ConnectionDocument):
    inputs:dict=field(default_factory=dict)
    parameters_bindings:dict=field(default_factory=dict)
    outputs:dict=field(default_factory=dict)
    instances:dict=field(default_factory=dict)
    recording_profile:str='Full'
    selected_modules:list=field(default_factory=lambda:[0])
    selected_pairs:list=field(default_factory=list)
    max_operations:int=160
    max_invocations:int=32
    next_operation_id:int=0
    @property
    def schedule_limit(self):return self.max_operations
    def assign_operation_ids(self):
        used={g.operation_id for g in self.gates if g.operation_id}
        for g in self.gates:
            if not g.operation_id:
                while f'op-{self.next_operation_id}' in used:self.next_operation_id+=1
                g.operation_id=f'op-{self.next_operation_id}';used.add(g.operation_id);self.next_operation_id+=1
    def validate(self):
        if type(self.max_operations)is not int or not 1<=self.max_operations<=(512 if self.recording_profile=='Selected' else 160):raise ValueError('Operation budget: 1–160 Full or 1–512 Selected.')
        if type(self.max_invocations)is not int or not 1<=self.max_invocations<=64:raise ValueError('Invocation budget must be 1–64.')
        if self.recording_profile not in ('Full','Selected'):raise ValueError('Unsupported recording profile.')
        super().validate();self.assign_operation_ids();ids={g.operation_id for g in self.gates}
        if len(ids)!=len(self.gates) or any(not isinstance(x,str) or len(x)>100 for x in ids):raise ValueError('Operation IDs must be unique bounded strings.')
        if set(self.inputs)&set(self.parameters_bindings):raise ValueError('Input and parameter names must be distinct.')
        occupied=set();ops={g.operation_id:g for g in self.gates}
        for table in (self.inputs,self.parameters_bindings):
            if len(table)>32:raise ValueError('At most 32 named bindings of each kind.')
            for name,spec in table.items():
                if not isinstance(name,str) or not name.isidentifier() or len(name)>64:raise ValueError('Binding names must be identifiers up to 64 characters.')
                if set(spec)!={'default','min','max','unit','targets'} or spec['unit']!='pi':raise ValueError('Binding requires default/min/max, unit pi, and targets; no expressions.')
                lo,hi,default=map(number,(spec['min'],spec['max'],spec['default']))
                if not -1000<=lo<=default<=hi<=1000 or not isinstance(spec['targets'],list) or not 1<=len(spec['targets'])<=16:raise ValueError('Invalid binding bounds/default or target count.')
                for target in spec['targets']:
                    if target.get('kind')=='angle' and set(target)=={'kind','operation'}:
                        if target['operation'] not in ops or ops[target['operation']].kind not in __import__('lab.gate_catalog',fromlist=['ANGLE_GATES']).ANGLE_GATES:raise ValueError('Angle binding requires a supported rotation/interaction operation.')
                        key=('angle',target['operation'])
                    elif target.get('kind')=='preparation' and set(target)=={'kind','node','field'}:
                        if target['node'] not in self.node_ids or target['field'] not in ('theta_pi','phi_pi'):raise ValueError('Invalid preparation target.')
                        if target['field']=='theta_pi' and not 0<=lo<=hi<=1:raise ValueError('Preparation theta binding must remain in [0,1] pi.')
                        key=('preparation',target['node'],target['field'])
                    else:raise ValueError('Unknown binding target; executable expressions are unsupported.')
                    if key in occupied:raise ValueError('Multiple bindings may not write the same target.')
                    occupied.add(key)
        if len(self.outputs)>16:raise ValueError('At most 16 named outputs.')
        for name,out in self.outputs.items():
            if not isinstance(name,str) or not name.isidentifier() or len(name)>64:raise ValueError('Invalid output name.')
            kind=out.get('kind');allowed={'kind','nodes'}|({'axis'} if kind in ('bloch','correlation') else {'key'} if kind=='measurement' else set())
            if set(out)!=allowed or kind not in ('p0','p1','bloch','correlation','measurement','erasure'):raise ValueError('Unsupported output definition.')
            count=2 if kind=='correlation' else 1
            if len(out['nodes'])!=count or len(set(out['nodes']))!=count or any(x not in self.node_ids for x in out['nodes']):raise ValueError('Invalid output module targets.')
            if kind=='bloch' and out['axis'] not in ('X','Y','Z') or kind=='correlation' and out['axis'] not in [a+b for a in 'XYZ' for b in 'XYZ']:raise ValueError('Invalid output Pauli axes.')
            if kind=='measurement' and (not isinstance(out['key'],str) or not out['key'].isidentifier()):raise ValueError('Measurement output requires a local measurement key.')
        for name,instance in self.instances.items():
            if not name.isidentifier() or set(instance)!={'nodes','operations','inputs','parameters','outputs'}:raise ValueError('Invalid component instance.')
            if set(instance['nodes'])-set(self.node_ids) or set(instance['operations'])-ids:raise ValueError('Instance refers to missing modules/operations.')
        return self
    @classmethod
    def from_network(cls,doc):
        if isinstance(doc,cls):return copy.deepcopy(doc).validate()
        base=ConnectionDocument.from_network(doc);return cls(**copy.deepcopy(vars(base))).validate()
    def external(self):
        data=super().external();data['version']=5 if any(__import__('lab.gate_catalog',fromlist=['extended']).extended(g) for g in self.gates) else 4
        data['program']={k:copy.deepcopy(getattr(self,k)) for k in ('inputs','parameters_bindings','outputs','instances','recording_profile','selected_modules','selected_pairs','max_operations','max_invocations','next_operation_id')}
        return data
    @classmethod
    def from_external(cls,data):
        if data.get('version') not in (4,5):return cls.from_network(ConnectionDocument.from_external(data))
        data=copy.deepcopy(data);program=data.pop('program');data['version']=3
        schedule=data['schedule'];forced=data['execution']['forced_outcomes'];data['schedule']=[];data['execution']['forced_outcomes']={}
        base=ConnectionDocument.from_external(data);index={n:i for i,n in enumerate(base.node_ids)}
        base.gates=[NetworkGate(**{**x,'targets':tuple(index[n] for n in x['targets'])}) for x in schedule];base.forced_outcomes=forced
        doc=cls(**vars(base),**program);return doc.validate()
    @classmethod
    def load(cls,path):
        path=Path(path)
        if path.stat().st_size>2_000_000:raise ValueError('Architecture exceeds 2 MB.')
        data=json.loads(path.read_text(encoding='utf-8'))
        if data.get('version') in (4,5):return cls.from_external(data)
        return cls.from_network(ConnectionDocument.load(path))
    def delete_nodes(self,indices):
        # Remove bindings/outputs of removed operations/nodes explicitly with the architecture.
        removed={self.node_ids[i] for i in indices};lost_keys={g.key for g in self.gates if g.kind in ('Measure','Reset') and any(q in indices for q in g.targets)}
        lost_ops={g.operation_id for g in self.gates if any(q in indices for q in g.targets) or g.condition_key in lost_keys or g.kind in ('Send','Await') and g.key in lost_keys}
        for table in (self.inputs,self.parameters_bindings):
            for name in list(table):
                if any(t.get('node') in removed or t.get('operation') in lost_ops for t in table[name]['targets']):del table[name]
        self.outputs={k:v for k,v in self.outputs.items() if not set(v['nodes'])&removed}
        self.instances={k:v for k,v in self.instances.items() if not set(v['nodes'])&removed and not set(v['operations'])&lost_ops}
        super().delete_nodes(indices)
        self.selected_modules=[i for i in range(self.qubits) if i<8];self.selected_pairs=[]
    def identity(self):
        data=self.external();data.pop('layout');data.pop('groups');data.pop('next_node_id');data.pop('next_connection_id')
        for n in data['nodes']:n.pop('position');n.pop('rotation_degrees')
        for k in ('name','notes'):data['execution'].pop(k,None)
        return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def values(table,provided):
    if not isinstance(provided,dict) or set(provided)-set(table):raise ValueError('Unknown numerical binding: '+str(set(provided)-set(table) if isinstance(provided,dict) else provided))
    result={}
    for name,spec in table.items():
        value=number(provided.get(name,spec['default']))
        if not spec['min']<=value<=spec['max']:raise ValueError(f'{name} must be between {spec["min"]} and {spec["max"]} pi.')
        result[name]=value
    return result

def bind(doc,inputs=None,parameters=None):
    d=copy.deepcopy(doc);ins=values(d.inputs,{} if inputs is None else inputs);params=values(d.parameters_bindings,{} if parameters is None else parameters);ops={g.operation_id:g for g in d.gates}
    for table,actual in ((d.inputs,ins),(d.parameters_bindings,params)):
        for name,spec in table.items():
            for target in spec['targets']:
                if target['kind']=='angle':ops[target['operation']].angle=actual[name]
                else:
                    node=target['node'];d.initial_states.setdefault(node,initial_angles(d,node))[target['field']]=actual[name]
    d.validate();return d,ins,params
