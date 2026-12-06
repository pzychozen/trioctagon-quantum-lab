"""Flat reusable computational components; architecture copies, never state clones."""
from pathlib import Path
from dataclasses import asdict
import copy,json
import numpy as np
from .program import ProgramDocument,initial_angles
from .network import NetworkGate,Link

def capture(document,name,nodes):
    if not isinstance(name,str) or not name.isidentifier():raise ValueError('Component name must be an identifier.')
    d=ProgramDocument.from_network(document);keep=set(nodes)
    if not keep or keep-set(d.node_ids):raise ValueError('Choose existing component modules.')
    states={n:initial_angles(d,n) for n in keep}
    if keep!=set(d.node_ids):d.delete_nodes([q for q,n in enumerate(d.node_ids) if n not in keep])
    d.initial_states=states;d.initial='0'*d.qubits;d.name=name;d.instances={}
    d.inputs={k:v for k,v in d.inputs.items()};d.parameters_bindings={k:v for k,v in d.parameters_bindings.items()}
    d.positions=(np.asarray(d.positions)-np.mean(d.positions,axis=0)).tolist();d.validate()
    return dict(schema='trioctagon-component',version=1,name=name,architecture=d.external(),semantics='Architecture, preparation and sequence only; no live quantum state.')

def save_component(path,component):
    validate_component(component);Path(path).write_text(json.dumps(component,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def load_component(path):
    path=Path(path)
    if path.stat().st_size>2_000_000:raise ValueError('Component exceeds 2 MB.')
    data=json.loads(path.read_text(encoding='utf-8'));validate_component(data);return data
def validate_component(data):
    if set(data)!={'schema','version','name','architecture','semantics'} or data['schema']!='trioctagon-component' or data['version']!=1 or not data['name'].isidentifier():raise ValueError('Unsupported component document.')
    return ProgramDocument.from_external(data['architecture'])

def instantiate(document,component,name,offset=(0.,0.,0.)):
    d=ProgramDocument.from_network(document);part=validate_component(component)
    if not name.isidentifier() or len(name)>24 or name in d.instances:raise ValueError('Use a unique instance identifier, at most 24 characters.')
    if d.qubits+part.qubits>64:raise ValueError('Component exceeds the construction limit.')
    offset=np.asarray(offset,float)
    if offset.shape!=(3,) or not np.all(np.isfinite(offset)):raise ValueError('Offset needs three finite coordinates.')
    node_map={};index_map={}
    for q,node in enumerate(part.node_ids):
        new=d.duplicate_node(0);node_map[node]=new;index_map[q]=d.qubits-1
        d.node_types[-1]=part.node_types[q];d.rotations[-1]=copy.deepcopy(part.rotations[q]);d.positions[-1]=(np.asarray(part.positions[q])+offset).tolist()
        d.initial_states[new]=initial_angles(part,node);d.parameters.pop(new,None);d.gap_policies.pop(new,None)
        if node in part.gap_policies:d.gap_policies[new]=copy.deepcopy(part.gap_policies[node])
    connection_map={}
    for c in part.connections:
        created=d.add_connection(c.kind,node_map[c.source],node_map[c.target],c.source_port,c.target_port,enabled=c.enabled,rule=c.rule,config=copy.deepcopy(c.config));connection_map[c.id]=created.id
    for link in part.classical_links:d.classical_links.append(Link(**{**asdict(link),'source':index_map[link.source],'target':index_map[link.target]}))
    op_map={g.operation_id:name+'/'+g.operation_id for g in part.gates};keys={g.key:f'i{len(d.instances):03}m{j:03}' for j,g in enumerate(part.gates) if g.kind in ('Measure','Reset')}
    for g in part.gates:
        x=copy.deepcopy(g);x.targets=tuple(index_map[q] for q in x.targets);x.operation_id=op_map[x.operation_id]
        if x.route:
            if x.route not in connection_map:raise ValueError('Component references a missing internal route.')
            x.route=connection_map[x.route]
        if x.kind in ('Measure','Reset','Send','Await'):x.key=keys[x.key]
        x.routes={k:connection_map[v] for k,v in x.routes.items()}
        if x.condition_key:x.condition_key=keys[x.condition_key]
        d.gates.append(x)
    d.forced_outcomes.update({keys[k]:v for k,v in part.forced_outcomes.items()})
    exposed={}
    for attr,label in (('inputs','inputs'),('parameters_bindings','parameters')):
        exposed[label]=[]
        for key,value in getattr(part,attr).items():
            new=name+'_'+key
            if new in d.inputs or new in d.parameters_bindings:raise ValueError('Exposed binding name collision: '+new)
            value=copy.deepcopy(value)
            for target in value['targets']:
                if target['kind']=='angle':target['operation']=op_map[target['operation']]
                else:target['node']=node_map[target['node']]
            getattr(d,attr)[new]=value;exposed[label].append(new)
    exposed['outputs']=[]
    for key,value in part.outputs.items():
        new=name+'_'+key
        if new in d.outputs:raise ValueError('Output name collision.')
        value=copy.deepcopy(value);value['nodes']=[node_map[n] for n in value['nodes']]
        if value['kind']=='measurement':value['key']=keys[value['key']]
        d.outputs[new]=value;exposed['outputs'].append(new)
    d.instances[name]=dict(nodes=list(node_map.values()),operations=list(op_map.values()),**exposed)
    group_id=f'component-{name}'
    if group_id in {g['id'] for g in d.groups}:raise ValueError('Component group ID already exists.')
    d.groups.append(dict(id=group_id,name=name,parent=None,members=list(node_map.values())))
    return d.validate()
