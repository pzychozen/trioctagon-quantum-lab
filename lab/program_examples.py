from .program import ProgramDocument
from .network import NetworkDocument,NetworkGate,PURE
from .connections import ConnectionDocument
from .scene import spatial_layout
from .components import capture,instantiate

EXAMPLES=('Circular memory','Trainable rotation','Reusable Bell pairs','Larger GHZ','Repeated measurement feedback')
def spec(default,lo,hi,targets):return dict(default=default,min=lo,max=hi,unit='pi',targets=targets)
def blank(n,name):
    d=ProgramDocument.from_network(NetworkDocument(qubits=n,name=name,initial='0'*n,positions=[[0,0]]*n,quantum_links=[],classical_links=[]))
    d.positions=spatial_layout(n,'Ring');d.execution_backend=PURE;return d
def example(name):
    if name=='Circular memory':
        d=blank(3,name)
        for a,b in ((0,1),(1,2),(2,0)):d.add_connection('Basic',d.node_ids[a],d.node_ids[b])
        d.gates=[NetworkGate('Ry',(0,),angle=0.)]
        for a,b in ((0,1),(1,2),(2,0)):d.gates.extend([NetworkGate('CX',(a,b)),NetworkGate('CX',(b,a)),NetworkGate('CX',(a,b))])
        d.validate();d.inputs={'signal':spec(.1,-1,1,[dict(kind='angle',operation=d.gates[0].operation_id)])}
        d.outputs={'response':dict(kind='p1',nodes=[d.node_ids[0]]),'z':dict(kind='bloch',nodes=[d.node_ids[0]],axis='Z')}
    elif name=='Trainable rotation':
        d=blank(1,name);d.gates=[NetworkGate('Ry',(0,),angle=0.),NetworkGate('Ry',(0,),angle=0.)];d.validate()
        d.inputs={'signal':spec(0.,-.5,.5,[dict(kind='angle',operation=d.gates[0].operation_id)])}
        d.parameters_bindings={'rotation':spec(.05,-1,1,[dict(kind='angle',operation=d.gates[1].operation_id)])}
        d.outputs={'z':dict(kind='bloch',nodes=[d.node_ids[0]],axis='Z')}
    elif name=='Reusable Bell pairs':
        part=blank(2,'Bell');part.add_connection('Gap',*part.node_ids,'top.g0','top.g1');part.gates=[NetworkGate('H',(0,)),NetworkGate('CX',(0,1))]
        part.outputs={'xx':dict(kind='correlation',nodes=part.node_ids,axis='XX')};part.validate();component=capture(part,'Bell',part.node_ids)
        d=blank(1,name);d=instantiate(d,component,'left',(-2,0,0));d=instantiate(d,component,'right',(2,0,0))
        d.notes='Two reusable Bell components plus an idle module. They remain part of one joint state; groups do not factorize it.'
    elif name=='Larger GHZ':
        d=blank(12,name);d.recording_profile='Selected';d.max_operations=512;d.selected_modules=[0,5,11];d.selected_pairs=[[0,11],[5,11]]
        for a in range(11):d.add_connection('Core',d.node_ids[a],d.node_ids[a+1])
        d.gates=[NetworkGate('H',(0,))]+[NetworkGate('CX',(i,i+1)) for i in range(11)]
        d.outputs={'first':dict(kind='p1',nodes=[d.node_ids[0]]),'last':dict(kind='p1',nodes=[d.node_ids[-1]]),'zz':dict(kind='correlation',nodes=[d.node_ids[0],d.node_ids[-1]],axis='ZZ')}
    elif name=='Repeated measurement feedback':
        from .network import Link
        d=blank(2,name);d.add_connection('Basic',*d.node_ids);d.classical_links=[Link(0,1,3)]
        d.gates=[NetworkGate('H',(0,)),NetworkGate('Measure',(0,),key='m'),NetworkGate('Send',(0,1),key='m'),NetworkGate('X',(1,),condition_key='m')]
        d.outputs={'outcome':dict(kind='measurement',nodes=[d.node_ids[0]],key='m'),'receiver':dict(kind='p1',nodes=[d.node_ids[1]])}
    else:raise ValueError('Unknown programmable example.')
    return d.validate()
