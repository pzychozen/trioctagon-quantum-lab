"""Small engineering demonstrations; no new dynamics."""
from .connections import ConnectionDocument,GapPolicy,PORTS,port_geometry,INTERACTIONS
from .network import NetworkDocument,NetworkGate,demonstration
from .scene import SceneDocument
from .engine import ROOT

EXAMPLES=('QK23 six-module transfer','Three connection types','Independent gaps','Manual alternate gap',
          'Opposite cyclic directions','Bottom cyclic direction','Disabled route control','Disconnected control',
          'Equivalent Basic','Equivalent Core','Equivalent Gap')

def two_nodes():
    d=ConnectionDocument.from_network(NetworkDocument(qubits=2,initial='00',positions=[[0,0],[1,0]],quantum_links=[],classical_links=[]))
    d.positions=[[-1.8,0,0],[1.8,0,0]];d.camera.update(yaw=15.,pitch=35.,zoom=100.)
    return d

def example(name):
    if name not in EXAMPLES:raise ValueError('Unknown connection example.')
    if name==EXAMPLES[0]:
        d=ConnectionDocument.from_network(SceneDocument.load(ROOT/'examples/network/three_level_transfer.json'));d.name=name;return d
    d=two_nodes();d.name=name
    d.gates=[NetworkGate('H',(0,)),NetworkGate('CX',(0,1)),NetworkGate('Rz',(1,),angle=.3),NetworkGate('CX',(0,1)),NetworkGate('H',(0,))]
    def add(kind,source_port=None,target_port=None,**kw):return d.add_connection(kind,'node-0','node-1',source_port,target_port,**kw)
    if name=='Three connection types':
        routes=[add('Basic'),add('Core'),add('Gap','top.g0','bottom.g2')]
        d.gates=[NetworkGate('H',(0,)),*[NetworkGate('CX',(0,1),route=c.id) for c in routes]]
    elif name in ('Independent gaps','Manual alternate gap'):
        for port in PORTS:add('Gap',port,port)
        chosen='top.g0' if name=='Independent gaps' else 'top.g2'
        # The unselected cap remains available, so explicit routing is intentional.
        for node in d.node_ids:d.gap_policies[node]={'top':GapPolicy('Manual',chosen)}
        route=next(c.id for c in d.connections if c.source_port==chosen)
        for g in d.gates:
            if g.kind in INTERACTIONS:g.route=route
    elif name in ('Opposite cyclic directions','Bottom cyclic direction'):
        cap='top' if name=='Opposite cyclic directions' else 'bottom';a=b=cap+'.g0';maps=port_geometry()['traversal']
        for _ in range(3):add('Gap',a,b);a=maps['G'][a];b=maps['Gdag'][b]
        d.gap_policies={'node-0':{cap:GapPolicy('Cyclic',cap+'.g0','G')},'node-1':{cap:GapPolicy('Cyclic',cap+'.g0','Gdag')}}
        d.gates=[NetworkGate('H',(0,)),*[NetworkGate('Phase',(0,1),angle=.17) for _ in range(6)]]
    elif name=='Disabled route control':
        c=add('Gap','top.g0','top.g0',enabled=False);d.gates[1].route=c.id
        d.notes='Expected rejection at operation 2; no gate and no policy advance. Partial recording can be exported.'
    elif name=='Disconnected control':
        d.disconnected_control=True;d.notes='Explicit negative control: absent Auto links are recorded as skipped interactions.'
    else:
        kind=name.split()[-1];c=add(kind,'top.g1' if kind=='Gap' else None,'bottom.g0' if kind=='Gap' else None)
        for g in d.gates:
            if g.kind in INTERACTIONS:g.route=c.id
    return d.validate()
