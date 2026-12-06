"""Bounded, explicit examples. Layout never changes native state evolution."""
import copy
import numpy as np
from .network import SCHEMA,VERSION
from .core import complex_pairs
from .geometry import PORTS,PORT_GEOMETRY
NAMES=('Single kernel','Two-way pair','Three-kernel chain','Seven independent','Seven Basic','Seven Core','Six-gap simultaneous','Six-gap manual','Six-gap positive','Six-gap negative','Six-gap chirality','Phase-sector messages','Relative-phase messages','Coordinate messages','Observer messages','Ternary chirality messages')
def make_example(name='Six-gap simultaneous',seed=2902):
    if name not in NAMES:raise ValueError('Unknown Native Lab example')
    count=1 if name=='Single kernel' else 2 if name=='Two-way pair' else 3 if name=='Three-kernel chain' else 7
    rng=np.random.default_rng(seed);nodes=[]
    for i in range(count):
        omega=.15*(rng.normal(size=3)+1j*rng.normal(size=3))
        if count==7 and i:
            p=list(PORTS)[i-1];v=PORT_GEOMETRY['anchors'][p];position=(3.4*v/np.linalg.norm(v)).tolist()
        else:position=[2.5*(i-(count-1)/2),0.,0.] if count<7 else [0.,0.,0.]
        nodes.append(dict(id=f'K{i}',position=position,rotation=[0.,0.,0.],omega=complex_pairs(omega),parameters={},dt=.05,policies={}))
    links=[]
    def edge(src,dst,port=None,targetport=None):
        kind='Gap' if port else 'Core' if name=='Seven Core' else 'Basic'
        links.append(dict(id=f'L{len(links)}',source=f'K{src}',target=f'K{dst}',kind=kind,source_endpoint='Omega',target_endpoint='Omega',codec='continuous',weight=1.,enabled=True,**({'source_port':port,'target_port':targetport} if port else {})))
    if count in (2,3):
        for i in range(count-1):edge(i,i+1);edge(i+1,i)
    elif count==7 and name!='Seven independent':
        for i,p in enumerate(PORTS,1):
            other=('bottom' if p.startswith('top') else 'top')+p[p.index('.'):]
            gap=name not in ('Seven Basic','Seven Core')
            edge(0,i,p if gap else None,other if gap else None);edge(i,0,other if gap else None,p if gap else None)
    mode=next((x for x in ('manual','positive','negative','chirality') if name=='Six-gap '+x),'all')
    if mode!='all':nodes[0]['policies']={cap:dict(mode=mode,initial=cap+'.g0',component=2,zero_tolerance=1e-12) for cap in ('top','bottom')}
    if name=='Phase-sector messages':
        for e in links:e['codec']='phase12'
    if name=='Relative-phase messages':
        for e in links:e['codec']='relative12'
    if name=='Coordinate messages':
        for e in links:e.update(source_endpoint='A',target_endpoint='A')
    if name=='Observer messages':
        for e in links:e.update(source_endpoint='observer.0.9',target_endpoint='A')
    if name=='Ternary chirality messages':
        for e in links:e.update(source_endpoint='chirality.z',target_endpoint='A',codec='ternary')
    inputs=[dict(tick=0,node='K0',endpoint='Omega',mode='direct',values=complex_pairs([.7+.1j,-.2+.5j,.3-.4j]),strength=.4)]
    return dict(schema=SCHEMA,version=VERSION,execution_mode='native-nornweave',name=name,seed=seed,nodes=nodes,links=links,inputs=inputs,settings=dict(coupling=.15,message_norm_limit=2.,max_records=512,record_budget_bytes=64*1024**2),notes='Port/channel assignments and communication are explicit host policies. Positions do not enter the native recurrence. No physical transport law is claimed.')
