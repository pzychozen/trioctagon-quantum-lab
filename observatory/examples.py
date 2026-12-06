"""Editable functionality demonstrations; no superiority claims."""
import copy
import numpy as np
from native_lab.examples import make_example
from native_lab.core import complex_pairs
from .architecture import wrap,validate,PORT_NAMES
from lab.program_examples import blank,spec
from lab.network import NetworkGate as Gate,Link

NAMES=('H1 Chiral router','H2 Adaptive teleportation','H3 Recurrent hybrid','H4 Complex interference','H5 Multi-kernel feedback','H6 Chiral circuit components')
def network(n=7,topology='ring',seed=3001,coupling=.15,kind='Basic'):
 d=wrap(make_example('Single kernel',seed));d['name']=f'{n}-kernel {topology}';base=copy.deepcopy(d['native']['nodes'][0]);rng=np.random.default_rng(seed);nodes=[]
 for i in range(n):
  a=2*np.pi*i/max(n,1);r=max(2,n*.38);v=copy.deepcopy(base);v.update(id=f'K{i}',position=[r*np.cos(a),r*np.sin(a),0.] if n>1 else [0.,0.,0.],omega=complex_pairs(.15*(rng.normal(size=3)+1j*rng.normal(size=3))));nodes.append(v)
 d['native'].update(nodes=nodes,links=[],inputs=[],name=d['name']);d['native']['settings']['coupling']=coupling;pairs=set()
 if topology in ('ring','chain'):
  for i in range(n-1):pairs.add((i,i+1))
  if topology=='ring' and n>2:pairs.add((n-1,0))
 elif topology=='star':pairs={(0,i) for i in range(1,n)}
 elif topology=='complete':pairs={(i,j) for i in range(n) for j in range(i+1,n)}
 elif topology!='disconnected':raise ValueError('Unknown topology')
 for i,j in sorted(pairs):
  for a,b in ((i,j),(j,i)):
   e=dict(id=f'L{len(d["native"]["links"])}',source=f'K{a}',target=f'K{b}',kind=kind,source_endpoint='Omega',target_endpoint='Omega',codec='continuous',weight=1.,enabled=True)
   if kind=='Gap':e.update(source_port=PORT_NAMES[b%6],target_port=PORT_NAMES[a%6])
   d['native']['links'].append(e)
 return validate(d)

def hybrid_example(name=NAMES[0],sign='positive',manual=None,branch=None,corrected=True,disconnected=False):
 if name not in NAMES:raise ValueError('Unknown hybrid example')
 d=wrap(make_example('Six-gap chirality' if name==NAMES[4] else 'Single kernel'));d['name']=name;d['native']['inputs']=[]
 d['native']['nodes'][0]['omega']=complex_pairs([.4,.3j,.2] if sign=='positive' else [.4,-.3j,.2] if sign=='negative' else [.4,.3,.2]);programs={};bridges=[];extra={};epochs=1
 selector=dict(kind='native_route',node='K0',output='chirality.z',choices=dict(positive='positive',negative='negative',zero='zero'),zero_tolerance=1e-12,manual=manual)
 if name==NAMES[5]:
  from lab.circuit_library import gates
  p=blank(3,name)
  for a,b in ((0,1),(1,2)):p.add_connection('Basic',p.node_ids[a],p.node_ids[b])
  for choice,component in [('positive','GHZ'),('negative','Bell'),('zero',None)]:
   q=copy.deepcopy(p);q.gates=gates(component,range(3) if component=='GHZ' else (0,1)) if component else [Gate('P',(0,),angle=0.)]
   programs[choice]=q.validate().external()
  selector['kind']='native_operation';bridges=[selector];d['notes']='Native chirality selects GHZ (positive), Bell on Q0/Q1 (negative), or identity (zero). Classical software selection; no advantage claim.'
 elif name==NAMES[0]:
  p=blank(3,name);p.initial_states={p.node_ids[0]:dict(theta_pi=.37,phi_pi=.23)}
  for target in (1,2):p.add_connection('Gap',p.node_ids[0],p.node_ids[target],'top.g'+str(target-1),'bottom.g0')
  p.selected_modules=[0,1,2];p.selected_pairs=[[0,1],[0,2]]
  for choice,target in [('positive',1),('negative',2),('zero',0)]:
   q=copy.deepcopy(p);q.gates=[Gate('I',(0,))] if target==0 else [Gate('CX',(0,target),route=p.connections[target-1].id),Gate('CX',(target,0),route=p.connections[target-1].id),Gate('CX',(0,target),route=p.connections[target-1].id)]
   # Identity is represented by a supported zero rotation.
   if target==0:q.gates=[Gate('Rz',(0,),angle=0.)]
   programs[choice]=q.validate().external()
  bridges=[selector]
 elif name==NAMES[1]:
  p=blank(4,name);p.initial_states={p.node_ids[0]:dict(theta_pi=.63,phi_pi=.29)};p.selected_modules=list(range(4));p.selected_pairs=[[0,1],[1,2],[1,3]]
  for a,b in [(0,1),(1,2),(1,3)]:p.add_connection('Basic',p.node_ids[a],p.node_ids[b])
  p.classical_links=[Link(a,b,2.) for a in (0,1) for b in (2,3)];p.disconnected_control=disconnected
  if disconnected:p.connections=[]
  if branch is not None:p.forced_outcomes={'a':str(branch[0]),'b':str(branch[1])}
  for choice,target in [('positive',2),('negative',3),('zero',2)]:
   q=copy.deepcopy(p);q.gates=[Gate('H',(1,)),Gate('CX',(1,target)),Gate('CX',(0,1)),Gate('H',(0,)),Gate('Measure',(0,),key='a'),Gate('Measure',(1,),key='b'),Gate('Send',(0,target),key='a'),Gate('Send',(1,target),key='b')]
   if corrected:q.gates += [Gate('X',(target,),condition_key='b'),Gate('Z',(target,),condition_key='a')]
   programs[choice]=q.validate().external()
  bridges=[selector];extra=dict(teleport_destination=dict(positive=2,negative=3,zero=2),input_theta=.63,input_phi=.29)
 elif name in (NAMES[2],NAMES[4]):
  count=2 if name==NAMES[4] else 1;p=blank(count,name);p.selected_modules=list(range(count));epochs=16
  if count==2:p.add_connection('Gap',*p.node_ids,'top.g0','bottom.g1');p.selected_pairs=[[0,1]]
  for choice,axis in [('positive','Ry'),('negative','Rx'),('zero','Rz')]:
   q=copy.deepcopy(p);q.gates=[Gate(axis,(0,),angle=0.)]
   if count==2:q.gates +=[Gate('CX',(0,1))]
   q.gates += [Gate('Measure',(0,),key='m')];q.validate();q.parameters_bindings={'drive':spec(0.,-1.,1.,[dict(kind='angle',operation=q.gates[0].operation_id)])};q.outputs={'outcome':dict(kind='measurement',nodes=[q.node_ids[0]],key='m'),'z':dict(kind='bloch',nodes=[q.node_ids[-1]],axis='Z')};programs[choice]=q.validate().external()
  selector['kind']='native_operation';bridges=[selector,dict(kind='native_parameter',node='K0',output='A',part='real',parameter='drive',gain=.75),dict(kind='measurement_native',output='outcome',target='K0',endpoint='B',delay=1,gain=.4,offset=-.2,strength=.4),dict(kind='native_classical',node='K0',output='chirality.z',recipient='operator')]
 elif name==NAMES[3]:
  d=network(3,'disconnected');d['name']=name;d['native']['settings']['coupling']=1.
  for i,omega in enumerate(([.6,.2,.1],[-.6,-.2,-.1],[0,0,0])):d['native']['nodes'][i]['omega']=complex_pairs(omega)
  for i in (0,1):d['native']['links'].append(dict(id=f'L{i}',source=f'K{i}',target='K2',kind='Core',source_endpoint='Omega',target_endpoint='Omega',codec='continuous',weight=1.,enabled=True))
  d['notes']='Classical complex cancellation at K2: analytic incoming mean is zero. No quantum engine is involved.';return validate(d)
 d['hybrid']=dict(version=1,epochs=epochs,programs=programs,bridges=bridges,**extra);return validate(d)
