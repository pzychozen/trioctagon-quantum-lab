"""Independent authorities, numerical boundaries, topology, continuation and failure semantics."""
import sys,pathlib,copy,tempfile,json,time,inspect
P=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
import numpy as np,cupy as cp
from native_lab.examples import make_example,NAMES as OLD_NAMES
from native_lab.network import NativeNetwork
from native_lab.core import NativeKernel,complex_pairs
from observatory.architecture import wrap,grow,duplicate_group,validate,verify_matched_face,REFERENCE_SPACING,fingerprint
from observatory.engine import BatchEngine,STATE_FIELDS,DecisionBoundaryError
from observatory.examples import network,hybrid_example,NAMES
from observatory.hybrid import HybridSession
from observatory.resources import Budget,BudgetError
from observatory.storage import save_pack,load_pack,json_write,Recorder,digest
from observatory.scanner import Scanner,make_plan
ATOL=1e-10;RTOL=1e-9;checks=[];maximum=0.;comparisons=0;rejected=[]
def check(name,condition=True):
 if not condition:raise AssertionError(name)
 checks.append(name)
def equal(a,b,label):
 global maximum,comparisons
 for key in STATE_FIELDS:
  x,y=a[key],b[key];comparisons+=x.size;maximum=max(maximum,float(np.max(abs(x-y))))
  if key in ('phi','step_count','cycle','identity','routing'):np.testing.assert_array_equal(x,y,err_msg=label+' '+key)
  else:np.testing.assert_allclose(x,y,atol=ATOL,rtol=RTOL,err_msg=label+' '+key)
def rejects(name,fn,kind=ValueError):
 try:fn()
 except kind:checks.append(name);return
 raise AssertionError('Expected rejection: '+name)
for name in OLD_NAMES:
 old=NativeNetwork(make_example(name));cpu=BatchEngine([wrap(old.doc)]);gpu=BatchEngine([wrap(old.doc)],'GPU')
 for tick in range(32):
  old.step();cpu.step();gpu.step();equal(cpu.snapshot(),gpu.snapshot(),name)
  for i,(_,key) in enumerate(cpu.ids):np.testing.assert_allclose(cpu.omega[i],old.nodes[key].state.Omega,atol=ATOL,rtol=RTOL)
  check('wire accounting '+name+' '+str(tick),int(cpu.wire_bits)==old.wire_bits)
 check('actual QK29 CPU correspondence '+name);print(name,'passed',flush=True)
for n in (1,2,3,7,16,32,64,128):
 d=network(n,seed=30100+n,kind='Gap');cpu=BatchEngine([d]);gpu=BatchEngine([d],'GPU')
 for tick in range(48):cpu.step();gpu.step();equal(cpu.snapshot(),gpu.snapshot(),f'n={n}')
 check(f'connected float64 trajectory n={n}');print('connected',n,'passed',flush=True)
for case,omega,params in [('zero',[0j]*3,{}),('sparse',[0j,1+0j,0j],{}),('signed-zero',[complex(-0.,-0.),complex(-1.,-0.),complex(-1.,0.)],{}),('phase-boundary',[-.3+1e-15j,-.3-1e-15j,.2j],{}),('lambda-zero',[.2j,.3,-.1j],{'lambda_phase':0.}),('equal-k',[.2j,.3,-.1j],{'k_vals':[1.,1.,1.]})]:
 d=network(1);d['native']['nodes'][0].update(omega=complex_pairs(omega),parameters=params);cpu=BatchEngine([d]);gpu=BatchEngine([d],'GPU')
 for tick in range(64):cpu.step();gpu.step();equal(cpu.snapshot(),gpu.snapshot(),case)
 check('adversarial native '+case)
d=network(2);d['native']['nodes'][0]['omega']=complex_pairs([np.exp(1j*np.pi/12),.2,.3]);d['native']['links'][0]['codec']='phase12';g=BatchEngine([d],'GPU');before=g.snapshot();rejects('quantizer half-sector fails explicitly',g.step,DecisionBoundaryError);equal(before,g.snapshot(),'rollback quantizer')
d=network(1);d['native']['nodes'][0]['policies']={'top':dict(mode='chirality',initial='top.g0',component=2,zero_tolerance=.12)};d['native']['nodes'][0]['omega']=complex_pairs([.4,.3j,.2]);g=BatchEngine([d],'GPU');before=g.snapshot();rejects('routing threshold fails explicitly',g.step,DecisionBoundaryError);equal(before,g.snapshot(),'rollback routing')
d=network(1);d['native']['nodes'][0]['parameters']['eps']=1e308;g=BatchEngine([d]);before=g.snapshot();rejects('unstable trajectory retained as failure',g.step,FloatingPointError);equal(before,g.snapshot(),'rollback overflow')
for device in ('CPU','GPU'):
 a=BatchEngine([network(7)],device);a.advance(4);a.inject('K3',[.2+.3j],endpoint='B',delay=3)
 with tempfile.TemporaryDirectory() as temp:
  p=pathlib.Path(temp)/'checkpoint.qka';save_pack(p,a.checkpoint());b=BatchEngine.restore(load_pack(p));a.advance(5);b.advance(5);equal(a.snapshot(),b.snapshot(),'pending input continuation '+device)
 check('exact pending-input continuation '+device)
base=network(1);grown=base
for port in ('top.g0','top.g1','top.g2','bottom.g0','bottom.g1','bottom.g2'):
 for pct in (10,30,60,90,100):
  d,n=grow(base,'K0',port,pct);v=d['native']['nodes'];np.testing.assert_allclose(np.linalg.norm(np.array(v[0]['position'])-v[1]['position']),REFERENCE_SPACING*pct/100,atol=1e-14);check('snap '+port+' '+str(pct))
 grown,node=grow(grown,list(grown['native']['nodes'])[-1]['id'],port)
check('recursive outward construction',len(grown['native']['nodes'])==7);dup,m=duplicate_group(grown,['K1','K2']);check('group duplicate stable IDs',len(m)==2 and len(dup['native']['nodes'])==9)
exclusive=copy.deepcopy(grown);exclusive['exclusive_ports']=True;validate(exclusive)
rejects('exclusive occupied gap rejects',lambda:grow(exclusive,'K0','top.g0'))
for i in range(3):
 for j in range(3):np.testing.assert_allclose(verify_matched_face(.37-.21j,i,j,[11,23,37],[-18,9,64]),.37-.21j,atol=1e-14)
check('original face-state transport across explicit poses')
d=network(3);w=copy.deepcopy(d);s=copy.deepcopy(d)
for e in w['native']['links']:e['attenuation']=dict(mode='constant',value=.1,effect='weights')
for e in s['native']['links']:e['attenuation']=dict(mode='constant',value=.1,effect='strength')
a,b,c=[BatchEngine([x]) for x in (d,w,s)]
for _ in range(5):a.step();b.step();c.step()
np.testing.assert_allclose(a.omega,b.omega,atol=1e-13);check('uniform weights cancel; strength attenuation differs',np.linalg.norm(a.omega-c.omega)>1e-5)
for device in ('CPU','GPU'):
 for name in (NAMES[0],NAMES[1],NAMES[2],NAMES[4]):
  a=HybridSession(hybrid_example(name),device,device);a.step();a.step()
  with tempfile.TemporaryDirectory() as temp:
   p=pathlib.Path(temp)/'hybrid.qka';save_pack(p,a.checkpoint());b=HybridSession.restore(load_pack(p));a.run();b.run();equal(a.native.snapshot(),b.native.snapshot(),name+' '+device);np.testing.assert_allclose(a.quantum.state.read(0,2**a.quantum.doc.qubits),b.quantum.state.read(0,2**b.quantum.doc.qubits),atol=1e-13);check('hybrid persistent joint-state replay '+name+' '+device,abs(a.quantum.state.norm()-1)<1e-12)
  a.close();b.close()
for mode in ('architecture','checkpoint','summary','selected','full'):
 with tempfile.TemporaryDirectory() as temp:
  recorder=Recorder(temp,mode,chunk_records=2);engine=BatchEngine([network(2)])
  for _ in range(5):engine.step();recorder.append(engine,{'tick':engine.tick})
  recorder.flush();records=list(recorder.records());check('bounded recording '+mode,len(records)==(0 if mode in ('architecture','checkpoint') else 5));resumed=Recorder(temp,mode,resume=True);check('recording recovery '+mode,resumed.manifest==recorder.manifest)
with tempfile.TemporaryDirectory() as temp:
 plan=make_plan('calibration','CPU');plan['runs']=plan['runs'][:2];plan['steps']=16;plan.pop('sha256');plan['sha256']=fingerprint(plan);s=Scanner(plan,temp);s.pause.set();check('scanner pause',s.run()=='paused');s2=Scanner(plan,temp,True);s2.cancel.set();check('scanner cancellation',s2.run()=='cancelled');s3=Scanner(plan,temp,True);check('scanner recovery complete',s3.run()=='complete');check('stage stored-array metric replay',s3.verify()['max_error']==0)
from native_lab.authority import verify_sources
check('pinned original source hashes',verify_sources()==35)
result=dict(passed=True,checks=checks,check_count=len(checks),declared_atol=ATOL,declared_rtol=RTOL,numerical_comparisons=comparisons,max_absolute_difference=maximum,source_preservation=35,gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),precision='complex128 / float64',scope='Bounded acceptance, not a universal all-input floating equivalence theorem')
json_write(P/'results'/'ACCEPTANCE.json',result);print(json.dumps({k:v for k,v in result.items() if k!='checks'},indent=2),flush=True)
