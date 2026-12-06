"""Typed classical bridges between distinct native and accepted joint quantum engines."""
import copy,time,tempfile
from pathlib import Path
import numpy as np
from .engine import BatchEngine
from .architecture import validate,OUTPUTS
from .storage import save_pack,load_pack
from lab.program import ProgramDocument
from lab.computing.session import ScalableSession
from lab.connections import RoutingState

KINDS=('native_parameter','native_route','native_operation','measurement_native','observable_native','native_classical')
def validate_spec(spec,doc):
 if not isinstance(spec,dict) or spec.get('version')!=1 or not spec.get('programs'):raise ValueError('Hybrid interface needs version 1 and registered programs')
 if type(spec.get('epochs',1))is not int or not 1<=spec.get('epochs',1)<=4096:raise ValueError('Hybrid epoch budget is 1–4096; use bounded continuations')
 programs={k:ProgramDocument.from_external(v) for k,v in spec['programs'].items()};first=next(iter(programs.values()))
 def frame(d):
  a=d.external();a.pop('schedule');a.pop('program');a.pop('version');a['execution'].pop('name',None);a['execution'].pop('notes',None);a['execution'].pop('forced_outcomes',None);return a
 if any(frame(p)!=frame(first) for p in programs.values()):raise ValueError('Persistent programs must share preparation, quantum topology, seed and execution settings')
 nodes={n['id'] for n in doc['native']['nodes']};selectors=0
 for b in spec.get('bridges',[]):
  kind=b.get('kind')
  if kind not in KINDS:raise ValueError('Unsupported typed bridge')
  if kind.startswith('native_'):
   if b.get('node') not in nodes or b.get('output') not in OUTPUTS or b.get('output')=='Omega':raise ValueError('Native bridge needs an explicit scalar output')
   if b.get('part','real') not in ('real','imag','abs'):raise ValueError('Complex outputs need a declared scalar component')
  if kind in ('native_route','native_operation'):
   selectors+=1
   if set(b['choices'])!={'negative','zero','positive'} or set(b['choices'].values())-set(programs):raise ValueError('Selector must name three registered programs')
   if b.get('manual') is not None and b['manual'] not in programs:raise ValueError('Unknown manual program')
  elif kind=='native_parameter':
   if not all(b['parameter'] in p.parameters_bindings for p in programs.values()):raise ValueError('Parameter must be registered in every program')
   if not all(np.isfinite(float(b.get(k,v))) for k,v in [('gain',1),('offset',0)]):raise ValueError('Nonfinite mapping')
  elif kind in ('measurement_native','observable_native'):
   if b.get('target') not in nodes or b.get('endpoint','A') not in ('A','B','C') or type(b.get('delay',1))is not int or b.get('delay',1)<1:raise ValueError('Feedback needs a native coordinate and positive native tick delay')
   if not 0<=b.get('strength',.4)<=1:raise ValueError('Feedback strength out of range')
   if kind=='observable_native' and b.get('policy')!='simulator-inspection':raise ValueError('Observable feedback requires explicit simulator-inspection policy')
   for p in programs.values():
    out=p.outputs.get(b['output'])
    if out is None or (kind=='measurement_native')!=(out['kind']=='measurement'):raise ValueError('Measurement and simulator observable channels cannot be interchanged')
 if selectors>1:raise ValueError('One registered program selector per hybrid boundary is currently supported')
 return programs

class HybridSession:
 def __init__(self,document,native_device='CPU',quantum_device='CPU',budget=None,sink=None):
  self.document=validate(document);self.spec=copy.deepcopy(document['hybrid']);self.programs=validate_spec(self.spec,self.document);self.native=BatchEngine([self.document],native_device,budget);self.native_device=native_device;self.quantum_device=quantum_device;self.sink=sink or (lambda _:None);self.events=[];self.epoch=0;self.phase='boundary';self.selected=next(iter(self.programs));self.completed=False;self.bridge_seconds=0.
  n=self.programs[self.selected].qubits;self.quantum_state_bytes=(1<<n)*16
  estimate={**self.native.estimate,'ram_bytes':self.native.estimate['ram_bytes']+self.quantum_state_bytes*8,'vram_bytes':self.native.estimate['vram_bytes']+(self.quantum_state_bytes*8 if quantum_device=='GPU' else 0)}
  self.native.budget.check(estimate,'GPU' if 'GPU' in (native_device,quantum_device) else 'CPU')
  self.quantum=ScalableSession(self.programs[self.selected],dict(device=quantum_device,profile='Training'),sink=self._event)
 def _event(self,event):
  row={'engine':'quantum','native_tick':self.native.tick,'epoch':self.epoch,**copy.deepcopy(event)};self.events.append(row);self.sink(row)
 def event(self,kind,**data):
  row=dict(engine='bridge',kind=kind,epoch=self.epoch,native_tick=self.native.tick,quantum_time=self.quantum.model_time,**data);self.events.append(row);self.sink(row)
 def scalar(self,b):
  idx=self.native.starts[0][b['node']];e=self.native;name=b['output'];part=b.get('part','real')
  if name in 'ABC':v=e.host(e.omega[idx,'ABC'.index(name)])
  elif name=='z':v=e.host(e.z[idx])
  elif name.startswith('chirality.'):v=e.host(e.chiral[idx,'xyz'.index(name[-1])])
  elif name.startswith('macro.'):v=e.host(e.macro[idx,'xyz'.index(name[-1])])
  elif name.startswith('orientation.'):v=e.host(e.orientation[idx,'xyz'.index(name[-1])])
  elif name.startswith('observer.'):
   _,a,c=name.split('.');v=e.host(e._observer_values()[idx,10*int(a)+int(c)])
  elif name=='coherence':v=e.host(e.xp.abs(e.xp.mean(e.xp.exp(3j*e.xp.angle(e.omega[idx])))))
  else:v=e.host(getattr(e,{'clock':'phi','cycle':'cycle','identity':'identity'}[name])[idx])
  return float(abs(v) if part=='abs' else np.imag(v) if part=='imag' else np.real(v))
 def begin(self):
  if self.epoch>=self.spec.get('epochs',1):self.completed=True;return False
  self.native.step();self.epoch+=1;chosen=next(iter(self.programs));parameters={};start=time.perf_counter()
  for b in self.spec.get('bridges',[]):
   kind=b['kind']
   if not kind.startswith('native_'):continue
   v=self.scalar(b)
   if kind in ('native_route','native_operation'):
    tol=b.get('zero_tolerance',1e-12);sign='zero' if abs(v)<=tol else 'positive' if v>0 else 'negative';chosen=b.get('manual') or b['choices'][sign];self.event(kind,value=v,sign=sign,program=chosen,manual=b.get('manual'))
   elif kind=='native_classical':self.event(kind,value=v,recipient=b.get('recipient','operator'))
  program=self.programs[chosen]
  for b in self.spec.get('bridges',[]):
   if b['kind']=='native_parameter':
    v=self.scalar(b);p=program.parameters_bindings[b['parameter']];mapped=float(np.clip(v*b.get('gain',1)+b.get('offset',0),p['min'],p['max']));parameters[b['parameter']]=mapped;self.event('parameter',source=v,value=mapped,unit='pi',parameter=b['parameter'])
  # Registered schedules share topology and preparation. Replacing a schedule
  # never initializes, factorizes or discards the existing joint quantum state.
  self.selected=chosen;self.quantum.architecture=copy.deepcopy(program);self.quantum.queue(parameters=parameters);self.phase='quantum';self.bridge_seconds+=time.perf_counter()-start;return True
 def step(self):
  if self.completed:return None
  if self.phase=='boundary' and not self.begin():return None
  event=self.quantum.step()
  if self.quantum.position==len(self.quantum.current['gates']):
   start=time.perf_counter()
   for b in self.spec.get('bridges',[]):
    if b['kind'] in ('measurement_native','observable_native'):
     value=self.quantum.read([b['output']])[b['output']]
     if value is None:raise ValueError('No recorded measurement available for feedback')
     mapped=value*b.get('gain',1)+b.get('offset',0);self.native.inject(b['target'],[mapped],b.get('strength',.4),endpoint=b.get('endpoint','A'),delay=b.get('delay',1));self.event(b['kind'],output=b['output'],value=value,injected=mapped,target=b['target'],endpoint=b.get('endpoint','A'),applies_tick=self.native.tick+b.get('delay',1)-1,policy=b.get('policy','recorded-measurement'))
   self.phase='boundary';self.completed=self.epoch>=self.spec.get('epochs',1);self.bridge_seconds+=time.perf_counter()-start
  return event
 def run(self,cancel=None,callback=None):
  while not self.completed:
   if cancel and cancel.is_set():return 'cancelled'
   self.step()
   if callback:callback(self)
  return 'complete'
 def diagnostics(self):
  q=self.quantum;out=q.snapshot(True);out.update(epoch=self.epoch,program=self.selected,phase=self.phase,bridge_seconds=self.bridge_seconds,quantum_execution_seconds=q.elapsed,quantum_observation_seconds=q.observation_elapsed,outputs=q.read(),native_device=self.native_device,quantum_device=self.quantum_device)
  if self.spec.get('teleport_destination'):
   destination=self.spec['teleport_destination'][self.selected];theta=self.spec['input_theta']*np.pi;phi=self.spec['input_phi']*np.pi;v=np.array([np.cos(theta/2),np.exp(1j*phi)*np.sin(theta/2)]);out['teleportation_fidelity']=float(np.real(v.conj()@q.reduced((destination,))@v))
  return out
 def checkpoint(self):
  return dict(schema='qk30-hybrid-checkpoint',version=1,document=self.document,native=self.native.checkpoint(),quantum=self.quantum.checkpoint(),quantum_vector=self.quantum.state.read(0,2**self.quantum.doc.qubits),native_device=self.native_device,quantum_device=self.quantum_device,selected=self.selected,epoch=self.epoch,phase=self.phase,completed=self.completed,events=self.events,bridge_seconds=self.bridge_seconds)
 @classmethod
 def restore(cls,data,budget=None,sink=None):
  if data.get('schema')!='qk30-hybrid-checkpoint' or data.get('version')!=1:raise ValueError('Unsupported hybrid continuation')
  h=cls(data['document'],data['native_device'],data['quantum_device'],budget,sink);h.native=BatchEngine.restore(data['native'],budget=budget);h.quantum.close();h.selected=data['selected'];h.quantum=ScalableSession(h.programs[h.selected],dict(device=h.quantum_device,profile='Training'),sink=lambda _:None)
  with tempfile.TemporaryDirectory(prefix='qk30-state-') as tmp:
   p=Path(tmp)/'state.bin';np.asarray(data['quantum_vector'],np.complex128).tofile(p);h.quantum.restore(data['quantum'],p)
  for k in ('epoch','phase','completed','events','bridge_seconds'):setattr(h,k,copy.deepcopy(data[k]))
  h.quantum.sink=h._event;return h
 def close(self):self.quantum.close()
