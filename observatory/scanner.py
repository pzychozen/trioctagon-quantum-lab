"""Frozen bounded plans, explicit resumable sessions, compact stage evidence."""
import copy,json,time,csv,threading,hashlib
from pathlib import Path
import numpy as np
from .architecture import fingerprint,validate
from .examples import network,hybrid_example,NAMES
from .engine import BatchEngine,STATE_FIELDS
from .resources import Budget,telemetry
from .storage import json_write,save_pack,load_pack,digest
from .analysis import distinguish,mixing_prediction

def make_plan(stage='calibration',device='GPU'):
 if stage not in ('calibration','small','extended','large'):raise ValueError('Unknown stage')
 sizes={'calibration':[1,2,3,7],'small':[7,16,32],'extended':[64,128],'large':[256,512]}[stage];steps={'calibration':64,'small':128,'extended':512,'large':2048}[stage];runs=[]
 for seed in (30001,30002):
  for n in sizes:
   for variant in (('reference','strong') if stage=='calibration' else ('reference','strong','zero')):
    d=network(n,'ring' if seed==30001 else 'star',seed,coupling=.8 if variant=='strong' else 0. if variant=='zero' else .15)
    runs.append(dict(id=f'n{n}-s{seed}-{variant}',seed=seed,variant=variant,document=d))
 # Matched, one-factor contrasts rather than a Cartesian sweep.
 if stage=='small':
  ref=network(7,'star',30003,.8,kind='Gap')
  for variant in ('fixed_gap','chirality','phase12','relative12','equal_k','coordinate','distance_weights','distance_strength','disconnected','moved_layout','query_history','phase_history','amplitude_history'):
   d=copy.deepcopy(ref)
   if variant=='chirality':d['native']['nodes'][0]['policies']={c:dict(mode='chirality',initial=c+'.g0',component=2,zero_tolerance=1e-10) for c in ('top','bottom')}
   if variant in ('phase12','relative12'):
    for e in d['native']['links']:e['codec']=variant
   if variant=='equal_k':
    for n in d['native']['nodes']:n['parameters']['k_vals']=[1.,1.,1.]
   if variant=='coordinate':
    for e in d['native']['links']:e.update(source_endpoint='A',target_endpoint='A')
   if variant.startswith('distance_'):
    for e in d['native']['links']:e['attenuation']=dict(mode='constant',value=.5,effect=variant.split('_')[1])
   if variant=='disconnected':d['native']['links']=[]
   if variant=='moved_layout':
    for i,n in enumerate(d['native']['nodes']):n.update(position=[i*.7,i%2,i%3],rotation=[i*17,i*21,i*6])
   if variant in ('phase_history','query_history','amplitude_history'):
    for n in d['native']['nodes']:
     a=np.asarray(n['omega']);v=(a[:,0]+1j*a[:,1])*(1.15 if variant=='amplitude_history' else np.exp(.7j));n['omega']=np.stack([v.real,v.imag],-1).tolist()
   if variant=='query_history':d['native']['inputs']=[dict(tick=64,node='K0',endpoint='A',mode='direct',values=[[.5,.1]],strength=.4)]
   runs.append(dict(id=variant,seed=30003,variant=variant,document=validate(d)))
  for variant in ('query_reference','disturbance','sustained'):
   d=copy.deepcopy(ref);ticks=[64] if variant!='sustained' else list(range(64,80));d['native']['inputs']=[dict(tick=t,node='K0',endpoint='A',mode='direct',values=[[.5,.1] if variant!='disturbance' else [.015,-.01]],strength=.4) for t in ticks];runs.append(dict(id=variant,seed=30003,variant=variant,document=d))
 plan=dict(schema='qk30-frozen-scan',version=1,stage=stage,device=device,steps=steps,stride=8,chunk_records=8,runs=runs,budget=dict(ram_mb=2048,vram_mb=2048,gpu_reserve_mb=4096,disk_mb=512,seconds=600.,authorize_large=stage in ('calibration','small')),scope='Bounded pilot. Larger stages are prepared only; require explicit authorize_large and new scientific review.',hybrid_examples=['H3 Recurrent hybrid','H5 Multi-kernel feedback'] if stage=='small' else [])
 plan['sha256']=fingerprint(plan);return plan
def validate_plan(plan):
 p=copy.deepcopy(plan);h=p.pop('sha256',None)
 if p.get('schema')!='qk30-frozen-scan' or p.get('version')!=1 or fingerprint(p)!=h:raise ValueError('Frozen scan identity mismatch')
 if type(p['steps'])is not int or not 1<=p['steps']<=8192 or type(p['stride'])is not int or p['stride']<1:raise ValueError('Invalid bounded scan horizon')
 if len(set(r['id'] for r in p['runs']))!=len(p['runs']):raise ValueError('Run IDs must be unique')
 for r in p['runs']:validate(r['document'])
 return plan

def per_run_metrics(state,offsets,runs,previous=None):
 rows=[]
 for i,r in enumerate(runs):
  sl=slice(offsets[i],offsets[i+1]);o=state['omega'][sl];c=state['chiral'][sl,2];norm=np.linalg.norm(o,axis=1);p=np.angle(o);tol=1e-10
  row=dict(id=r['id'],seed=r['seed'],variant=r['variant'],tick=int(state['tick']),kernels=len(o),state_rms=float(np.sqrt(np.mean(abs(o-o.mean(axis=0))**2))),norm_max=float(norm.max()),norm_mean=float(norm.mean()),harmonic3_coherence=float(np.mean(abs(np.mean(np.exp(3j*p),axis=1)))),phase_alignment=float(np.mean(abs(np.mean(np.exp(1j*p),axis=0)))),chirality_positive=float(np.mean(c>tol)),chirality_negative=float(np.mean(c<-tol)),chirality_zero=float(np.mean(abs(c)<=tol)),chirality_magnitude=float(np.mean(abs(c))))
  row['record_interval_delta']=float(np.linalg.norm(o-previous['omega'][sl])) if previous is not None else 0.;row['chirality_flips']=int(np.sum(np.sign(c)!=np.sign(previous['chiral'][sl,2]))) if previous is not None else 0
  rows.append(row)
 return rows

class Scanner:
 def __init__(self,plan,path,resume=False):
  self.plan=copy.deepcopy(validate_plan(plan));self.path=Path(path);self.path.mkdir(parents=True,exist_ok=True);self.pause=threading.Event();self.cancel=threading.Event();self.budget=Budget(**plan['budget']);self.frames=[];self.chunks=[];self.previous=None;self.rows=[];self.failures=[];self.status='ready';self.recording_seconds=0.;self.started=time.perf_counter();self.elapsed_before=0.;self.hybrid_results=[]
  self.live={};self.last_resource_time=0.;self.resource={};self.hybrid_current=None
  if resume:
   data=load_pack(self.path/'CHECKPOINT')
   if data['plan_sha256']!=plan['sha256']:raise ValueError('Resume plan changed')
   self.engine=BatchEngine.restore(data['native'],budget=self.budget);self.chunks=data['chunks'];self.rows=data['rows'];self.previous=data['previous'];self.failures=data['failures'];self.elapsed_before=data['elapsed'];self.hybrid_results=data.get('hybrid_results',[])
   if data.get('hybrid_current'):
    from .hybrid import HybridSession
    self.hybrid_current=HybridSession.restore(data['hybrid_current'],self.budget)
   for c in self.chunks:
    if digest(self.path/c['file'])!=c['sha256']:raise ValueError('Resume evidence changed')
  else:
   if (self.path/'PLAN.json').exists():raise FileExistsError('Stage exists; choose resume or a fresh directory')
   self.engine=BatchEngine([r['document'] for r in plan['runs']],plan['device'],self.budget,plan['steps']);json_write(self.path/'PLAN.json',plan);self.observe();self.checkpoint()
 def elapsed(self):return self.elapsed_before+time.perf_counter()-self.started
 def observe(self):
  start=time.perf_counter();s=self.engine.snapshot();rows=per_run_metrics(s,self.engine.offsets,self.plan['runs'],self.previous);self.rows.extend(rows);self.frames.append(dict(state=s,metrics=rows));self.previous=s
  self.update_live(s)
  if len(self.frames)>=self.plan['chunk_records']:self.flush()
  self.recording_seconds+=time.perf_counter()-start
 def flush(self):
  if not self.frames:return
  used=sum(c['bytes'] for c in self.chunks);estimate=sum(v.nbytes for f in self.frames for v in f['state'].values() if isinstance(v,np.ndarray))*2+len(self.frames)*len(self.plan['runs'])*2048
  if used+estimate>self.budget.disk_mb*1024**2:raise RuntimeError('Stage disk budget exhausted')
  receipt=save_pack(self.path/f'evidence-{len(self.chunks):05}.qka',dict(frames=self.frames));self.chunks.append(receipt);self.frames=[]
 def checkpoint(self):
  self.flush();return save_pack(self.path/'CHECKPOINT',dict(schema='qk30-scanner-checkpoint',version=1,plan_sha256=self.plan['sha256'],native=self.engine.checkpoint(),chunks=self.chunks,rows=self.rows,previous=self.previous,failures=self.failures,status=self.status,elapsed=self.elapsed(),hybrid_results=self.hybrid_results,hybrid_current=self.hybrid_current.checkpoint() if self.hybrid_current else None))
 def run(self,callback=None):
  self.status='running'
  try:
   while self.engine.tick<self.plan['steps']:
    if self.cancel.is_set() or self.pause.is_set():self.status='cancelled' if self.cancel.is_set() else 'paused';break
    self.budget.check(self.engine.estimate,self.plan['device'],self.path,self.elapsed());self.engine.advance(min(self.plan['stride'],self.plan['steps']-self.engine.tick));self.observe();self.checkpoint()
    if callback:callback(self)
   else:
    self.status='hybrid'
    self.run_hybrid(callback)
    if self.status=='hybrid':self.status='complete'
  except Exception as exc:
   self.status='failed';self.failures.append(dict(tick=self.engine.tick,exception=type(exc).__name__,message=str(exc),scope='Whole batch stops; no result is silently dropped'))
  self.checkpoint()
  if self.status=='complete':self.export()
  else:json_write(self.path/'ANOMALIES.json',self.failures+[dict(status=self.status,tick=self.engine.tick)])
  if callback:callback(self)
  return self.status
 def update_live(self,s):
  e=self.engine;ids={r['id']:i for i,r in enumerate(self.plan['runs'])};history={}
  def extract(k):
   i=ids[k];sl=slice(e.offsets[i],e.offsets[i+1]);return {key:value[sl] for key,value in s.items() if isinstance(value,np.ndarray) and value.ndim}
  for a,b in [('fixed_gap','phase_history'),('query_reference','query_history'),('fixed_gap','disturbance')]:
   if a in ids and b in ids:history[a+' / '+b]=distinguish(extract(a),extract(b))
  if time.perf_counter()-self.last_resource_time>1:self.resource=telemetry(self.plan['device']);self.last_resource_time=time.perf_counter()
  self.live=dict(active_links=int(e.host(e.xp.sum(e.active))) if hasattr(e,'active') else 0,clipped_links=int(e.host(e.xp.sum(e.clipped))) if hasattr(e,'clipped') else 0,decoder_error=float(e.host(e.xp.mean(e.errors))) if hasattr(e,'errors') and e.e else 0.,histories=history,resources=self.resource,hybrid_completed=len(self.hybrid_results))
 def run_hybrid(self,callback=None):
  from .hybrid import HybridSession
  for name in self.plan.get('hybrid_examples',[])[len(self.hybrid_results):]:
   h=self.hybrid_current or HybridSession(hybrid_example(name),self.plan['device'],self.plan['device'],self.budget);self.hybrid_current=h
   while not h.completed:
    if self.cancel.is_set() or self.pause.is_set():self.status='cancelled' if self.cancel.is_set() else 'paused';return
    self.budget.check(self.engine.estimate,self.plan['device'],self.path,self.elapsed());h.step()
    if h.phase=='boundary':
     self.live['hybrid_current']=h.diagnostics();self.checkpoint()
     if callback:callback(self)
   receipt=save_pack(self.path/(name.split()[0]+'-hybrid.qka'),h.checkpoint());self.hybrid_results.append(dict(example=name,diagnostics=h.diagnostics(),receipt=receipt));h.close();self.hybrid_current=None;self.live['hybrid_completed']=len(self.hybrid_results);self.checkpoint()
 def export(self):
  start=time.perf_counter();self.flush();json_write(self.path/'CONFIGURATIONS.json',self.plan['runs']);json_write(self.path/'ANOMALIES.json',self.failures)
  with (self.path/'METRICS.csv').open('w',newline='',encoding='utf-8') as f:
   w=csv.DictWriter(f,fieldnames=list(self.rows[0]));w.writeheader();w.writerows(self.rows)
  final=[r for r in self.rows if r['tick']==self.plan['steps']];summary={k:dict(median=float(np.median([r[k] for r in final])),min=float(min(r[k] for r in final)),max=float(max(r[k] for r in final))) for k in ('state_rms','norm_max','phase_alignment','chirality_magnitude')};json_write(self.path/'DISTRIBUTIONS.json',summary)
  json_write(self.path/'HYBRID_RESULTS.json',self.hybrid_results)
  predictions={r['id']:mixing_prediction(r['document']) for r in self.plan['runs']};save_pack(self.path/'MIXING_PREDICTIONS.qka',predictions)
  self.compare_histories();receipt=self.verify();json_write(self.path/'VERIFICATION_RECEIPT.json',receipt)
  import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
  fig,ax=plt.subplots(figsize=(11,5));
  for r in self.plan['runs']:
   data=[x for x in self.rows if x['id']==r['id']];ax.plot([x['tick'] for x in data],[x['state_rms'] for x in data],alpha=.6,label=r['id'])
  ax.set(xlabel='Native updates',ylabel='Across-kernel complex RMS',title=f'{self.plan["stage"]}: all configured trajectories');ax.grid(alpha=.2)
  if len(self.plan['runs'])<=16:ax.legend(fontsize=6,ncol=2)
  fig.tight_layout();fig.savefig(self.path/'state-agreement.png',dpi=140);plt.close(fig)
  values=np.array([[next(x['state_rms'] for x in self.rows if x['id']==r['id'] and x['tick']==t) for t in sorted({x['tick'] for x in self.rows})] for r in self.plan['runs']]);fig,ax=plt.subplots(figsize=(10,max(4,len(values)*.16)));im=ax.imshow(values,aspect='auto');ax.set(xlabel='Recorded sample index',ylabel='Frozen configuration order',title='State individuality: all cases');fig.colorbar(im,ax=ax,label='Complex RMS');fig.tight_layout();fig.savefig(self.path/'agreement-heatmap.png',dpi=140);plt.close(fig)
  resource=dict(device=self.plan['device'],kernels=sum(len(r['document']['native']['nodes']) for r in self.plan['runs']),experiments=len(final),steps=self.plan['steps'],elapsed_seconds=self.elapsed(),execution_seconds=self.engine.execution_seconds,native_seconds=self.engine.native_seconds,communication_seconds=self.engine.communication_seconds,observation_seconds=self.engine.observation_seconds,recording_seconds=self.recording_seconds,export_seconds=time.perf_counter()-start,peak_vram_reserved_bytes=self.engine.peak_vram,resource=telemetry(self.plan['device']),budget=self.plan['budget'],stored_bytes=sum(p.stat().st_size for p in self.path.iterdir() if p.is_file()));json_write(self.path/'TIMING_RESOURCES.json',resource)
  text=f'# {self.plan["stage"].title()} — bounded QK30 stage\n\n{len(final)} configurations, {self.plan["steps"]} updates each, seeds {sorted({r["seed"] for r in final})}. Device: {self.plan["device"]}. Status: {self.status}. Failed batches: {len(self.failures)}. All configurations are retained.\n\nAcross-kernel RMS at the final update: median {summary["state_rms"]["median"]:.6g}, range {summary["state_rms"]["min"]:.6g}–{summary["state_rms"]["max"]:.6g}. A single-kernel RMS is identically zero and is not evidence of network synchronization.\n\nThese are finite numerical observations, not computational advantages or physical hardware predictions. Strong fixed mixing suppresses contrast before the native update; nonlinear evolution, clipping and dynamic routing can change that result. No successful memory retrieval follows from state separation alone. Repeating Omega/readouts are not a complete-state cycle.\n\nMETRICS.csv includes every recorded configuration; CONFIGURATIONS.json opens in the QK30 editor. HISTORY_COMPARISONS.json preserves phase/history and matched-layout controls where present. Raw compact arrays and a re-computation receipt accompany the tables.\n\nLarger stages are prepared only. Stop for GPT review before an extensive campaign.\n'
  (self.path/'SUMMARY.md').write_text(text,encoding='utf-8')
 def all_frames(self):
  for c in self.chunks:
   if digest(self.path/c['file'])!=c['sha256']:raise ValueError('Changed stage array chunk')
   yield from load_pack(self.path/c['file'])['frames']
 def compare_histories(self):
  ids={r['id']:i for i,r in enumerate(self.plan['runs'])};out=[]
  pairs=[('fixed_gap','moved_layout'),('fixed_gap','distance_weights'),('fixed_gap','phase_history'),('fixed_gap','amplitude_history'),('query_reference','query_history'),('fixed_gap','disturbance'),('fixed_gap','sustained')]
  for frame in self.all_frames():
   for a,b in pairs:
    if a not in ids or b not in ids:continue
    def extract(k):
     i=ids[k];sl=slice(self.engine.offsets[i],self.engine.offsets[i+1]);return {key:value[sl] for key,value in frame['state'].items() if isinstance(value,np.ndarray) and value.ndim}
    out.append(dict(first=a,second=b,tick=frame['state']['tick'],**distinguish(extract(a),extract(b))))
  json_write(self.path/'HISTORY_COMPARISONS.json',out)
 def verify(self):
  previous=None;count=0;maximum=0.
  for frame in self.all_frames():
   actual=per_run_metrics(frame['state'],self.engine.offsets,self.plan['runs'],previous);previous=frame['state']
   for a,b in zip(actual,frame['metrics']):
    for k,v in a.items():
     if isinstance(v,(int,float)):
      err=abs(v-b[k]);maximum=max(maximum,err)
      if err>1e-12:raise AssertionError(f'Stored metric mismatch {k}')
      count+=1
     elif v!=b[k]:raise AssertionError('Stored metadata mismatch')
  return dict(status='passed',metric_comparisons=count,max_error=maximum,chunk_hashes_verified=len(self.chunks),scope='Recomputed metrics from stored full numerical observations; independent CPU trajectory correspondence is separate evidence')
