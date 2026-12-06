"""Sustained GPU survey with bounded buffers and committed continuation."""
from . import bootstrap
from .device import SurveyEngine
from .store import Store,DiskBudgetError
from .plans import validate_plan,batches
from .metrics import calculate,prepared_case
from observatory.resources import Budget,telemetry
from observatory.architecture import fingerprint
import time,copy,threading,gc,json
from pathlib import Path

class LatestMailbox:
    def __init__(self):self._lock=threading.Lock();self._value=None;self.overwritten=0
    def put(self,value):
        with self._lock:
            if self._value is not None:self.overwritten+=1
            self._value=value
    def get(self):
        with self._lock:value=self._value;self._value=None;return value

class Runner:
    def __init__(self,plan,path,resume=False,mailbox=None):
        self.plan=copy.deepcopy(validate_plan(plan));self.path=Path(path);self.resume=resume;self.mailbox=mailbox or LatestMailbox();self.pause=threading.Event();self.cancel=threading.Event();self.store=None;self.engine=None;self.batch_index=0;self.groups=batches(plan);self.status='ready';self.frames=[];self.previous=None;self.last_rows=[];self.outcomes=[];self.resource=[];self.last_telemetry=0.;self.last_dashboard=0.;self.started=time.perf_counter();self.elapsed_before=0.;self.observation_seconds=0.;self.setup_seconds=0.;self.gpu_seconds=0.;self.compute_wall_seconds=0.;self.peak_vram=0;self.last_checkpoint_tick=0;self.stop_detail=None
    def elapsed(self):return self.elapsed_before+time.perf_counter()-self.started
    def _current_cases(self):return [self.plan['cases'][i] for i in self.groups[self.batch_index]]
    def open(self):
        b=self.plan['budget'];self.budget=Budget(**b);self.store=Store(self.path,limit_mb=b['disk_mb'],create=not self.resume)
        if self.resume:
            data=self.store.restore()
            if data['plan_sha256']!=self.plan['sha256']:raise ValueError('Resume plan differs from committed identity')
            self.store.rearm();self.batch_index=data['batch_index'];self.outcomes=data['outcomes'];self.elapsed_before=data['elapsed'];self.previous=data['previous'];self.last_rows=data['last_rows'];self.last_checkpoint_tick=data['last_checkpoint_tick'];self.resource=data['resource'][-64:]
            for k in ('observation_seconds','setup_seconds','gpu_seconds','compute_wall_seconds','peak_vram'):setattr(self,k,data[k])
            if data['engine'] is not None:self.engine=SurveyEngine.restore(data['engine'],self.budget)
        else:
            if (self.path/'PLAN.json').exists():raise FileExistsError('Use explicit resume for existing stage')
            self.store.json('PLAN.json',self.plan);self.checkpoint()
    def state(self):
        return dict(plan_sha256=self.plan['sha256'],batch_index=self.batch_index,engine=self.engine.checkpoint() if self.engine else None,outcomes=self.outcomes,previous=self.previous,last_rows=self.last_rows,last_checkpoint_tick=self.last_checkpoint_tick,resource=self.resource[-64:],elapsed=self.elapsed(),observation_seconds=self.observation_seconds,setup_seconds=self.setup_seconds,gpu_seconds=self.gpu_seconds,compute_wall_seconds=self.compute_wall_seconds,peak_vram=self.peak_vram,status=self.status)
    def checkpoint(self):
        if self.engine:self.last_checkpoint_tick=self.engine.tick
        self.flush();self.store.checkpoint(self.state())
    def flush(self):
        if self.frames:self.store.chunk(self.frames);self.frames=[]
    def observe(self):
        start=time.perf_counter();s=self.engine.snapshot();cases=self._current_cases();rows=calculate(s,self.engine.offsets,cases,self.previous,self.compiled);frame=dict(kind='native_observation',batch=self.batch_index,tick=self.engine.tick,case_indices=self.groups[self.batch_index],offsets=self.engine.offsets,state=s,metrics=rows)
        self.frames.append(frame);self.previous=s;self.last_rows=rows
        if len(self.frames)>=self.plan['frequencies']['chunk_frames']:self.flush()
        self.observation_seconds+=time.perf_counter()-start
    def publish(self,force=False):
        now=time.perf_counter()
        if not force and now-self.last_dashboard<self.plan['frequencies']['dashboard_seconds']:return
        if now-self.last_telemetry>=self.plan['frequencies']['telemetry_seconds']:
            t=telemetry('GPU');t.update(elapsed=self.elapsed(),batch=self.batch_index,tick=self.engine.tick if self.engine else 0);self.resource.append(t);self.resource=self.resource[-64:];self.store.log_resource(t);self.last_telemetry=now
        current=self.engine;rows=self.last_rows
        live=dict(schema='qk31-live',version=1,stage=self.plan['stage'],status=self.status,batch=self.batch_index,batches=len(self.groups),tick=current.tick if current else 0,completed=len(self.outcomes),total=len(self.plan['cases']),failures=sum(x['status']!='complete' for x in self.outcomes),elapsed=self.elapsed(),budget_seconds=self.budget.seconds,metrics=rows,resource=self.resource[-1] if self.resource else {},disk_bytes=self.store.usage(),disk_budget_bytes=self.store.limit,observation_seconds=self.observation_seconds,checkpoint_seconds=self.store.checkpoint_seconds,chunk_write_seconds=self.store.io_seconds,compute_wall_seconds=self.compute_wall_seconds+(current.execution_seconds if current else 0),gpu_seconds=self.gpu_seconds+(current.gpu_seconds if current else 0),buffered_frames=len(self.frames),message='Native count is separate from quantum register size; no physical speed or hardware advantage is inferred.')
        self.store.json('LIVE.json',live);self.mailbox.put(live);self.last_dashboard=now
    def run(self,callback=None):
        self.open();self.status='running'
        try:
            while self.batch_index<len(self.groups):
                if self.elapsed()>=self.budget.seconds:raise RuntimeError('Stage elapsed-time budget reached')
                cases=self._current_cases();horizon=cases[0]['steps'];self.compiled=[prepared_case(c) for c in cases]
                if self.engine is None:
                    self.status='initializing';self.publish(True)
                    start=time.perf_counter();gc.collect();self.engine=SurveyEngine([c['document'] for c in cases],self.budget);self.setup_seconds+=time.perf_counter()-start;self.previous=None;self.last_checkpoint_tick=0;self.observe();self.checkpoint();self.status='running'
                while self.engine.tick<horizon:
                    if self.cancel.is_set() or self.pause.is_set():
                        self.status='cancelled' if self.cancel.is_set() else 'paused';self.checkpoint();self.publish(True);return self.status
                    if self.elapsed()>=self.budget.seconds:raise RuntimeError('Stage elapsed-time budget reached')
                    self.engine.advance_chunk(min(self.plan['frequencies']['device_chunk'],horizon-self.engine.tick))
                    if self.engine.tick%self.plan['frequencies']['observation']==0:self.observe()
                    if self.engine.tick-self.last_checkpoint_tick>=self.plan['frequencies']['checkpoint']:self.checkpoint()
                    self.publish()
                    if callback:callback(self)
                self.flush()
                for row in self.last_rows:self.outcomes.append({**row,'status':'complete' if row['failure']==0 else 'numerical_failure' if row['failure']==1 else 'unqualified_decision_boundary'})
                self.gpu_seconds+=self.engine.gpu_seconds;self.compute_wall_seconds+=self.engine.execution_seconds;self.peak_vram=max(self.peak_vram,self.engine.peak_vram);self.engine=None;self.previous=None;self.last_rows=[];self.batch_index+=1;self.last_checkpoint_tick=0;self.checkpoint();self.publish(True)
            self.status='native_complete';self.checkpoint();self.publish(True);return self.status
        except (DiskBudgetError,OSError) as exc:
            self.status='disk_or_io_boundary';self.stop_detail=self.store.emergency(exc,self.engine.tick if self.engine else None);return self.status
        except Exception as exc:
            self.status='resource_or_execution_boundary';self.stop_detail={'type':type(exc).__name__,'message':str(exc)}
            try:self.checkpoint();self.store.json('STOP_REASON.json',self.stop_detail);self.publish(True)
            except Exception:self.store.emergency(exc,self.engine.tick if self.engine else None)
            return self.status
        finally:
            if self.store:self.store.close()
