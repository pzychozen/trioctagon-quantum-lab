"""Independent process workers with bounded scheduling and disk-backed rankings."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import copy,math,sqlite3,multiprocessing,time,json,os
from ..program import ProgramDocument
from ..research_comparison import variant
from .runner import run_sequence,configuration,source_identity,portable_configuration
from .resources import Budget,estimate,ResourceError,AuthorizationRequired
from .storage import atomic_json,read_json,digest
from .data import Source,inspect_sources
from .readout import Metrics
from .locking import single_controller

class FileCancellation:
    def __init__(self,path):self.path=Path(path)
    def is_set(self):return self.path.exists()

class Objective:
    def __init__(self,spec):self.spec=spec;self.metrics=Metrics()
    def add(self,row):
        if row['score']:self.metrics.add([row['targets'][self.spec['target']]],[row['outputs'][self.spec['output']]])
        return None
    def external(self):return dict(spec=self.spec,metrics=vars(self.metrics))
    def restore(self,data):
        if data['spec']!=self.spec:raise ValueError('Objective checkpoint mismatch.')
        self.metrics.__dict__.update(data['metrics'])
    def progress(self):return self.metrics.result()

def variants(document,axes):
    if not isinstance(axes,dict) or not axes or any(not isinstance(v,list) or not v for v in axes.values()):raise ValueError('Axes require nonempty explicit option lists.')
    names=list(axes);sizes=[len(axes[k]) for k in names]
    for i in range(math.prod(sizes)):
        index=i;choice={}
        for name,size in reversed(list(zip(names,sizes))):choice[name]=axes[name][index%size];index//=size
        c=variant(document,choice);c['name']=f'candidate-{i:06}';yield c

def _execute(job):
    try:
        consumer=None if not job['objective'] else Objective(job['objective'])
        result=run_sequence(ProgramDocument.from_external(job['architecture']),job['source'],job['output'],job['config'],job['root'],FileCancellation(job['cancel']),resume=job['resume'],consumer=consumer,quota_scope=job['quota_scope'])
        return dict(status=result['status'],error=result['error'],operations=result['completed_operations'],wall_seconds=result['wall_seconds'],resources=result['resources'],mse=None if not consumer or not consumer.metrics.count or result['status']!='completed' else consumer.metrics.result()['mse'])
    except Exception as exc:return dict(status='rejected',error=str(exc),operations=0,mse=None)

@single_controller
def run_campaign(document,source,output,config=None,root='.',axes=None,jobs=None,objective=None,cancel=None,progress=None,resume=False):
    """Axes vary independent architectures/parameters. jobs may vary independent CSV sources.

    Each worker owns one COMPLETE joint state. A single sequence never migrates
    between workers. No distributed-state or tensor factorization is implied.
    """
    if (axes is None)==(jobs is None):raise ValueError('Declare axes or independent jobs, not both.')
    config=configuration(config);b=Budget.parse(config['budget']);out=Path(output).resolve();doc=ProgramDocument.from_network(document)
    count=math.prod(len(v) for v in axes.values()) if axes is not None else len(jobs)
    if not 1<=count<=b.max_candidates:raise ResourceError('Independent job count exceeds the explicit candidate budget.')
    if count*4096>b.disk_bytes:raise ResourceError('Candidate metadata alone exceeds the disk budget.')
    if count*4096>=b.warning_bytes and not b.authorize:raise AuthorizationRequired(dict(warnings=['Minimum campaign metadata exceeds the storage warning threshold'],minimum_disk_bytes=count*4096,candidates=count))
    if objective and set(objective)!={'output','target'}:raise ValueError('Objective needs output and target.')
    def candidates():
        if axes is not None:yield from variants(doc,axes)
        else:
            for i,j in enumerate(jobs):
                if set(j)-{'name','source','architecture','configuration'}:raise ValueError('Unknown independent job field.')
                yield dict(name=j.get('name',f'job-{i:06}'),architecture=j.get('architecture',doc.external()),configuration=j.get('configuration',{}),source=j.get('source',source))
    operations=0;disk=0;peak_ram=0;peak_vram=0;max_rows=0;max_gates=doc;max_repeat=1
    source_hashes={}
    for c in candidates():
        d=ProgramDocument.from_external(c['architecture']);s=Source(c.get('source',source),root);info=inspect_sources({'job':s},b)['job'];settings={**config,**c['configuration'],'workers':1,'storage':str(out)}
        if c['configuration'].keys()-{'parameters','repetitions','quantization','mode','features','observations'}:raise ValueError('Candidate may vary computation, not campaign resource/device authorization.')
        if objective and (objective['output'] not in d.outputs or objective['target'] not in info['target_names']):raise ValueError('Objective unavailable in candidate/source.')
        p=estimate(d,info['rows'],settings);operations+=p['operations'];disk+=p['permanent_disk_bytes']+p['temporary_disk_bytes'];peak_ram=max(peak_ram,p['ram_bytes']);peak_vram=max(peak_vram,p['vram_bytes']);max_rows=max(max_rows,info['rows']);max_repeat=max(max_repeat,settings['repetitions'])
        if len(d.gates)>len(max_gates.gates) or d.qubits>max_gates.qubits:max_gates=d
        source_hashes[digest(s.spec)]=s.sha256
    plan=estimate(max_gates,max_rows,{**config,'storage':str(out),'repetitions':max_repeat},count)
    if operations>b.max_operations or disk>b.disk_bytes:raise ResourceError('Aggregate independent campaign exceeds operation/storage budgets.')
    if peak_ram*config['workers']>b.ram_bytes or peak_vram*config['workers']>b.vram_bytes:raise ResourceError('Concurrent independent workers exceed aggregate memory budgets.')
    if disk+b.reserve_disk_bytes>plan['hardware']['disk_free_bytes']:raise ResourceError('Aggregate campaign exceeds available disk including reserve.')
    available=plan['hardware']['memory']['available']
    if available and peak_ram*config['workers']>.9*available:raise ResourceError('Concurrent worker RAM exceeds available hardware capacity.')
    plan.update(operations=operations,campaign_disk_bound_bytes=disk)
    if disk>=b.warning_bytes and not b.authorize:raise AuthorizationRequired(dict(warnings=['Aggregate campaign storage exceeds the warning threshold'],disk_bytes=disk,candidates=count))
    identity=digest(dict(architecture=doc.external(),source=source,source_hashes=source_hashes,axes=axes,jobs=jobs,objective=objective,configuration=portable_configuration(config)));record=out/'campaign.json'
    if resume:
        existing=read_json(record)
        if existing['identity']!=identity or existing['source_identity']!=source_identity():raise ValueError('Campaign resume identity changed.')
    else:out.mkdir(parents=True,exist_ok=False)
    stop=out/'cancel.request'
    if stop.exists():stop.unlink() # Only this campaign's acknowledged cancellation token.
    db=sqlite3.connect(out/'ranking.sqlite3');db.execute('PRAGMA cache_size=-2048');db.execute('CREATE TABLE IF NOT EXISTS results (id INTEGER PRIMARY KEY,name TEXT,sha256 TEXT,status TEXT,mse REAL,directory TEXT,result TEXT)');db.commit()
    meta=dict(schema='trioctagon-independent-campaign',version=1,identity=identity,source_identity=source_identity(),status='running',candidates=count,plan=plan,objective=objective,scope='Independent complete joint states; no distributed joint-state execution. Dataset-specific rankings are engineering evidence, not a quantum advantage.')
    atomic_json(record,meta);iterator=enumerate(candidates());pending={};finished=0;failed=0;started=time.perf_counter();workers=config['workers'];gpuids=config.get('gpu_ids',[config.get('gpu_id',0)])
    def submit(pool,item):
        nonlocal finished
        i,c=item;old=db.execute('SELECT status,directory FROM results WHERE id=?',(i,)).fetchone()
        if old and old[0]=='completed':finished+=1;return False
        attempt=0;path=out/f'job-{i:06}'
        while path.exists():attempt+=1;path=out/f'job-{i:06}-{attempt:03}'
        previous=None if not old or not (out/old[1]/'checkpoint/latest.json').exists() else str(out/old[1])
        settings={**config,**c['configuration'],'workers':1,'gpu_id':gpuids[i%len(gpuids)]};settings.pop('gpu_ids',None)
        job=dict(architecture=c['architecture'],source=c.get('source',source),output=str(path),config=settings,root=str(Path(root).resolve()),cancel=str(stop),resume=previous,objective=objective,quota_scope={'root':str(out),'bytes':b.disk_bytes})
        db.execute('INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?)',(i,c['name'],digest(c),'running',None,path.name,'{}'));db.commit()
        f=pool.submit(_execute,job);pending[f]=(i,c,path);return True
    try:
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            exhausted=False
            while pending or not exhausted:
                if cancel and cancel.is_set():stop.touch(exist_ok=True);exhausted=True
                while len(pending)<workers and not exhausted:
                    try:submit(pool,next(iterator))
                    except StopIteration:exhausted=True
                if not pending:continue
                done,_=wait(pending,timeout=.15,return_when=FIRST_COMPLETED)
                for f in done:
                    i,c,path=pending.pop(f);r=f.result();finished+=1;failed+=r['status']=='rejected'
                    db.execute('INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?)',(i,c['name'],digest(c),r['status'],r['mse'],path.name,json.dumps(r,allow_nan=False)));db.commit()
                    event=dict(kind='ranking',completed=finished,total=count,candidate=dict(name=c['name'],**r),running_workers=len(pending));atomic_json(out/'progress.json',event)
                    if progress:progress(event)
    finally:db.commit()
    top=[dict(id=r[0],name=r[1],mse=r[2],directory=r[3]) for r in db.execute('SELECT id,name,mse,directory FROM results WHERE status="completed" AND mse IS NOT NULL ORDER BY mse,id LIMIT 10')]
    completed=db.execute('SELECT count(*) FROM results WHERE status="completed"').fetchone()[0];db.close()
    meta.update(status='completed' if completed==count else 'cancelled' if stop.exists() else 'rejected',completed=completed,ranking=top,wall_seconds=time.perf_counter()-started,ranking_scope='Top ten loaded; complete compact ranking and per-candidate receipts remain in SQLite. All candidate evidence stays on disk.')
    atomic_json(record,meta);return meta
