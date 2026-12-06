"""Incremental experiments with bounded live state, checkpoints and lineage."""
from pathlib import Path
from dataclasses import asdict
import copy,time,os,json
from ..program import ProgramDocument
from ..research_quantization import grid
from .data import Source,inspect_sources
from .resources import Budget,estimate,ResourceError,process_memory
from .session import ScalableSession
from .storage import Journal,atomic_json,digest,hash_file,read_json,iter_events,save_checkpoint,load_checkpoint,journal_anchor,check_anchor

CONFIG={'device','gpu_id','gpu_ids','workers','profile','budget','observations','parameters','quantization','features','mode','repetitions','storage','input_transform'}
def source_identity():
    root=Path(__file__).resolve().parents[2]
    paths=[root/'accepted_qk20/qk20/runtime.py']+sorted(p for p in (root/'lab').glob('*.py') if not p.name.startswith('ui'))+sorted((root/'lab/computing').glob('*.py'))
    return {p.relative_to(root).as_posix():hash_file(p) for p in paths}
def configuration(value):
    c=copy.deepcopy(value or {})
    if set(c)-CONFIG:raise ValueError('Unknown computing configuration: '+str(set(c)-CONFIG))
    c.setdefault('device','CPU');c.setdefault('profile','Training');c.setdefault('mode','Persistent');c.setdefault('repetitions',1);c.setdefault('workers',1)
    if c['mode'] not in ('Persistent','Fresh'):raise ValueError('Mode must be Persistent or Fresh.')
    c['budget']=asdict(Budget.parse(c.get('budget')));return c

def portable_configuration(value):
    c=configuration(value);c.pop('storage',None);c['budget']['authorize']=False
    return c
def iter_history(journal,through=None,root=None,depth=0):
    path=Path(journal).resolve();root=Path(root).resolve() if root else path.parent.parent
    if depth>64 or not path.is_relative_to(root):raise ValueError('Journal lineage exceeds its declared directory/depth boundary.')
    header=read_json(path/'journal.json');parent=header.get('parent')
    if parent:
        target=(path/parent['path']).resolve()
        if not target.is_relative_to(root):raise ValueError('Journal parent escapes campaign directory.')
        check_anchor(target,parent['anchor'],prefix=True)
        yield from iter_history(target,parent['through'],root,depth+1)
    yield from iter_events(path,through)

def run_sequence(document,source,output,config=None,root='.',cancel=None,progress=None,resume=None,consumer=None,quota_scope=None):
    """No historical list in RAM. Resume into a NEW sibling directory."""
    started=time.perf_counter();doc=ProgramDocument.from_network(document);config=configuration(config);budget=Budget.parse(config['budget']);out=Path(output).resolve();config['storage']=str(out)
    if out.exists():raise ValueError('Job output already exists; choose a new directory or resume into a new sibling.')
    source=source if isinstance(source,Source) else Source(source,root);info=inspect_sources({'sequence':source},budget)['sequence'];plan=estimate(doc,info['rows'],config)
    if config['workers']!=1:raise ValueError('One sequence has one joint state. Use independent campaign workers, not state splitting.')
    if config['profile']=='Full':raise ValueError('Full uses the preserved Research recorder; choose Streaming/Training for this incremental runner.')
    features=config.get('features',list(doc.outputs))
    if not features or len(set(features))!=len(features) or set(features)-set(doc.outputs):raise ValueError('Select available distinct output features.')
    if set(info['input_names'])-set(doc.inputs):raise ValueError('Dataset names do not match architecture bindings.')
    portable=portable_configuration(config);identity=digest(dict(architecture=doc.external(),source_sha256=source.sha256,source_spec=source.spec,configuration=portable));sources=source_identity()
    parent=None;restored=None;cursor=0;sid=None;active=None;last=None;completed_operations=0;session=None;checkpoint_receipt=None;totals={};checkpoint_seconds=0.;checkpoint_writes=0
    if resume:
        old=Path(resume).resolve()
        if old.parent!=out.parent:raise ValueError('Resume output must be a new sibling of the source run for portable relative lineage.')
        restored,vector=load_checkpoint(old/'checkpoint');m=restored['metadata']
        if m['job_identity']!=identity or m['source_identity']!=sources:raise ValueError('Resume job/source identity changed.')
        old_job=read_json(old/'job.json')
        if old_job['job_identity']!=identity:raise ValueError('Resume architecture/configuration/data identity changed.')
        check_anchor(old/'records',m['journal_anchor'],prefix=True)
        for _ in iter_events(old/'records',m['journal_events']):pass
        source.unchanged();cursor=m['cursor'];sid=m['sequence'];active=m['active'];completed_operations=m['completed_operations'];last=m.get('last_response')
        parent=dict(path=os.path.relpath(old/'records',out/'records'),through=m['journal_events'],anchor=m['journal_anchor'])
        if consumer:consumer.restore(m.get('consumer'))
        totals=m.get('resource_totals',{})
    out.mkdir(parents=True)
    journal=Journal(out/'records',budget,parent);journal.disk.root=out
    if quota_scope:
        scope_root=Path(quota_scope['root']).resolve()
        if not out.is_relative_to(scope_root):raise ValueError('Campaign quota scope must contain the run.')
        journal.disk.shared_scope=quota_scope
    elif resume:
        retained=[];ancestor=Path(resume).resolve()
        while ancestor not in retained:
            retained.append(ancestor);parent_record=read_json(ancestor/'records/journal.json').get('parent')
            if not parent_record:break
            ancestor=(ancestor/'records'/parent_record['path']).resolve().parent
            if ancestor.parent!=out.parent or len(retained)>64:raise ValueError('Invalid retained quota lineage.')
        journal.disk.retained_roots=retained
    atomic_json(out/'job.json',dict(schema='trioctagon-scalable-sequence',version=1,job_identity=identity,architecture=doc.external(),source=info,configuration=portable,plan=plan,source_identity=sources,resume_parent=None if not resume else Path(resume).name))
    if restored:
        m=restored['metadata'];s=m['session']
        with journal.disk.transaction((16*(1<<doc.qubits) if config['device']=='Disk' else 0)+65536):
            session=ScalableSession(doc,config,s['initial_inputs'],s['initial_parameters'],sink=lambda _:None,state_path=out/'live-state.bin');session.restore(s,vector);session.sink=journal.append
        journal.append(dict(kind='resume',cursor=cursor,active=active,state=session.snapshot(config['profile']=='Streaming'),checkpoint_sha256=restored['vector']['sha256']))
    def checkpoint():
        nonlocal checkpoint_receipt,checkpoint_seconds,checkpoint_writes
        if session is None:return
        journal.flush();metadata=dict(job_identity=identity,source_identity=sources,cursor=cursor,sequence=sid,active=active,completed_operations=completed_operations,last_response=last,journal_events=journal.events,journal_anchor=journal_anchor(out/'records'),resource_totals=totals,session=session.checkpoint(),consumer=None if consumer is None else consumer.external())
        began=time.perf_counter();checkpoint_receipt=save_checkpoint(out/'checkpoint',session.state,metadata,journal.disk);checkpoint_seconds+=time.perf_counter()-began;checkpoint_writes+=1
        if consumer and hasattr(consumer,'intermediate'):consumer.intermediate(out)
    status='completed';error=None;result=None
    additive={'execution_seconds','diagnostic_observation_seconds','bytes_read','bytes_written','host_device_transfer_bytes','gate_seconds','observation_seconds'}
    def measured():
        if session is None:return totals.copy()
        values=dict(**session.state.metrics(),execution_seconds=session.elapsed,diagnostic_observation_seconds=session.observation_elapsed,maximum_causal_items=session.maximum_causal_items)
        return {k:(totals.get(k,0)+v if k in additive else max(totals.get(k,0),v) if isinstance(v,(int,float)) else v) for k,v in values.items()}
    try:
        for i,row in enumerate(source.rows(cursor),start=cursor):
            if cancel and cancel.is_set():status='cancelled';break
            from .encoding import encode_row
            original_inputs=copy.deepcopy(row['inputs']);row=encode_row(row,config)
            current_sid=row['sequence'] if config['mode']=='Persistent' else f'fresh-row-{i}'
            if session is None or current_sid!=sid:
                if active:raise ValueError('Resume sequence boundary changed.')
                if session:totals=measured();session.close()
                if config['device']=='Disk' and (out/'live-state.bin').exists():
                    # Only this run's disposable live file is replaced at an explicit reset.
                    (out/'live-state.bin').unlink()
                journal.flush()
                with journal.disk.transaction((16*(1<<doc.qubits) if config['device']=='Disk' else 0)+65536):
                    session=ScalableSession(doc,config,row['inputs'],config.get('parameters'),journal.append,out/'live-state.bin')
                sid=current_sid
                journal.append(dict(kind='sequence_boundary',sequence=row['sequence'],row=i,reset=True))
                if checkpoint_receipt is None:checkpoint()
            rep=active['repetition'] if active else 0;queued=active.get('queued',False) if active else False
            while rep<config['repetitions']:
                if not queued:session.queue(row['inputs'],config.get('parameters'));queued=True
                active=dict(row=i,repetition=rep,queued=True)
                while session.position<len(session.current['gates']):
                    if cancel and cancel.is_set():status='cancelled';break
                    session.step();completed_operations+=1
                if status=='cancelled':break
                rep+=1;queued=False;active=dict(row=i,repetition=rep,queued=False)
            if status=='cancelled':break
            raw=session.read(features)
            if any(v is None for v in raw.values()):raise ValueError('Unavailable selected measurement output; use a supported diagnostic or schedule its measurement.')
            values={n:grid(v,config.get('quantization',{}).get('outputs')) for n,v in raw.items()}
            response=dict(kind='response',row=i,sequence=row['sequence'],score=row['score'],requested=row['inputs'],effective_inputs=session.current['inputs'],targets=row['targets'],raw_outputs=raw,outputs=values,quantization=session.current['quantization'],operation=session.index,invocations=session.calls,model_time=session.model_time,branch_probability=session.branch_probability,branch_log_probability=session.branch_log_probability)
            if consumer:response['readout']=consumer.add(response)
            response['requested']=original_inputs
            journal.append(response);last=response;cursor=i+1;active=None
            if cursor%budget.checkpoint_every==0:checkpoint()
            if cursor%budget.progress_every==0 or cursor==info['rows']:
                event=dict(kind='progress',completed=cursor,total=info['rows'],outputs=values,parameters=session.parameters,model_time=session.model_time,resources={**measured(),**process_memory()},recording=journal.summary(),storage_free_bytes=__import__('shutil').disk_usage(out).free)
                if consumer and hasattr(consumer,'progress'):event['metrics']=consumer.progress()
                atomic_json(out/'progress.json',event)
                if progress:progress(event)
        source.unchanged();checkpoint()
    except Exception as exc:
        status='rejected';error=str(exc)
        try:
            if session is not None and not session.failed:checkpoint()
        except Exception as secondary:error+='; checkpoint: '+str(secondary)
    finally:
        metrics={**measured(),**process_memory(), 'checkpoint_seconds':checkpoint_seconds,'checkpoint_writes':checkpoint_writes}
        try:journal.close()
        except Exception as exc:status='rejected';error=(error or '')+'; record flush: '+str(exc)
        result=dict(schema='trioctagon-scalable-result',version=1,status=status,error=error,job_identity=identity,completed_rows=cursor,planned_rows=info['rows'],completed_operations=completed_operations,active=active,last_response=last,features=features,recording=journal.summary(),resources=metrics,wall_seconds=time.perf_counter()-started,checkpoint=checkpoint_receipt,consumer=None if consumer is None else consumer.external(),profile=config['profile'],scope='Incremental records with bounded buffers; complete joint quantum state retained. Replay validates retained profile evidence. A resumed attempt preserves its parent and explicitly supersedes the uncheckpointed suffix.')
        result.update(job_file_sha256=hash_file(out/'job.json'),journal_anchor=journal_anchor(out/'records'))
        atomic_json(out/'result.json',result)
        if session:session.close()
    return result

def verify_stream(directory,output,root='.',numerical_equivalence=False,authorize=False):
    """Re-execute source inputs and compare retained numerical/causal records."""
    from ..replay import compare,deterministic
    original=Path(directory);job=read_json(original/'job.json');result=read_json(original/'result.json')
    if result['status']!='completed':raise ValueError('Partial campaigns can resume; complete replay comparison requires a completed result.')
    recorded_configuration=copy.deepcopy(job['configuration'])
    identity=digest(dict(architecture=job['architecture'],source_sha256=job['source']['sha256'],source_spec=job['source']['spec'],configuration=recorded_configuration))
    if identity!=job['job_identity'] or identity!=result['job_identity'] or hash_file(original/'job.json')!=result['job_file_sha256']:raise ValueError('Replay architecture/configuration/job identity mismatch.')
    source=Source(job['source']['spec'],root)
    exact_source=source.sha256==job['source']['sha256']
    if not exact_source and not numerical_equivalence:raise ValueError('Replay original source bytes changed. Numerical-equivalence comparison requires an explicit option.')
    check_anchor(original/'records',result['journal_anchor'])
    if result['recording']['events']!=result['journal_anchor']['events'] or result['recording']['chunks']!=result['journal_anchor']['chunks'] or result['recording']['committed_tail_sha256']!=result['journal_anchor']['tail_sha256']:raise ValueError('Result/journal completion summary mismatch.')
    config=copy.deepcopy(recorded_configuration);config['device']='CPU';config['budget']['authorize']=bool(authorize)
    # Resource device is an execution choice; original precise source identity is still checked.
    if job['source_identity']!=source_identity():raise ValueError('Replay source identity mismatch.')
    actual=run_sequence(ProgramDocument.from_external(job['architecture']),source,output,config,root)
    if actual['status']!='completed':raise ValueError('Replay did not complete.')
    def retained(path):
        for e in iter_history(Path(path)/'records'):
            if e['kind'] in ('initialize','response','operation','invocation','invocation_end','sequence_boundary'):
                e=copy.deepcopy(e);e.pop('readout',None);yield e
    from itertools import zip_longest
    count=0
    for a,b in zip_longest(retained(original),retained(output)):
        if a is None or b is None:raise ValueError('Replay record count differs.')
        compare(deterministic(a),deterministic(b),'stream');count+=1
    return dict(passed=True,events=count,profile=result['profile'],mode='numerical-equivalence' if numerical_equivalence else 'exact-source',exact_source_bytes=exact_source,scope='Architecture, recorded configuration, software identity, journal anchors, initialization and retained deterministic events verified. Numerical mode explicitly permits changed data bytes; performance/readout prediction fields excluded.')
