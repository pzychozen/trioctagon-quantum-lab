"""Portable resource-aware jobs. Nothing uploads, installs, or executes arbitrary code."""
import os,sys
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ.setdefault(key,'1')
sys.dont_write_bytecode=True
import argparse,json,signal,threading,copy
from lab.computing.storage import read_json,atomic_json
from lab.computing.resources import estimate,Budget,memory,gpu_devices,AuthorizationRequired
from lab.computing.runner import configuration,run_sequence,verify_stream
from lab.computing.data import Source,inspect_sources
from lab.program import ProgramDocument

def load_job(path):
    job=read_json(path)
    allowed={'schema','version','action','architecture','configuration','source','sources','axes','jobs','objective','ridge','reset_control'}
    if job.get('schema')!='trioctagon-computing-job' or job.get('version')!=1 or set(job)-allowed:raise ValueError('Unknown computing job schema/version/fields.')
    if job['action'] not in ('sequence','train','campaign'):raise ValueError('Unsupported computing job action.')
    ProgramDocument.from_external(job['architecture'])
    job['configuration']=configuration(job.get('configuration'));job['configuration']['budget']['authorize']=False
    return job

def execute_job(job_path,output,authorize=False,resume=None,cancel=None,progress=None):
    path=Path(job_path).resolve();job=load_job(path);doc=ProgramDocument.from_external(job['architecture']);config=configuration(job.get('configuration'))
    if authorize:config['budget']['authorize']=True
    if config['profile']=='Full':
        if job['action']!='sequence' or resume:raise ValueError('Full compatibility mode supports a bounded sequence, not incremental resume/training. Use Research for legacy training.')
        from lab.research_sequences import run_sequences,dataset,export_result
        source=Source(job['source'],path.parent);info=inspect_sources({'sequence':source},Budget.parse(config['budget']))['sequence'];estimate(doc,info['rows'],config)
        if doc.qubits>6:raise ValueError('Complete Full logical densities require at most six modules.')
        doc.recording_profile='Full';data=dataset(list(source.rows()),'Computing Full compatibility')
        settings={k:v for k,v in config.items() if k in ('parameters','quantization','features','mode','repetitions')};settings['backend']='Pure-state logical'
        result=run_sequences(doc,data,settings,cancel,progress);out=Path(output);out.mkdir(parents=True,exist_ok=False);export_result(out/'full.json',result)
        return dict(status=result['status'],completed_rows=len(result['responses']),profile='Full',directory=str(out))
    if job['action']=='sequence':return run_sequence(doc,job['source'],output,config,path.parent,cancel,progress,resume)
    if job['action']=='train':
        from lab.computing.training import train
        return train(doc,job['sources'],output,config,path.parent,job.get('ridge',.001),cancel,progress,bool(resume),job.get('reset_control',True))
    from lab.computing.campaign import run_campaign
    return run_campaign(doc,job.get('source'),output,config,path.parent,job.get('axes'),job.get('jobs'),job.get('objective'),cancel,progress,bool(resume))

def main(argv=None):
    p=argparse.ArgumentParser(description='Offline scalable computing; explicit resources, no fallback or uploads.');sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('devices')
    a=sub.add_parser('estimate');a.add_argument('job',type=Path);a.add_argument('--authorize',action='store_true')
    a=sub.add_parser('execute');a.add_argument('job',type=Path);a.add_argument('--output',type=Path,required=True);a.add_argument('--authorize',action='store_true');a.add_argument('--resume',nargs='?',const='campaign');a.add_argument('--quiet',action='store_true')
    a=sub.add_parser('infer');a.add_argument('model',type=Path);a.add_argument('source',type=Path,help='Source JSON; CSV paths relative to its directory');a.add_argument('--output',type=Path,required=True);a.add_argument('--device',choices=('CPU','GPU','Disk'));a.add_argument('--gpu-id',type=int,default=0);a.add_argument('--budget',type=Path);a.add_argument('--authorize',action='store_true')
    a=sub.add_parser('replay');a.add_argument('directory',type=Path);a.add_argument('--output',type=Path,required=True);a.add_argument('--root',type=Path,default=Path('.'));a.add_argument('--numerical-equivalence',action='store_true');a.add_argument('--authorize',action='store_true')
    a=sub.add_parser('recover-index');a.add_argument('directory',type=Path)
    a=sub.add_parser('export');a.add_argument('kind',choices=('model','deployment','training','live','research'));a.add_argument('source',type=Path);a.add_argument('destination',type=Path);a.add_argument('--job',type=Path)
    args=p.parse_args(argv);stop=threading.Event()
    def interrupt(*_):stop.set();print(json.dumps(dict(kind='cancellation_requested',scope='At next completed operation boundary')),flush=True)
    signal.signal(signal.SIGINT,interrupt)
    def emit(event):
        if not getattr(args,'quiet',False):print(json.dumps(event,allow_nan=False),flush=True)
    try:
        if args.command=='devices':result=dict(memory=memory(),gpu=gpu_devices())
        elif args.command=='estimate':
            j=load_job(args.job);d=ProgramDocument.from_external(j['architecture']);c=configuration(j.get('configuration'));c['budget']['authorize']=args.authorize or c['budget']['authorize']
            if 'jobs' in j:
                result={}
                for i,job in enumerate(j['jobs']):
                    source=Source(job.get('source',j.get('source')),args.job.parent);info=inspect_sources({'job':source},Budget.parse(c['budget']))['job'];result[str(i)]=estimate(ProgramDocument.from_external(job.get('architecture',j['architecture'])),info['rows'],{**c,**job.get('configuration',{}),'workers':1})
                result={'independent_plans':result,'scope':'Per-job estimates; execution additionally validates aggregate concurrency and storage.'}
            else:
                sources=j.get('sources',{'sequence':j.get('source')});info=inspect_sources({k:Source(v,args.job.parent) for k,v in sources.items()},Budget.parse(c['budget']));count=__import__('math').prod(len(v) for v in j['axes'].values()) if 'axes' in j else 1;result={k:estimate(d,v['rows'],c,count) for k,v in info.items()}
        elif args.command=='execute':result=execute_job(args.job,args.output,args.authorize,args.resume,stop,emit)
        elif args.command=='infer':
            from lab.computing.training import infer
            overrides={}
            if args.device:overrides.update(device=args.device,gpu_id=args.gpu_id)
            if args.budget:
                overrides['budget']=read_json(args.budget);overrides['budget']['authorize']=False
            if args.authorize:
                from lab.computing.training import load_model
                overrides['budget']={**load_model(args.model)['configuration']['budget'],**overrides.get('budget',{}),'authorize':True}
            result=infer(args.model,read_json(args.source),args.output,args.source.parent,overrides,stop,emit)
        elif args.command=='replay':result=verify_stream(args.directory,args.output,args.root,args.numerical_equivalence,args.authorize)
        elif args.command=='recover-index':
            from lab.computing.storage import recover_index
            result=recover_index(args.directory)
        else:
            from lab.computing.exports import export_live,export_training,export_research
            from lab.computing.training import export_deployment,load_model
            if args.kind=='model':
                if args.destination.exists():raise ValueError('Model export destination exists.')
                a=load_model(args.source);atomic_json(args.destination,a);result=dict(model=str(args.destination))
            elif args.kind=='deployment':result=export_deployment(args.source,args.destination)
            elif args.kind=='live':result=export_live(args.source,args.destination)
            elif args.kind=='research':result=export_research(args.source,args.destination)
            else:
                if not args.job:raise ValueError('Training export needs --job.')
                result=export_training(args.job,args.source,args.destination)
        print(json.dumps(result,allow_nan=False),flush=True);return 0 if result.get('status','completed')=='completed' else 2
    except Exception as exc:
        result=dict(status='rejected',error=str(exc))
        if isinstance(exc,AuthorizationRequired):result['estimate']=exc.estimate
        print(json.dumps(result,allow_nan=False),flush=True);return 2

if __name__=='__main__':raise SystemExit(main())
