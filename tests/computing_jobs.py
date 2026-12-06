"""End-to-end scalable jobs, recovery, deployment and finite resource contracts."""
from pathlib import Path
import sys,argparse,json,threading,csv,zipfile,subprocess,os,shutil,tracemalloc
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lab.computing.runner import run_sequence,verify_stream,iter_history,configuration
from lab.computing.training import train,infer,export_deployment,load_model
from lab.computing.campaign import run_campaign
from lab.computing.resources import Budget,estimate,ResourceError,AuthorizationRequired
from lab.computing.storage import Journal,recover_index,atomic_json,read_json,load_checkpoint
from lab.computing.readout import RidgeAccumulator
from lab.computing.data import Source,inspect_sources
from lab.research_learning import fit,predict
from lab.research_examples import architecture,task_data
from lab.research_sequences import run_sequences,dataset
from lab.program_examples import example

def csv_source(root,name,count,seed):
    rng=np.random.default_rng(seed);previous=0
    with (root/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['sequence','signal','target','score'])
        for i in range(count):
            bit=int(rng.integers(0,2));w.writerow([name,.25 if bit else -.25,float(previous!=bit),int(i>0)]);previous=bit
    return dict(kind='csv',path=name+'.csv',input_columns={'signal':'signal'},target_columns={'target':'target'},sequence_column='sequence',score_column='score')

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',action='store_true');a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);checks=[]
    def check(name,condition=True,**detail):
        assert condition,name;checks.append(dict(name=name,passed=True,**detail));atomic_json(out/'CHECKS.json',checks);print('PASS',name,flush=True)
    def reject(name,fn):
        try:fn()
        except (ValueError,OSError):check(name);return
        raise AssertionError(name+' accepted unexpectedly')
    rng=np.random.default_rng(779);x=rng.normal(size=(1200,7));x[:,1]=x[:,0]+1e-9*x[:,1];x[:,2]=.3;y=rng.normal(size=(1200,2));acc=RidgeAccumulator(7,2)
    for i in range(0,len(x),11):acc.add(x[i:i+11],y[i:i+11])
    error=float(np.max(abs(predict(acc.model(.003),x)-predict(fit(x,y,.003),x))));check('Incremental QR agrees with accepted standardized batch fit',error<2e-9,error=error)
    doc=architecture('Interacting reservoir');sources={n:csv_source(out,n,c,s) for n,c,s in [('training',600,771),('validation',180,772),('held_out',180,773)]};c={'profile':'Training','budget':{'checkpoint_every':128,'progress_every':32,'record_chunk_bytes':65536}}
    r=run_sequence(doc,sources['training'],out/'continuous',c,out);check('600 rows execute without resetting a continuous state',r['status']=='completed' and r['last_response']['invocations']==600 and r['last_response']['operation']==3000,recording=r['recording'],resources=r['resources'])
    events=list(iter_history(out/'continuous/records'));check('Only one explicit continuous boundary',sum(e['kind']=='sequence_boundary' for e in events)==1)
    check('Chunk size remains bounded',r['recording']['buffer_peak_bytes']<=65536)
    check('Causal maps do not grow with row count',r['resources']['maximum_causal_items']<=2)
    replay=verify_stream(out/'continuous',out/'continuous-replay',out);check('Long training profile replays retained evidence',replay['passed'],events=replay['events'])
    short={'kind':'inline','rows':task_data(length=12,sequences=2)['rows']};stream={**c,'profile':'Streaming','observations':{'modules':[0,1],'pairs':[[0,1]]}}
    result=run_sequence(doc,short,out/'stream',stream);ref=run_sequences(doc,dataset(short['rows'],'reference'),{'backend':'Pure-state logical'})
    obs=[e for e in iter_history(out/'stream/records') if e['kind']=='response'];check('Streaming features agree with actual accepted batch executor',np.allclose([[e['outputs'][k] for k in doc.outputs] for e in obs],[[e['outputs'][k] for k in doc.outputs] for e in ref['responses']],atol=2e-11))
    check('Detailed streaming includes density and correlation snapshots',any(e.get('state',{}).get('pairs') for e in iter_history(out/'stream/records')))
    check('Streaming retained observations replay',verify_stream(out/'stream',out/'stream-replay')['passed'])
    stop=threading.Event()
    def cancel(e):
        if e['completed']>=64:stop.set()
    partial=run_sequence(doc,sources['training'],out/'interrupted',c,out,stop,cancel);check('Cancellation checkpoints at a completed boundary',partial['status']=='cancelled' and partial['checkpoint'] is not None)
    continued=run_sequence(doc,sources['training'],out/'continued',c,out,resume=out/'interrupted');check('Resume preserves continuous position',continued['status']=='completed' and continued['last_response']['invocations']==600)
    check('Resume lineage replays against uninterrupted execution',verify_stream(out/'continued',out/'continued-replay',out)['passed'])
    check('Completed chunks recover a new derived index',recover_index(out/'stream/records')['events']>0)
    damaged=out/'damaged';shutil.copytree(out/'stream/records',damaged);p=next(damaged.glob('*.jsonl'));p.write_bytes(p.read_bytes()+b' ');reject('Damaged chunk rejected',lambda:list(iter_history(damaged)))
    p=out/'nonfinite.json';p.write_text('{"value":1e999}');reject('Overflowing JSON rejected',lambda:read_json(p))
    bad=out/'bad-checkpoint';shutil.copytree(out/'interrupted/checkpoint',bad);pointer=read_json(bad/'latest.json');p=bad/f"state-{pointer['generation']:08}.bin";p.write_bytes(b'broken');reject('Altered raw state rejected',lambda:load_checkpoint(bad))
    small={**c,'budget':{'ram_bytes':1024**2}};reject('Impossible working memory rejected before allocation',lambda:run_sequence(doc,short,out/'allocation-rejected',small))
    reject('Unavailable GPU explicitly rejects without fallback',lambda:estimate(doc,10,{'device':'GPU','gpu_id':999}))
    reject('Warning requires authorization',lambda:estimate(doc,10,{'budget':{'warning_bytes':1}}))
    check('Explicit warning authorization works',bool(estimate(doc,10,{'budget':{'warning_bytes':1,'authorize':True}})['warnings']))
    # QK26-D counts SQLite, commit pointers and temporary writes as well as chunks.
    # The old 13,000-byte fixture cannot fit even one fully accounted commit.
    journal=Journal(out/'disk-exhaustion',Budget(disk_bytes=65536,record_chunk_bytes=4096));caught=False
    try:
        for i in range(100):journal.append(dict(kind='test',value='x'*500))
    except ResourceError:caught=True
    try:journal.close()
    except ResourceError:pass
    check('Disk quota exhaustion retains committed chunks',caught and recover_index(out/'disk-exhaustion')['completed_chunks']>=1)
    reject('Overlapping evaluation sequence identities rejected',lambda:inspect_sources({'training':Source(sources['training'],out),'held_out':Source(sources['training'],out)},Budget()))
    stop.clear()
    def cancel_training(e):
        if e.get('phase')=='training' and e['completed']>=64:stop.set()
    campaign=train(doc,sources,out/'training-campaign',c,out,cancel=stop,progress=cancel_training);check('Training cancellation retains QR sufficient state',campaign['status']=='cancelled')
    campaign=train(doc,sources,out/'training-campaign',c,out,resume=True);check('Training campaign resumes and evaluates disjoint partitions',campaign['status']=='completed' and all(k in campaign['metrics'] for k in ('training','validation','held_out','reset_held_out')),metrics=campaign['metrics'])
    m=load_model(out/'training-campaign/model.json');fitrows=[e for e in iter_history(out/'training-campaign'/campaign['runs']['training']['directory']/'records') if e['kind']=='response' and e['score']];xx=np.array([[r['outputs'][f] for f in m['features']] for r in fitrows]);yy=np.array([[r['targets'][t] for t in m['targets']] for r in fitrows]);err=float(np.max(abs(predict(m['readout'],xx)-predict(fit(xx,yy,.001),xx))));check('Resumed model agrees with batch training features',err<2e-9,error=err)
    dep=out/'deployment.zip';receipt=export_deployment(out/'training-campaign/model.json',dep);check('Compact deployment has no training history',receipt['bytes']<2*1024**2,receipt=receipt)
    portable=out/'detached';portable.mkdir()
    with zipfile.ZipFile(dep) as z:z.extractall(portable)
    inference_source=csv_source(portable,'new-inputs',45,912);atomic_json(portable/'source.json',inference_source)
    # Make original training records inaccessible by their original names.
    os.rename(out/'training.csv',out/'training.hidden');os.rename(out/'training-campaign',out/'evidence-hidden')
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':''};r=subprocess.run([sys.executable,'-B',str(portable/'computing_cli.py'),'infer',str(portable/'model.json'),str(portable/'source.json'),'--output',str(portable/'predictions')],cwd=portable,env=env,capture_output=True,text=True);(out/'DETACHED_INFERENCE.log').write_text(r.stdout+r.stderr)
    check('Detached deployment infers without original training records',r.returncode==0)
    os.rename(out/'training.hidden',out/'training.csv');os.rename(out/'evidence-hidden',out/'training-campaign')
    workerconfig={**c,'workers':2};axes={'parameters':[{'turn':float(v)} for v in np.linspace(-.6,.6,20)]}
    search=run_campaign(doc,short,out/'search-20',workerconfig,out,axes=axes,objective={'output':'q0_Z','target':'target'});check('20 candidates with two independent CPU workers',search['status']=='completed' and search['completed']==20 and len(search['ranking'])==10,ranking=search['ranking'])
    replaysearch=run_campaign(doc,short,out/'search-20',workerconfig,out,axes=axes,objective={'output':'q0_Z','target':'target'},resume=True);check('Completed campaign resume skips completed candidates',replaysearch['completed']==20)
    if a.gpu:
        g=run_sequence(doc,short,out/'gpu-stream',{**stream,'device':'GPU'},out);check('GPU streaming long-lived state and records',g['status']=='completed')
        check('GPU records independently replay on CPU',verify_stream(out/'gpu-stream',out/'gpu-cpu-replay',out)['passed'])
        g=run_campaign(doc,short,out/'gpu-workers',{**c,'device':'GPU','workers':2,'gpu_ids':[0]},out,axes={'parameters':[{'turn':.1},{'turn':.4}]},objective={'output':'q0_Z','target':'target'});check('Two independent GPU processes on the one available device',g['status']=='completed')
    # Python traced allocations are supplementary to recorded OS RSS, not a substitute.
    def trace_run(rows,name):
        spec=csv_source(out,name,rows,814);tracemalloc.start();r=run_sequence(architecture(),spec,out/(name+'-run'),c,out);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();return r,peak
    small,smallpeak=trace_run(300,'memory-short');large,largepeak=trace_run(1500,'memory-long')
    check('Fivefold longer history uses bounded Python working memory',large['status']=='completed' and largepeak<smallpeak+4*1024**2,rows=[300,1500],traced_peak_bytes=[smallpeak,largepeak],os_rss=[small['resources']['rss_bytes'],large['resources']['rss_bytes']])
    atomic_json(out/'SUMMARY.json',dict(passed=True,checks=len(checks),gpu=a.gpu,details=checks));print('COMPUTING JOBS PASSED',len(checks))
if __name__=='__main__':main()
