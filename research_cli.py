"""Run a declarative, self-contained Research job; Ctrl+C exports its bounded prefix."""
from pathlib import Path
import argparse,json,signal,threading
from lab.program import ProgramDocument
from quantum_research import *
def execute(job,cancel=None,progress=None):
    if job.get('schema')!='trioctagon-research-job' or job.get('version')!=1:raise ValueError('Expected a version-1 research job.')
    kind=job['kind']
    if kind=='branch':return make_branch(job['parent'],job['boundary'],job['changes'],cancel=cancel,progress=progress)
    if kind=='evaluate':return evaluate_readout(job['artifact'],job['data'],cancel,progress)
    d=ProgramDocument.from_external(job['architecture']);config=job.get('configuration',{})
    if kind=='sequence':return run_sequences(d,job['data'],config,cancel,progress)
    if kind=='train':return train_readout(d,job['training'],job['evaluation'],config,cancel,progress)
    if kind=='compare':
        selection=job.get('selection',{});candidates=candidate_grid(d,job['axes'],selection.get('mode','grid'),selection.get('count',8),selection.get('seed',42))
        return compare_architectures(candidates,job['data'],job['objective'],config,cancel,progress)
    raise ValueError('Unknown research job kind.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('job',type=Path);p.add_argument('--output',type=Path,required=True);args=p.parse_args();cancel=threading.Event();signal.signal(signal.SIGINT,lambda *_:cancel.set())
    try:
        if args.job.stat().st_size>128*1024**2:raise ValueError('Job exceeds 128 MiB.')
        result=execute(json.loads(args.job.read_text(encoding='utf-8')),cancel);export_result(args.output,result);print(json.dumps(dict(status=result['status'],output=str(args.output))));raise SystemExit(0 if result['status']=='completed' else 2)
    except (ValueError,KeyError,TypeError,OSError) as exc:p.exit(2,str(exc)+'\n')
