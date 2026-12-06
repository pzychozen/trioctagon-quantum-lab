"""Portable command jobs and all export scopes, including restored training."""
from pathlib import Path
import sys,argparse,subprocess,json,zipfile,threading
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lab.computing.storage import atomic_json,read_json
from lab.research_examples import task_data

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);runs=[]
    def call(name,argv,expected=0):
        r=subprocess.run([sys.executable,'-B',*map(str,argv)],cwd=ROOT,capture_output=True,text=True,encoding='utf-8');(out/(name+'.log')).write_text(r.stdout+r.stderr,encoding='utf-8');runs.append(dict(name=name,exit_code=r.returncode));assert r.returncode==expected,(name,r.stdout[-2000:]+r.stderr[-2000:]);return json.loads(r.stdout.splitlines()[-1]) if r.stdout.rstrip().endswith('}') else None
    cli=ROOT/'computing_cli.py';jobs=out/'jobs';call('generate',[ROOT/'examples/scalable_jobs.py','--output',jobs]);call('estimate',[cli,'estimate',jobs/'sequence.json']);call('independent-estimate',[cli,'estimate',jobs/'independent.json'])
    call('run',[cli,'execute',jobs/'sequence.json','--output',jobs/'run','--quiet']);call('training',[cli,'execute',jobs/'training.json','--output',jobs/'trained','--quiet']);call('independent-workers',[cli,'execute',jobs/'independent.json','--output',jobs/'independent','--quiet'])
    call('inference',[cli,'infer',jobs/'trained/model.json',jobs/'inference-source.json','--output',jobs/'predictions'])
    for kind,source in [('model',jobs/'trained/model.json'),('deployment',jobs/'trained/model.json'),('live',jobs/'run'),('training',jobs/'trained'),('research',jobs)]:
        args=[cli,'export',kind,source,out/(kind+('.json' if kind=='model' else '.zip'))]
        if kind=='training':args+=['--job',jobs/'training.json']
        call('export-'+kind,args)
    restored=out/'restored';restored.mkdir()
    with zipfile.ZipFile(out/'training.zip') as z:z.extractall(restored)
    call('resume-exported-training',[cli,'execute',restored/'training.json','--output',restored/'trained','--resume','--quiet'])
    full=read_json(jobs/'sequence.json');full['source']={'kind':'inline','rows':task_data(length=8,sequences=1)['rows']};full['configuration']['profile']='Full';atomic_json(jobs/'full.json',full);call('full-recorder',[cli,'execute',jobs/'full.json','--output',jobs/'full','--quiet'])
    disk=read_json(jobs/'full.json');disk['configuration'].update(device='Disk',profile='Streaming',budget={'ram_bytes':96*1024**2,'chunk_bytes':4096,'record_chunk_bytes':65536});atomic_json(jobs/'disk.json',disk);call('small-budget-disk',[cli,'execute',jobs/'disk.json','--output',jobs/'disk','--quiet'])
    warning=read_json(jobs/'sequence.json');warning['configuration']['budget']['warning_bytes']=1;atomic_json(jobs/'warning.json',warning);call('warning-rejected',[cli,'estimate',jobs/'warning.json'],2);call('warning-authorized',[cli,'estimate',jobs/'warning.json','--authorize'])
    atomic_json(out/'SUMMARY.json',dict(passed=True,checks=len(runs),runs=runs));print('CLI workflows passed',len(runs))
if __name__=='__main__':main()
