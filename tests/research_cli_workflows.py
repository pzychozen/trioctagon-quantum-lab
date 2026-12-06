"""Actual subprocess CLI jobs, including round-trip readout and branched replay."""
from pathlib import Path
import argparse,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from quantum_network import Architecture
from quantum_research import record_session,verify_branch
from lab.research_examples import architecture,task_data

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);checks={}
    def run(name,job,expected=0):
        source=a.output/(name+'_job.json');source.write_text(json.dumps(job),encoding='utf-8');dest=a.output/(name+'.json')
        r=subprocess.run([sys.executable,'-B',str(ROOT/'research_cli.py'),str(source),'--output',str(dest)],cwd=ROOT,capture_output=True,text=True,encoding='utf-8')
        (a.output/(name+'.stdout.txt')).write_text(r.stdout,encoding='utf-8');(a.output/(name+'.stderr.txt')).write_text(r.stderr,encoding='utf-8')
        assert r.returncode==expected,(name,r.stdout,r.stderr)
        checks[name]=True
        if not expected:
            assert dest.with_suffix('.csv').is_file();return json.loads(dest.read_text(encoding='utf-8'))
    doc=architecture();tr=task_data(sequences=2,length=4);ev=task_data(seed=711,partition='held',sequences=2,length=4)
    base=dict(schema='trioctagon-research-job',version=1,architecture=doc.external())
    r=run('sequence',{**base,'kind':'sequence','data':tr});assert r['status']=='completed'
    fit=run('train',{**base,'kind':'train','training':tr,'evaluation':ev,'configuration':{'sequence':{'quantization':{'outputs':{'step':.1}}}}})
    evaluation=run('evaluate',{**base,'kind':'evaluate','artifact':fit['artifact'],'data':ev})
    assert fit['held_out_predictions']==evaluation['predictions'];checks['quantized_reload']=True
    r=run('compare',{**base,'kind':'compare','data':ev,'axes':{'parameters':[{'turn':.1},{'turn':.4}]},'objective':{'output':'q0_Z','target':'target'}});assert len(r['ranking'])==2
    s=Architecture(architecture('Interacting reservoir')).session();s.invoke({'signal':.1});s.invoke({'signal':.3})
    branch=run('branch',{**base,'kind':'branch','parent':record_session(s),'boundary':5,'changes':[dict(kind='input',call='call-2',name='signal',value=-.3)]});verify_branch(branch);checks['branch_replay']=True
    run('reject_schema',{**base,'version':999,'kind':'sequence','data':tr},2)
    summary=dict(passed=all(checks.values()),checks=checks);(a.output/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
