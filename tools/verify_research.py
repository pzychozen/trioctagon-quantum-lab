"""Run the inherited release campaign and Research workflows in separate processes.

Use an untouched disposable extraction and a graphical Tk desktop. Each subprocess
retains its own log; a timeout or failure is never reported as a pass.
"""
from pathlib import Path
import argparse,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUTF8':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    tasks=[('accepted_release',[ROOT/'tools/verify_release.py','--output',out/'accepted']),('research_ui',[ROOT/'tests/workflows_research.py']),('research_demos',[ROOT/'tests/research_demos.py','--output',out/'demos']),('research_cli',[ROOT/'tests/research_cli_workflows.py','--output',out/'cli']),('external_research',[ROOT/'examples/external_research.py','--output',out/'external'])]
    runs=[]
    for name,argv in tasks:
        start=time.perf_counter();r=subprocess.run([sys.executable,'-B',*map(str,argv)],cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8')
        (out/(name+'.stdout.txt')).write_text(r.stdout,encoding='utf-8');(out/(name+'.stderr.txt')).write_text(r.stderr,encoding='utf-8');runs.append(dict(name=name,passed=r.returncode==0,exit_code=r.returncode,seconds=time.perf_counter()-start));(out/'RUNS.json').write_text(json.dumps(runs,indent=2)+'\n')
        print(name,'PASS' if r.returncode==0 else 'FAIL',flush=True)
        if r.returncode:print(r.stdout[-4000:]+r.stderr[-4000:]);raise SystemExit(r.returncode)
    result=dict(passed=True,runs=runs,accepted=json.loads((out/'accepted/SUMMARY.json').read_text()),research_ui=json.loads((out/'research_ui.stdout.txt').read_text()),demos=json.loads((out/'demos/SUMMARY.json').read_text()),cli=json.loads((out/'cli/SUMMARY.json').read_text()),external=json.loads((out/'external/SUMMARY.json').read_text()))
    (out/'SUMMARY.json').write_text(json.dumps(result,indent=2)+'\n');print('Extended release verification passed.')
if __name__=='__main__':main()
