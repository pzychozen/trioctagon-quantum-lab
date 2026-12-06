"""Complete scoped release checks. Run on a disposable extraction with Tk display.

Raw logs may contain the local execution path. Keep them private when sharing.
This wrapper executes components separately, preserving every failure and log.
"""
from pathlib import Path
import argparse,os,json,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    for rel in ('evidence','evidence/qk22','evidence/network','evidence/observation','evidence/qk24','evidence/qk25'):(ROOT/rel).mkdir(exist_ok=True)
    runs=[];environment={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUTF8':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    tasks=[('accepted_and_qk25',[ROOT/'tests/replay_qk25.py','--output',out/'application']),('release_ui',[ROOT/'tests/workflows_release.py']),('endurance_and_replay',[ROOT/'tests/release_endurance.py','--output',out/'endurance'])]
    for name,argv in tasks:
        start=time.perf_counter();r=subprocess.run([sys.executable,'-B',*map(str,argv)],cwd=ROOT,env=environment,capture_output=True,text=True,encoding='utf-8')
        (out/(name+'.stdout.txt')).write_text(r.stdout,encoding='utf-8');(out/(name+'.stderr.txt')).write_text(r.stderr,encoding='utf-8');runs.append(dict(name=name,exit_code=r.returncode,seconds=time.perf_counter()-start,passed=r.returncode==0));(out/'RUNS.json').write_text(json.dumps(runs,indent=2)+'\n')
        print(name,'PASS' if r.returncode==0 else 'FAIL',flush=True)
        if r.returncode:print(r.stderr[-4000:]);raise SystemExit(r.returncode)
    result=dict(passed=True,runs=runs,application=json.loads((out/'application/SUMMARY.json').read_text()),release_ui=json.loads((out/'release_ui.stdout.txt').read_text()),endurance=json.loads((out/'endurance/SUMMARY.json').read_text()))
    (out/'SUMMARY.json').write_text(json.dumps(result,indent=2)+'\n');print('Complete release verification passed.')
if __name__=='__main__':main()
