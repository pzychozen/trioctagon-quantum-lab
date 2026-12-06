"""Bounded verification on a disposable extraction; optional GPU/Aer and Windows GUI."""
from pathlib import Path
import sys,subprocess,json,argparse,time,os
P=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--optional-backends',action='store_true');p.add_argument('--windows-ui',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    for name in ('evidence','results'):(P/name).mkdir(exist_ok=True)
    tasks=['tests/run_checks.py','tests/beta_cpu.py','tests/beta_portability.py']
    if a.optional_backends:tasks.append('tests/qk32_adapters.py')
    if a.windows_ui:tasks.append('tests/qk32_ui.py')
    rows=[];env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUTF8':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    for task in tasks:
        start=time.perf_counter();r=subprocess.run([sys.executable,'-B',task],cwd=P,env=env,capture_output=True,text=True,encoding='utf-8');name=Path(task).stem;(a.output/(name+'.log')).write_text(r.stdout+r.stderr,encoding='utf-8');rows.append(dict(task=task,exit_code=r.returncode,seconds=time.perf_counter()-start));(a.output/'RESULTS.json').write_text(json.dumps(dict(passed=all(x['exit_code']==0 for x in rows),runs=rows),indent=2)+'\n');print(name,'PASS' if r.returncode==0 else 'FAIL',flush=True)
        if r.returncode:return r.returncode
    return 0
if __name__=='__main__':raise SystemExit(main())
