"""Candidate checks. Use a disposable extraction; install verification extras.

python -B tools/verify_qk33.py --output /outside/app/checks [--windows-ui]
Optional native/GPU interoperability checks remain in tools/verify_qk32.py.
"""
from pathlib import Path
import sys,os,json,subprocess,time,argparse,platform
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--windows-ui',action='store_true');a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    if out.is_relative_to(P):raise ValueError('Place verification output outside the candidate source tree.')
    for name in ('results','evidence'):(P/name).mkdir(exist_ok=True)
    tasks=['tests/run_checks.py']
    if a.windows_ui:
        if platform.system()!='Windows':raise ValueError('Windows UI verification requires Windows.')
        tasks.append('tests/qk33_ui.py')
    rows=[];env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUTF8':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    for task in tasks:
        start=time.perf_counter();r=subprocess.run([sys.executable,'-B',task],cwd=P,env=env,capture_output=True,text=True,encoding='utf-8');name=Path(task).stem
        (out/(name+'.log')).write_text(r.stdout+r.stderr,encoding='utf-8');rows.append(dict(task=task,exit_code=r.returncode,seconds=time.perf_counter()-start));print(name,'PASS' if r.returncode==0 else 'FAIL',flush=True)
        (out/'RESULTS.json').write_text(json.dumps(dict(passed=all(x['exit_code']==0 for x in rows),runs=rows),indent=2)+'\n')
        if r.returncode:return r.returncode
    from lab import recovery
    from lab.engine import verify_sources
    records=[]
    for label,s in (('plus',recovery.Settings()),('reference',recovery.Settings(reference=True)),('complex',recovery.Settings(theta_pi=-.37,input_theta_pi=.23,input_phi_pi=.61))):
        record=recovery.run(s);path=out/(label+'.json');recovery.export(path,record);proof=recovery.verify_record(path)
        records.append(dict(id=label,replay=proof,max_entry_difference=max(x['max_entry_difference'] for x in record['cases'].values()),outcomes={k:dict(overlap=v['geometric']['final']['input_overlap'],erasure=v['geometric']['final']['modules'][0]['p_erasure']) for k,v in record['cases'].items()}))
    for path in (P/'evidence/ENGINE_TESTS.json',P/'results/QK33_UI.json'):
        if path.exists():(out/path.name).write_bytes(path.read_bytes())
    result=dict(passed=True,runs=rows,recovery=records,accepted_runtime_files_verified=verify_sources(all_files=True),environment=dict(python=platform.python_version(),numpy=__import__('numpy').__version__,platform=platform.platform()),scope='New candidate and inherited unit tests; bounded recovery readback; optional Tk workflows. No research campaign or hardware qualification.')
    (out/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n');print('Candidate verification passed',flush=True);return 0
if __name__=='__main__':raise SystemExit(main())
