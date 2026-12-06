"""Replay a disposable extraction. Performance measurements are separate evidence."""
from pathlib import Path
import sys,subprocess,argparse,json,time
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False);runs=[]
    def run(name,arguments):
        start=time.perf_counter();r=subprocess.run([sys.executable,'-B',*map(str,arguments)],cwd=ROOT,capture_output=True,text=True,encoding='utf-8');(out/(name+'.stdout.txt')).write_text(r.stdout,encoding='utf-8');(out/(name+'.stderr.txt')).write_text(r.stderr,encoding='utf-8')
        runs.append(dict(name=name,returncode=r.returncode,seconds=time.perf_counter()-start));(out/'RUNS.json').write_text(json.dumps(runs,indent=2)+'\n');assert r.returncode==0,(name,r.stdout[-3000:],r.stderr[-3000:]);print(name,'PASS',flush=True)
    run('accepted_application_replay',[ROOT/'tests/replay_qk24.py','--output',out/'inherited'])
    for name in ('workflows_program','cli_program'):run(name,[ROOT/'tests'/(name+'.py')])
    run('temporal',[ROOT/'examples/external_program.py','--output',out/'TEMPORAL.json']);run('training',[ROOT/'examples/external_training.py','--output',out/'training'])
    summary=dict(passed=True,runs=runs,application_tests=json.loads((ROOT/'evidence/ENGINE_TESTS.json').read_text()),program_ui=json.loads((ROOT/'evidence/qk25/WORKFLOWS_PROGRAM.json').read_text()),cli=json.loads((ROOT/'evidence/qk25/CLI_PROGRAM.json').read_text()))
    (out/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
