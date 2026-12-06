"""Replay the scoped application package; no dependencies installed, no Git writes.

Run from the existing torment environment. Outputs and failures are retained in a
new directory. To freeze a delivery, run on a disposable extraction first.
"""
from pathlib import Path
import argparse,json,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False);results=[]
    def run(name,arguments,expected=0):
        start=time.perf_counter();p=subprocess.run([sys.executable,'-B',*map(str,arguments)],cwd=ROOT,capture_output=True,text=True,encoding='utf-8')
        (out/(name+'.stdout.txt')).write_text(p.stdout,encoding='utf-8');(out/(name+'.stderr.txt')).write_text(p.stderr,encoding='utf-8')
        row=dict(name=name,returncode=p.returncode,expected=expected,seconds=time.perf_counter()-start,passed=p.returncode==expected);results.append(row)
        (out/'RUNS.json').write_text(json.dumps(results,indent=2)+'\n')
        if not row['passed']:raise RuntimeError(name+'\n'+p.stdout+'\n'+p.stderr)
        print(name,'PASS',flush=True)
    for name in ('run_checks.py','workflows.py','workflows22.py','workflows_observation.py','workflows_scene.py','workflows_connections.py','network_examples.py','qk24_geometry.py','qk24_examples.py'):
        run(Path(name).stem,[ROOT/'tests'/name])
    run('qutrit_application',[ROOT/'legacy/tools/validate_lab.py','--output',out/'qutrit_validation'])
    run('qutrit_offline',[ROOT/'legacy/tools/check_offline_runtime.py'])
    run('cli_cycle',[ROOT/'network_cli.py',ROOT/'examples/connections/opposite_cyclic_directions.json','--output',out/'CLI_CYCLE.json'])
    run('cli_rejection',[ROOT/'network_cli.py',ROOT/'examples/connections/disabled_route_control.json','--output',out/'CLI_REJECTION.json','--export-on-error'],2)
    run('cli_old_v2',[ROOT/'network_cli.py',ROOT/'examples/network/three_level_transfer.json','--output',out/'CLI_V2.json'])
    cycle=json.loads((out/'CLI_CYCLE.json').read_text());rejection=json.loads((out/'CLI_REJECTION.json').read_text())
    assert cycle['version']==3 and cycle['current']['complete'] and len(cycle['policy_transitions'])==12
    assert not rejection['current']['complete'] and rejection['routing_attempts'][-1]['status']=='rejected'
    scene=out/'replay_scene.json';scene.write_text(json.dumps(cycle['execution_scene']))
    run('cli_deterministic_replay',[ROOT/'network_cli.py',scene,'--output',out/'CLI_REPLAY.json'])
    replay=json.loads((out/'CLI_REPLAY.json').read_text());assert replay['routing_attempts']==cycle['routing_attempts']
    assert [x['logical'] for x in replay['current']['snapshots']]==[x['logical'] for x in cycle['current']['snapshots']]
    summary=dict(passed=True,application_tests=json.loads((ROOT/'evidence/ENGINE_TESTS.json').read_text()),
        qk24_workflows=json.loads((ROOT/'evidence/qk24/WORKFLOWS_CONNECTIONS.json').read_text()),
        qutrit=json.loads((out/'qutrit_validation/SUMMARY.json').read_text()),
        cli_replay='Exact raw state histories and deterministic route decisions; wall timing excluded',runs=results)
    (out/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if k!='runs'},indent=2))

if __name__=='__main__':main()
