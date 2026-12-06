from pathlib import Path
import sys,json,subprocess,tempfile,math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from quantum_network import load_architecture
checks={}
with tempfile.TemporaryDirectory() as tmp:
    tmp=Path(tmp);a=load_architecture(ROOT/'examples/programs/trainable_rotation.json');a.save_parameters(tmp/'params.json',{'rotation':.37})
    def run(name,architecture,flags,expected=0):
        out=tmp/(name+'.json');p=subprocess.run([sys.executable,'-B',str(ROOT/'network_cli.py'),str(ROOT/'examples/programs'/architecture),'--output',str(out),*flags],capture_output=True,text=True)
        assert p.returncode==expected,(name,p.stdout,p.stderr);checks[name]=dict(returncode=p.returncode,stderr=p.stderr)
        return json.loads(out.read_text()) if out.exists() else None
    r=run('compact_parameters','trainable_rotation.json',['--input','signal=.2','--parameters-file',str(tmp/'params.json'),'--compact']);assert abs(r['outputs']['z']-math.cos(.57*math.pi))<1e-12
    r=run('persistent_repeat','circular_memory.json',['--input','signal=.2','--repeat','3','--outputs','response']);assert abs(r['outputs']['response']-math.sin(.3*math.pi)**2)<1e-12
    r=run('full_export','circular_memory.json',['--repeat','2']);assert r['schema']=='trioctagon-program-experiment' and len(r['invocations'])==2
    (tmp/'batch.json').write_text('[{"signal":0.1},{"signal":0.2}]');assert len(run('batch','trainable_rotation.json',['--batch',str(tmp/'batch.json')]))==2
    assert len(run('sweep','trainable_rotation.json',['--sweep','rotation=.1,.3,.5']))==3
    run('unknown_binding','trainable_rotation.json',['--input','bad=1'],2);run('budget_rejection','circular_memory.json',['--repeat','64'],2)
    if (ROOT/'evidence/qk25/NATIVE_SAVED_ARCHITECTURE.json').exists():
        native=load_architecture(ROOT/'evidence/qk25/NATIVE_SAVED_ARCHITECTURE.json');assert abs(native.evaluate()['outputs']['response']-math.sin(.05*math.pi)**2)<1e-12;checks['native_saved_file_readback']=True
(ROOT/'evidence/qk25/CLI_PROGRAM.json').write_text(json.dumps(dict(passed=True,checks=checks),indent=2)+'\n');print(json.dumps(checks,indent=2))
