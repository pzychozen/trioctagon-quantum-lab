"""Deterministic reconstruction; local observations never replace the joint state."""
from pathlib import Path
import copy,json,tempfile,math
from .program import ProgramDocument
from .network import NetworkGate
PERFORMANCE={'elapsed','execution_seconds','observation_seconds','observation_elapsed','initialization_seconds','routing_seconds','output_read_seconds','output_read_seconds_total','export_seconds_before_final_write','displayed_modules'}
def deterministic(x):
    if isinstance(x,dict):return {k:deterministic(v) for k,v in x.items() if k not in PERFORMANCE}
    if isinstance(x,list):return [deterministic(v) for v in x]
    return x
def compare(a,b,path='record'):
    if isinstance(a,dict):
        if not isinstance(b,dict) or set(a)!=set(b):raise ValueError('Replay keys differ at '+path)
        for k in a:compare(a[k],b[k],path+'/'+k)
    elif isinstance(a,list):
        if not isinstance(b,list) or len(a)!=len(b):raise ValueError('Replay lengths differ at '+path)
        for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'/'+str(i))
    elif type(a) in (bool,int) or a is None or isinstance(a,str):
        if type(a)!=type(b) or a!=b:raise ValueError('Replay exact metadata differs at '+path)
    elif isinstance(a,float):
        if type(b) not in (int,float) or not math.isfinite(a) or not math.isfinite(b) or not math.isclose(a,b,abs_tol=2e-10,rel_tol=2e-10):raise ValueError('Replay numerical mismatch at '+path)
    elif a!=b:raise ValueError('Replay value differs at '+path)
def read_record(source):
    if isinstance(source,dict):return copy.deepcopy(source)
    path=Path(source)
    if path.stat().st_size>256*1024**2:raise ValueError('Replay input exceeds 256 MiB.')
    return json.loads(path.read_text(encoding='utf-8'))
def record_session(session,workspace=None):
    with tempfile.TemporaryDirectory() as tmp:
        path=session.export(Path(tmp)/'record.json',workspace)[0]
        return json.loads(path.read_text(encoding='utf-8'))
def reconstruct(data,steps=None,finish_events=True):
    from quantum_network import Architecture
    if data.get('schema')!='trioctagon-program-experiment' or data.get('version')!=1:raise ValueError('Expected a version-1 program experiment recording.')
    doc=ProgramDocument.from_external(data['program_definition'])
    s=Architecture(doc).session(data['initial_inputs'],data['initial_parameters'],backend=data['current']['backend'])
    for call in data['invocations']:
        ops=call.get('continued_operations');ops=None if ops is None else [NetworkGate(**{**o,'targets':tuple(o['targets'])}) for o in ops]
        s.queue(call['inputs'],call['parameters'],call.get('component'),ops)
    steps=data['current']['completed_operations'] if steps is None else steps
    if type(steps)is not int or not 0<=steps<=len(s.doc.gates):raise ValueError('Invalid reconstruction boundary.')
    s.run(max_steps=steps)
    if finish_events:
        attempts=data.get('routing_attempts',[])
        if attempts and attempts[-1]['status']=='rejected':
            try:s.step()
            except ValueError:pass
            else:raise ValueError('Expected route rejection was not reproduced.')
        events=data.get('control_events',[])
        if events:
            if len(events)!=1 or events[0]['kind']!='stop':raise ValueError('Unsupported control event.')
            s.stop();s.apply_stop()
    return s
def verify_record(source,return_session=False):
    data=read_record(source);s=reconstruct(data);actual=record_session(s)
    if data['rng_state']!=s.rng.bit_generator.state:raise ValueError('Replay RNG state differs exactly.')
    # UI additions and host Python/NumPy versions may differ for old recordings.
    # The unchanged computational engine must still have its accepted identity.
    for name in ('accepted_qk20/qk20/runtime.py','lab/engine.py','lab/network.py','lab/scalable.py','lab/program.py','lab/connections.py','lab/instruments.py','lab/observations.py'):
        if data['source_identity']['sha256'].get(name)!=actual['source_identity']['sha256'][name]:raise ValueError('Replay computational source identity differs: '+name)
    fields=('current','execution_scene','invocations','control_events','initial_inputs','initial_parameters','routing_attempts','policy_transitions','execution_diagnostics','rng_state','named_outputs','network')
    for field in fields:compare(deterministic(data[field]),deterministic(actual[field]),field)
    result=dict(passed=True,completed_operations=s.index,snapshots=len(s.history),rejected_route_reproduced=bool(s.routing.decisions and s.routing.decisions[-1]['status']=='rejected'),stopped=s.stopped,planned_operations=len(s.doc.gates),scope='Complete deterministic state, operation/invocation, routing and causal metadata; performance and rounded display excluded.')
    return (result,s) if return_session else result
