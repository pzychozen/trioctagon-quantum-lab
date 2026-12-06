from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lab.connection_examples import EXAMPLES,example
from lab.connections import RouteError
from lab.network import NetworkSession
from lab.scene import export_network
examples=ROOT/'examples/connections';examples.mkdir(exist_ok=True)
exports=ROOT/'evidence/qk24/examples';exports.mkdir(exist_ok=True)
results=[]
for name in EXAMPLES:
    slug=name.lower().replace(' ','_');d=example(name);d.save(examples/(slug+'.json'));s=NetworkSession(d);error=None
    try:
        while s.index<len(d.gates):s.step()
    except RouteError as exc:error=str(exc)
    assert bool(error)==(name=='Disabled route control')
    row=dict(name=name,architecture=f'examples/connections/{slug}.json',completed=s.index==len(d.gates),operations_completed=s.index,
        route_decisions=s.routing.decisions,expected_rejection=error,branch_weight=s.history[-1]['branch_probability'],retained_state_bytes=s.history[-1]['state_bytes'])
    if name in ('Three connection types','Opposite cyclic directions','Disabled route control'):
        paths=export_network(exports/(slug+'.json'),s);row['exports']=[p.relative_to(ROOT).as_posix() for p in paths]
    results.append(row)
(ROOT/'evidence/qk24/EXAMPLES.json').write_text(json.dumps(dict(examples=len(results),all_expected_results=True,results=results),indent=2)+'\n')
print(json.dumps(dict(examples=len(results),all_expected_results=True),indent=2))
