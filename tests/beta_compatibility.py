import sys,pathlib,tempfile,json
P=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
import numpy as np
from native_lab.network import NativeNetwork
from native_lab.examples import make_example
from observatory.compatibility import legacy_continuation
from observatory.storage import json_write
checks=[]
for name in ('Six-gap chirality','Relative-phase messages','Observer messages'):
 a=NativeNetwork(make_example(name));a.run(8);b=legacy_continuation(json.loads(json.dumps(a.checkpoint())))
 for t in range(8):
  a.step();b.step()
  for i,(_,key) in enumerate(b.ids):np.testing.assert_allclose(a.nodes[key].state.Omega,b.omega[i],atol=1e-12)
 checks.append(name)
json_write(P/'results'/'COMPATIBILITY.json',dict(passed=True,legacy_continuations=checks));print('QK29 JSON continuation compatibility passed',flush=True)
