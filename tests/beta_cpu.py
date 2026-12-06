"""Offline CPU native/hybrid integration; no CUDA or private files required."""
from pathlib import Path
import sys,json,socket,ssl,tempfile
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
def deny(*args,**kwargs):raise RuntimeError('Offline check denied networking')
socket.socket=deny;socket.create_connection=deny
import numpy as np
from native_lab.authority import verify_sources,imported_sources
from native_lab.network import NativeNetwork
from native_lab.examples import make_example
from observatory.architecture import wrap
from observatory.engine import BatchEngine
from observatory.examples import hybrid_example,NAMES
from observatory.hybrid import HybridSession
from observatory.storage import save_pack,load_pack
assert verify_sources()==35
checks=[]
for name in ('Six-gap chirality','Observer messages','Relative-phase messages'):
 original=NativeNetwork(make_example(name));batch=BatchEngine([wrap(original.doc)])
 for tick in range(16):
  original.step();batch.step()
  for i,(_,key) in enumerate(batch.ids):np.testing.assert_allclose(original.nodes[key].state.Omega,batch.omega[i],atol=1e-12)
 checks.append(name)
for branch in ('00','01','10','11'):
 h=HybridSession(hybrid_example(NAMES[1],branch=branch));h.run()
 assert abs(h.diagnostics()['teleportation_fidelity']-1)<1e-12
 checks.append('teleportation '+branch);h.close()
h=HybridSession(hybrid_example(NAMES[4]));h.step();h.step()
with tempfile.TemporaryDirectory() as temp:
 path=Path(temp)/'state.qka';save_pack(path,h.checkpoint());other=HybridSession.restore(load_pack(path));h.run();other.run()
 np.testing.assert_allclose(h.quantum.state.read(0,4),other.quantum.state.read(0,4),atol=1e-13)
 assert any(e['kind']=='measurement_native' for e in h.events)
checks.append('persistent measurement feedback and continuation');h.close();other.close()
sources={key:dict(relative_path=Path(row['path']).relative_to(P).as_posix(),sha256=row['sha256']) for key,row in imported_sources().items()}
(P/'results').mkdir(exist_ok=True);(P/'results/CPU.json').write_text(json.dumps(dict(passed=True,checks=checks,network='denied',imports=sources),indent=2)+'\n')
print('Offline CPU integration passed',len(checks))
