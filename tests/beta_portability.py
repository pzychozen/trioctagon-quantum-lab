"""Small public, frozen readout fixtures; works without campaign archives/GPU."""
from pathlib import Path
import sys,json,hashlib,platform
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
from survey.ridge import verify_fit
import numpy as np
rows=[]
for entry in json.loads((P/'data/readout_fixtures/INDEX.json').read_text()):
    path=P/'data/readout_fixtures'/entry['file']
    d=json.loads(path.read_text())
    rows.append(dict(fixture=entry['file'],sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     **verify_fit(d['x'],d['labels'],d['splits'],d['pairs'],d['frozen'])))
result=dict(passed=True,platform=platform.system(),python=platform.python_version(),numpy=np.__version__,
            fixtures=len(rows),strict_coefficient_matches=sum(r['coefficient_strict_1e_10'] for r in rows),
            categories='Artifact hashes must be checked against MANIFEST.sha256 separately; this tests frozen reconstruction, refits, decisions and metrics.',checks=rows)
out=P/'results';out.mkdir(exist_ok=True);(out/'PORTABILITY.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='checks'},indent=2))
