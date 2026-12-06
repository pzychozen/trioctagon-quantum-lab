"""Load the pinned original engine; never import a memory service."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
VENDOR=Path(__file__).parent/'vendor'
PIN='1df9cc2a1ae1998b9c1de15da891a4c7fa31bbbc'
def verify_sources():
    rows=json.loads((ROOT/'provenance/NATIVE_SOURCES.json').read_text())
    selected=[r for r in rows if r['snapshot'].startswith('native_lab/vendor/')]
    if not selected:raise RuntimeError('Native source catalog is empty')
    for r in selected:
        p=ROOT/r['snapshot']
        if hashlib.sha256(p.read_bytes()).hexdigest()!=r['sha256']:raise RuntimeError('Native source integrity failure: '+r['snapshot'])
    return len(selected)
verify_sources()
for name,m in list(sys.modules.items()):
    if name.split('.')[0] in ('kernel_physics','torment_service'):
        p=Path(getattr(m,'__file__','')).resolve()
        if not p.is_relative_to(VENDOR):raise RuntimeError('Native import collision: '+name)
sys.path.insert(0,str(VENDOR))
from torment_service.kernel.model_core import ModelParams,ModelState,TriOctaPhaseLockModel
from torment_service.kernel.phase_triad_sync import triad_coherence
from torment_service.kernel.staged_readouts import compute_chiral_z
from kernel_physics import api,face_state
def imported_sources():
    result={}
    for name,m in list(sys.modules.items()):
        if name.split('.')[0] in ('kernel_physics','torment_service') and getattr(m,'__file__',None):
            p=Path(m.__file__).resolve()
            if not p.is_relative_to(VENDOR):raise RuntimeError('Unexpected native dependency: '+name)
            result[name]={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    forbidden=('memory_kernel','embeddings','summarizer','cognitive_core','compact_reciprocal')
    if any(n.rsplit('.',1)[-1] in forbidden for n in result):raise RuntimeError('Unrelated service imported')
    return result
