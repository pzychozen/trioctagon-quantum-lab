"""Quantization through actual CPU/GPU/Disk session preparation and execution."""
from pathlib import Path
import sys,tempfile,json,copy
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
import numpy as np
from lab.computing.session import ScalableSession
from lab.program_examples import blank
from lab.network import NetworkGate as G
from lab.gate_catalog import ANGLE_GATES,arity
from lab.engine import rt
rows=[]
for kind in ANGLE_GATES:
    n=max(1,arity(kind));d=blank(n,kind);d.initial='+'*n
    if n==2:d.add_connection('Basic',*d.node_ids)
    d.gates=[G(kind,tuple(range(n)),angle=.37,phi=.26 if kind=='U' else 0.,lam=-.18 if kind=='U' else 0.)];d.validate()
    g=copy.deepcopy(d.gates[0]);g.angle=.25
    if kind=='U':g.phi=.25;g.lam=-.25
    expected=np.ones((2**n,1),complex)/np.sqrt(2**n)
    # Disturb's accepted coherent phase kick is separate from the gate compiler.
    ops=[rt.Operation('Z',g.targets,g.angle*np.pi)] if kind=='Disturb' else g.compile(n)
    for op in ops:expected=rt.ideal_step(expected,op,n,logical=True)
    for device in ('CPU','GPU','Disk'):
        with tempfile.TemporaryDirectory() as tmp:
            s=ScalableSession(d,dict(device=device,quantization={'angles':{'step':.25}}),state_path=Path(tmp)/'state.bin')
            try:
                s.queue()
                while s.position<len(s.current['gates']):s.step()
                actual=s.state.read(0,2**n);phase=np.vdot(expected.ravel(),actual)
                error=float(np.max(abs(actual-phase*expected.ravel())))
                assert abs(abs(phase)-1)<1e-11 and error<2e-12,(kind,device,error)
                q=s.current['quantization'];assert q['contract']=='declared-gate-parameters-v2'
                fields=[x for x in q['operation_values'] if x['domain']=='angles'];assert len(fields)==(3 if kind=='U' else 1)
                rows.append(dict(gate=kind,device=device,max_phase_aligned_error=error,declared_parameters=fields))
            finally:s.close()
out=P/'results';out.mkdir(exist_ok=True);(out/'QK33_ADAPTERS.json').write_text(json.dumps(dict(passed=True,count=len(rows),rows=rows),indent=2)+'\n')
print('QK33 quantized CPU/GPU/Disk checks passed',len(rows))
