"""Exercise unchanged H1–H5 typed interfaces with larger native contexts."""
from . import bootstrap
from .plans import architecture
from .store import Store,pack_bytes
from .numerics import compare
from observatory.examples import hybrid_example,NAMES
from observatory.hybrid import HybridSession
from observatory.engine import BatchEngine,STATE_FIELDS
from observatory.resources import Budget,telemetry
import numpy as np,copy,time

def run_hybrid(plan,path):
    store=Store(path,limit_mb=plan['budget']['disk_mb']);budget=Budget(**plan['budget']);sizes=sorted({c['kernels'] for c in plan['cases']});rows=[];receipt={'comparisons':0,'maximum_absolute_error':0.};started=time.perf_counter()
    try:
        for n,topology,alpha in ((sizes[0],'ring',.15),(sizes[-1],'six_gap',.8)):
            configs=[]
            for name in (NAMES[0],NAMES[2],NAMES[4]):
                for sign in ('positive','negative'):configs.append((name,sign,None,True,False,None))
            for sign in ('positive','negative'):
                for branch in ('00','01','10','11'):
                    configs.append((NAMES[1],sign,branch,True,False,sign))
                    configs.append((NAMES[1],sign,branch,False,False,sign))
                configs.append((NAMES[1],sign,'11',True,True,sign))
            for name,sign,branch,corrected,disconnected,manual in configs:
                d=hybrid_example(name,sign,manual,branch,corrected,disconnected);k0=copy.deepcopy(d['native']['nodes'][0]['omega']);native=architecture(n,topology,plan['seeds'][0],alpha)['native'];native['nodes'][0]['omega']=k0;d['native']=native
                if name in (NAMES[2],NAMES[4]):d['hybrid']['epochs']=32
                key=f'{len(rows):03}_{name[:2]}_{n}_{sign}_{branch}_{int(corrected)}_{int(disconnected)}';print('hybrid',key,flush=True)
                start=time.perf_counter();g=HybridSession(d,'GPU','CPU',budget);g.run();diag=g.diagnostics();cp=g.checkpoint();c=HybridSession(d,'CPU','CPU',budget);c.run()
                compare(cp['quantum_vector'],c.checkpoint()['quantum_vector'],receipt=receipt)
                for k in STATE_FIELDS:compare(g.native.snapshot()[k],c.native.snapshot()[k],path=k,receipt=receipt)
                assert g.selected==c.selected
                fidelity=diag.get('teleportation_fidelity')
                if fidelity is not None and corrected and not disconnected:assert abs(fidelity-1.)<1e-10
                row=dict(id=key,demo=name,native_kernels=n,topology=topology,alpha=alpha,quantum_qubits=g.quantum.doc.qubits,quantum_state_bytes=g.quantum_state_bytes,selected_program=g.selected,branch=branch,corrected=corrected,disconnected=disconnected,manual=manual,teleportation_fidelity=fidelity,epochs=g.epoch,native_execution_seconds=g.native.execution_seconds,quantum_execution_seconds=diag['quantum_execution_seconds'],quantum_observation_seconds=diag['quantum_observation_seconds'],bridge_seconds=g.bridge_seconds,elapsed=time.perf_counter()-start,event_count=len(g.events),feedback_count=sum(e.get('kind')=='measurement_native' for e in g.events),routes=[{k:e[k] for k in ('kind','value','sign','program','manual') if k in e} for e in g.events if e.get('kind') in ('native_route','native_operation')])
                store.atomic('hybrid/'+key+'.qka',pack_bytes(dict(document=d,checkpoint=cp,diagnostics=diag,row=row)));rows.append(row);g.close();c.close()
            # Preserve the original cancellation construction; additional native
            # kernels are independent spectators, not invented interference links.
            for mode in ('cancel','reinforce','disconnected'):
                d=hybrid_example(NAMES[3]);extra=architecture(n,'disconnected',plan['seeds'][0],0)['native']['nodes'][3:];d['native']['nodes'].extend(extra)
                if mode=='reinforce':d['native']['nodes'][1]['omega']=copy.deepcopy(d['native']['nodes'][0]['omega'])
                if mode=='disconnected':d['native']['links']=[]
                g=BatchEngine([d],'GPU',budget);c=BatchEngine([d],'CPU',budget);g.advance(8);c.advance(8)
                for k in STATE_FIELDS:compare(g.snapshot()[k],c.snapshot()[k],path=k,receipt=receipt)
                target=g.host(g.omega[g.starts[0]['K2']]);norm=float(np.linalg.norm(target))
                if mode in ('cancel','disconnected'):assert norm<1e-14
                key=f'{len(rows):03}_H4_{n}_{mode}';row=dict(id=key,demo=NAMES[3],native_kernels=n,quantum_qubits=0,mode=mode,target_norm=norm,native_execution_seconds=g.execution_seconds,scope='Classical complex amplitude mean; no quantum circuit');rows.append(row);store.atomic('hybrid/'+key+'.qka',pack_bytes(dict(document=d,checkpoint=g.checkpoint(),row=row)))
        result=dict(passed=True,rows=rows,numerics=receipt,seconds=time.perf_counter()-started,resource=telemetry('GPU'),scope='Unchanged accepted H1–H5 with 0–4 logical qubits. Native context size does not increase quantum capacity. All four teleportation branches, both destinations, uncorrected and disconnected controls retained. H2 route controls are manual to isolate destination/branch behavior; H1/H3/H5 selectors remain native-driven.')
        store.json('HYBRID.json',result);return result
    finally:store.close()
