"""Recalculate saved retrieval fits, hybrid records and preservation checks."""
from . import bootstrap
from .memory import dataset,features
from .ridge import verify_fit
from .numerics import compare
from .store import Store
from observatory.storage import load_pack,digest
import json,numpy as np,inspect

def source_identity():
    root=bootstrap.AUTHORITY;checked=0
    for line in (root/'MANIFEST.sha256').read_text().splitlines():
        if not line.strip():continue
        h,name=line.split('  ',1)
        if digest(root/name)!=h:raise AssertionError('Accepted source changed: '+name)
        checked+=1
    from native_lab.authority import TriOctaPhaseLockModel
    from native_lab.core import NativeKernel
    from observatory.engine import BatchEngine
    sources={}
    for cls in (TriOctaPhaseLockModel,NativeKernel,BatchEngine):
        p=__import__('pathlib').Path(inspect.getfile(cls)).resolve()
        if not p.is_relative_to(root):raise AssertionError('Imported external source '+str(p))
        sources[cls.__name__]=dict(relative_path=p.relative_to(root).as_posix(),sha256=digest(p))
    return dict(passed=True,accepted_files_verified=checked,imported_sources=sources)

def readback(plan,path):
    receipt={'comparisons':0,'maximum_absolute_error':0.};files=0;fits=0;hybrid=0
    for p in sorted((path/'memory').glob('*.qka')):
        d=load_pack(p,max_bytes=256*1024**2);docs,y,split,pair,ema=dataset(plan['memory'],d['topology'],d['delay'],d['disturbance_strength'])
        for key,v in dict(labels=y,splits=split,pairs=pair,ema=ema).items():compare(v,d[key],receipt=receipt)
        assert all(len(set(split[pair==i]))==1 for i in np.unique(pair))
        for pair_id in np.unique(pair):
            i=2*pair_id;inputs=docs[i]['native']['inputs'];a=np.array(inputs[0]['values']);b=np.array(inputs[1]['values']);a=a[:,0]+1j*a[:,1];b=b[:,0]+1j*b[:,1]
            expected=.16*(b-a)*(1-d['disturbance_strength'])
            compare(ema[i,0]-ema[i+1,0],expected,receipt=receipt)
            compare(ema[i,1]-ema[i+1,1],.6*expected,receipt=receipt)
        x=features(d['snapshots'],len(docs));x['analytic_ema_passive']=np.c_[ema[:,0].real,ema[:,0].imag];x['analytic_ema_active']=np.c_[ema[:,1].real,ema[:,1].imag]
        compare(x,d['features'],receipt=receipt)
        for key,v in x.items():verify_fit(v,y,split,pair,d['fits'][key]);fits+=1
        yp=y.copy();tr=np.flatnonzero(split==0);yp[tr]=np.random.default_rng(31888).permutation(yp[tr]);verify_fit(x['active_compact'],yp,split,pair,d['fits']['permuted_training_control']);fits+=1
        # Execute an explicit one-bit symbolic register over the two input events.
        recovered=[]
        for index,doc in enumerate(docs):
            pair_index=index//2;a_doc=docs[2*pair_index];symbols=[a_doc['native']['inputs'][0]['values'],a_doc['native']['inputs'][1]['values']];bit=0
            for event in doc['native']['inputs'][:2]:bit=0 if event['values']==symbols[1] else 1
            recovered.append(bit)
        assert float(np.mean(np.array(recovered)==y))==d['one_bit_last_symbol_accuracy']==1.
        files+=1
    for p in sorted((path/'hybrid').glob('*.qka')):
        d=load_pack(p,max_bytes=256*1024**2);r=d['row'];cp=d['checkpoint'];hybrid+=1
        if r['quantum_qubits']:
            q=cp['quantum_vector'];assert abs(np.vdot(q,q).real-1)<1e-10
            if r['demo'].startswith('H2') and r['corrected'] and not r['disconnected']:assert abs(r['teleportation_fidelity']-1)<1e-10
            assert r['native_kernels']==len(d['document']['native']['nodes'])
        elif r['mode'] in ('cancel','disconnected'):assert r['target_norm']<1e-14
    return dict(passed=True,memory_files=files,readout_fits=fits,hybrid_files=hybrid,numerics=receipt,preservation=source_identity(),scope='Verified retrieval reconstruction, independent SVD stationarity, exact predictions, selected regularization and metrics; coefficient equality is not asserted; verified recorded hybrid norms and control fidelities. Full native replay scope is in NATIVE_VERIFICATION.json; hybrid GPU/CPU correspondence was executed during generation.')

def gate(path):
    plan=json.loads((path/'PLAN.json').read_text());store=Store(path,limit_mb=plan['budget']['disk_mb'])
    try:
        rb=readback(plan,path);store.json('READBACK.json',rb)
        records={k:json.loads((path/(v+'.json')).read_text()) for k,v in [('native','NATIVE_VERIFICATION'),('memory','MEMORY'),('hybrid','HYBRID')]};outcomes=json.loads((path/'OUTCOMES.json').read_text());resources=json.loads((path/'RESOURCES.json').read_text());healthy=sum(r['status']=='complete' for r in outcomes)/len(outcomes)
        assert all(r['passed'] for r in records.values());assert healthy>=plan['verification']['minimum_healthy_fraction'];assert resources['peak_rss_bytes']<=plan['budget']['ram_mb']*1024**2;assert resources['peak_pool_reserved_bytes']<=plan['budget']['vram_mb']*1024**2;store.ensure(1024**2)
        failed=[r for r in outcomes if r['failure']]
        if failed:
            boundary=json.loads((path/'BOUNDARY_AUDIT.json').read_text());assert boundary['passed'];assert {r['id'] for r in boundary['outcomes']}=={r['id'] for r in failed};assert all(r['guard_reproduced'] for r in boundary['outcomes'])
        expected=len(plan['memory']['configurations'])*len(plan['memory']['delays'])*len(plan['memory']['disturbance_strengths']);assert rb['memory_files']==expected;assert rb['hybrid_files']==54
        result=dict(passed=True,stage=plan['stage'],plan_sha256=plan['sha256'],native_configurations=len(outcomes),healthy_fraction=healthy,readback=rb,resource_budget=plan['budget'],native_resources=resources,scope='Stage may advance only after native, retrieval, hybrid, readback and preservation checks pass. Stage D remains unauthorized.',next_stage=chr(ord(plan['stage'])+1) if plan['stage']!='C' else 'Review only')
        store.json('VERIFICATION.json',result);return result
    finally:store.close()
